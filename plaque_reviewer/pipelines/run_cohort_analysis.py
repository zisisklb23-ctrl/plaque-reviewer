#!/usr/bin/env python3
"""Process a target cohort against a wild-type baseline. One CSV per run.

The detector is a named preset (config.DETECTOR_PRESETS), applied unchanged
to every field of both cohorts. The default is the chosen detector
("chosen_2026-11-14": the detector frozen on 26 Oct 2026, normalised ratio, distance-dependent
cut, +1.5 sigma in brain and eyes, with saturation counted at 520 nm only since
13 Nov). "frozen_2026-10-26" is the 26 Oct version (either channel); "thesis_aug"
reproduces the August run.

  1. BASELINE (WT). WT carries no amyloid, so every detection there is a false
     positive. Its rate at the preset is measured and reported, never used to
     choose the cut.

  2. TARGET (FAD), then the baseline again: one row per field in
     cohort_burden.csv, with the preset, its parameters and a config hash on
     every row, plus raw and overlay PNGs for checking by eye. run_manifest.json
     records the git commit, library versions and the command.

Usage (from the repository root; always name the preset):
    venv/bin/python -m plaque_reviewer.pipelines.run_cohort_analysis \
        --target data/FAD --baseline data/WT --preset chosen_2026-11-14

    # skip image writing (faster)
    ... --no-images
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from skimage import color, exposure, io, morphology
from skimage.util import img_as_float, img_as_ubyte

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.config import (
    COHORT_40X_SCALE_UM_PX, DEFAULT_DETECTOR_PRESET, DETECTOR_PRESETS, EXCLUDED_FOVS, IMAGING,
    RATIO_SEG,
)
from plaque_reviewer.src.core.ratio_segmentation import (
    config_hash, detector_config, measure, segment_by_ratio, tissue_ratio_k,
)
from plaque_reviewer.src.utils.data_crawler import DataCrawler

OUT_ROOT = os.path.join(os.path.dirname(__file__), "..", "output", "cohort_analysis")


def setup_logger(path: str) -> logging.Logger:
    log = logging.getLogger("CohortAnalysis")
    log.setLevel(logging.DEBUG)
    log.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)-7s %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    log.addHandler(sh)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fh = logging.FileHandler(path, mode="w")
    fh.setFormatter(fmt)
    log.addHandler(fh)
    return log


def resolve_scale(crawler: DataCrawler, ths_path: str) -> tuple:
    """Pixel scale plus whether it came from a sidecar.

    A missing sidecar would otherwise fall back to the 20x default and inflate
    every area by 26x. The cohort default is applied instead and the row flagged.
    """
    if os.path.exists(ths_path.replace(".tif", ".json")):
        return crawler.get_pixel_scale(ths_path), True
    return COHORT_40X_SCALE_UM_PX, False


def detect_collisions(directory: str) -> Dict:
    """Find distinct files that collapse onto the same crawler key.

    The crawler indexes on (MouseID, Tissue, Slice, FOV, Channel) and keeps
    whichever file ``os.walk`` yields last, so a collision silently discards one
    real acquisition with no error. Known case: ``..S1Zstack.tif`` parses to the
    same key as ``..S1.tif`` because the regex does not capture the Zstack
    suffix.
    """
    from plaque_reviewer.src.utils.naming import parse_filename
    import glob as _glob

    index: Dict = defaultdict(list)
    for path in _glob.glob(os.path.join(directory, "**", "*.tif"), recursive=True):
        meta = parse_filename(os.path.basename(path))
        key = (meta["MouseID"], meta["Tissue"], meta["Slice"], meta["FOV"], meta["Channel"])
        index[key].append(path)
    return {k: v for k, v in index.items() if len(v) > 1}


def load_fovs(directory: str, logger: logging.Logger) -> List[Dict]:
    """Index a cohort directory, resolving key collisions deterministically."""
    collisions = detect_collisions(directory)
    excluded: List[str] = []
    for key, paths in collisions.items():
        # Prefer the plain single-plane acquisition. Every other FOV in the
        # cohort is single-plane, and mixing a Z-merged composite into the same
        # burden comparison changes what the number means for that one field.
        singles = [p for p in paths if "zstack" not in os.path.basename(p).lower()]
        keep = sorted(singles)[0] if singles else sorted(paths)[0]
        for p in paths:
            if p != keep:
                excluded.append(p)
        logger.warning("key collision %s -> keeping %s", key, os.path.basename(keep))
        for p in paths:
            if p != keep:
                logger.warning("    EXCLUDED (would have silently overwritten): %s", p)

    crawler = DataCrawler([directory], logger, IMAGING)
    fovs = []
    n_quality_excluded = 0
    for meta in crawler.scan_eligible_pairs(["all"]):
        ths_path = meta["Paths"]["ThS"]
        if ths_path in excluded:
            continue
        # Operator quality exclusions (config.EXCLUDED_FOVS). Enforced here so
        # the decision cannot be forgotten between runs, and logged with its
        # reason so a reader of the log can see what was dropped and why.
        basename = os.path.basename(ths_path)
        if basename in EXCLUDED_FOVS:
            logger.warning("EXCLUDED %s -- %s", basename, EXCLUDED_FOVS[basename])
            n_quality_excluded += 1
            continue
        if not meta["Paths"].get("Auto"):
            logger.warning("no 580 pair, skipping: %s", os.path.basename(ths_path))
            continue
        scale, from_sidecar = resolve_scale(crawler, ths_path)
        meta["_scale"] = scale
        meta["_scale_from_sidecar"] = from_sidecar
        meta["_crawler"] = crawler
        fovs.append(meta)

    if excluded:
        logger.warning("%d file(s) excluded by collision resolution under %s",
                       len(excluded), directory)
    if n_quality_excluded:
        logger.warning("%d FOV(s) excluded on acquisition quality under %s",
                       n_quality_excluded, directory)
    return fovs


def _cut_label(contrast_k: Optional[float], ratio_k: Optional[float]) -> str:
    """Human-readable contrast cut for the log.

    When no contrast cut is given it is DERIVED from the ratio cut
    (RATIO_SEG["CONTRAST_PER_RATIO"]), so the value is None here; formatting it
    as a number raised a logging error that printed a traceback mid-run.
    """
    if contrast_k is not None:
        return f"{contrast_k:g}"
    per = RATIO_SEG["CONTRAST_PER_RATIO"]
    return f"{per:g} x ratio cut" if ratio_k is None else f"{per:g} x {ratio_k:g} = {per * ratio_k:g}"


def analyse(meta: Dict, cfg: Dict, preset: str,
            contrast_k: Optional[float] = None) -> Optional[Dict]:
    """Segment one FOV with detector ``cfg`` and return its measurements, or None if unusable."""
    crawler = meta["_crawler"]
    ths, auto = crawler.load_channels(meta["Paths"]["ThS"], meta["Paths"]["Auto"])
    if ths is None or auto is None:
        return None
    if ths.shape != auto.shape:
        return None

    # One operating point per tissue for this preset (the frozen one has no scale).
    effective_k = tissue_ratio_k(meta["Tissue"], float(cfg["RATIO_K"]), cfg)
    result = segment_by_ratio(ths, auto, meta["_scale"],
                              contrast_k=contrast_k, ratio_k=effective_k, config=cfg)
    if result is None:
        return None
    mask, tissue, diag = result

    row = measure(mask, tissue, meta["_scale"])
    row.update({
        "MouseID": meta["MouseID"],
        "Genotype": meta["Genotype"],
        "Tissue": meta["Tissue"],
        "Slice": meta["Slice"],
        "FOV": meta["FOV"],
        # Animal-level metadata, from mice_inventory.csv via the parser.
        # It is carried HERE, not only in the reviewer's export, because
        # STATISTICS["LME_FORMULA"] groups on Fixative and this is the file the
        # model reads. Without it the fixative term is unfittable from this CSV
        # and the WT/FAD age gap is invisible.
        "Sex": meta.get("Sex", "Unknown"),
        "Age": meta.get("Age", "Unknown"),
        "Fixative": meta.get("Fixative", "Unknown"),
        "Filename": os.path.basename(meta["Paths"]["ThS"]),
        "Scale_um_px": meta["_scale"],
        "Scale_From_Sidecar": meta["_scale_from_sidecar"],
        "Contrast_K": diag["contrast_k"],
        "Ratio_K": diag["ratio_k"],
        "Detector_Mode": diag["mode"],
        # Which detector made this row (provenance, since 26 Oct 2026).
        "Detector_Preset": preset,
        "Ratio_Form": cfg["RATIO_FORM"],
        "Field_Normalisation": cfg["FIELD_NORMALISATION"],
        "Radial_Rings": int(cfg["RADIAL_RINGS"]) if cfg["FIELD_NORMALISATION"] == "radial" else 0,
        "Config_Hash": config_hash(cfg if contrast_k is None else {**cfg, "CONTRAST_K_OVERRIDE": contrast_k}),
        # Same column, same meaning, same spelling as the reviewer's export, so
        # the two files can be concatenated or compared without a rename step.
        "Metric_Provenance": "pipeline_only",
        "Median_Tissue_Ratio": diag["median_tissue_ratio"],
        "Saturated_Px_In_Tissue": diag["saturated_in_tissue_px"],
    })
    return {"row": row, "mask": mask, "tissue": tissue, "ths": ths}


def measure_baseline(baseline_fovs: List[Dict], cfg: Dict, preset: str,
                     contrast_k: Optional[float], logger: logging.Logger) -> Dict:
    """Quantify the baseline's false-positive rate at the preset's operating point.

    The baseline carries no amyloid, so every detection here is a false
    positive. This is not used to pick the threshold — the operating point is a
    recorded parameter — but to measure and report the error rate.
    """
    logger.info("=" * 68)
    logger.info(" PHASE 1: BASELINE CHARACTERISATION on %d FOVs (preset %s)", len(baseline_fovs), preset)
    logger.info(" Baseline is amyloid-free; every detection is a false positive")
    logger.info("=" * 68)
    objects, burdens, hit = 0, [], 0
    for meta in baseline_fovs:
        res = analyse(meta, cfg, preset, contrast_k=contrast_k)
        if res is None:
            continue
        n = res["row"]["Plaque_Count"]
        objects += n
        burdens.append(res["row"]["Plaque_Burden_Pct"])
        if n:
            hit += 1
    logger.info("  false positives=%d in %d/%d FOVs", objects, hit, len(burdens))
    return {
        "false_positive_objects": int(objects),
        "fovs_with_detections": int(hit),
        "n_fovs": len(burdens),
        "mean_burden_pct": float(np.mean(burdens)) if burdens else 0.0,
    }


def _git(*args: str) -> str:
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    try:
        return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_manifest(preset: str, cfg: Dict, n_rows: int) -> Dict:
    """What a reader needs to reproduce this table: code, libraries, command."""
    import scipy
    import skimage
    dirty = _git("status", "--porcelain", "--untracked-files=no", "--", "plaque_reviewer/src",
                 "plaque_reviewer/config.py", "plaque_reviewer/pipelines")
    return {
        "generated": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "git_head": _git("rev-parse", "HEAD"),
        "detector_code_uncommitted_changes": bool(dirty) if dirty != "unknown" else None,
        "command": " ".join([os.path.basename(sys.executable), "-m",
                             "plaque_reviewer.pipelines.run_cohort_analysis", *sys.argv[1:]]),
        "preset": preset,
        "detector": {k: cfg[k] for k in sorted(cfg)},
        "config_hash": config_hash(cfg),
        "n_rows": int(n_rows),
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "pandas": pd.__version__, "scikit_image": skimage.__version__,
    }


def write_images(res: Dict, out_dir: str) -> Dict[str, str]:
    """Raw and red-overlay PNGs so detections can be checked by eye."""
    os.makedirs(out_dir, exist_ok=True)
    row, raw, mask = res["row"], res["ths"], res["mask"]
    stem = f"{row['MouseID']}_{row['Tissue']}_{row['Slice']}"

    lo, hi = np.percentile(raw, (1, 99.8))
    shown = exposure.rescale_intensity(raw, in_range=(lo, hi)) if hi > lo else raw
    base = color.gray2rgb(img_as_float(shown))

    raw_path = os.path.join(out_dir, f"{stem}_raw.png")
    io.imsave(raw_path, img_as_ubyte(base), check_contrast=False)

    over = base.copy()
    if mask.any():
        edge = mask ^ morphology.binary_erosion(mask, morphology.disk(2))
        over[mask.astype(bool)] = [1.0, 0.30, 0.30]
        over[edge] = [1.0, 0.05, 0.05]
    over_path = os.path.join(out_dir, f"{stem}_overlay.png")
    io.imsave(over_path, img_as_ubyte(over), check_contrast=False)
    return {"raw": raw_path, "overlay": over_path}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", required=True, help="cohort to quantify, e.g. data/FAD")
    ap.add_argument("--baseline", required=True, help="WT reference, e.g. data/WT")
    ap.add_argument("--out", default=OUT_ROOT)
    ap.add_argument("--preset", choices=sorted(DETECTOR_PRESETS), default=DEFAULT_DETECTOR_PRESET,
                    help=f"detector preset (config.DETECTOR_PRESETS); default {DEFAULT_DETECTOR_PRESET}, "
                         "the frozen detector. thesis_aug reproduces the August 2026 run.")
    ap.add_argument("--contrast-k", type=float, default=None, help="override the preset's contrast cut")
    ap.add_argument("--ratio-k", type=float, default=None, help="override the preset's ratio cut")
    ap.add_argument("--no-images", action="store_true")
    args = ap.parse_args()

    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)
    logger = setup_logger(os.path.join(out_dir, "run.log"))

    cfg = detector_config(args.preset)
    preset = args.preset
    status = f"preset '{preset}'"
    if args.ratio_k is not None or args.contrast_k is not None:
        if args.ratio_k is not None:
            cfg = {**cfg, "RATIO_K": float(args.ratio_k)}
        preset = f"{args.preset}+override"
        status = "manual override"
        logger.info("Manual override on %s: ratio_k=%s contrast_k=%s",
                    args.preset, cfg["RATIO_K"], _cut_label(args.contrast_k, cfg["RATIO_K"]))
    ck, rk = args.contrast_k, float(cfg["RATIO_K"])

    baseline = load_fovs(args.baseline, logger)
    target = load_fovs(args.target, logger)
    if not baseline:
        sys.exit(f"no usable FOV pairs under {args.baseline}")
    if not target:
        sys.exit(f"no usable FOV pairs under {args.target}")

    no_sidecar = [f for f in target + baseline if not f["_scale_from_sidecar"]]
    if no_sidecar:
        logger.warning("%d FOV(s) have no .json sidecar; using cohort default %.5f um/px "
                       "(flagged Scale_From_Sidecar=False)", len(no_sidecar), COHORT_40X_SCALE_UM_PX)
        for f in no_sidecar:
            logger.warning("    %s", os.path.basename(f["Paths"]["ThS"]))

    # ---- Phase 1 -----------------------------------------------------------
    baseline_stats = measure_baseline(baseline, cfg, preset, ck, logger)

    # ---- Phase 2 -----------------------------------------------------------
    logger.info("=" * 68)
    logger.info(" PHASE 2: TARGET COHORT — %d FOVs, preset %s: %s / %s, ratio_k=%s, contrast_k=%s",
                len(target), preset, cfg["RATIO_FORM"], cfg["FIELD_NORMALISATION"], rk, _cut_label(ck, rk))
    logger.info("=" * 68)

    img_dir = os.path.join(out_dir, "images")
    rows: List[Dict] = []
    for meta in target + baseline:      # baseline re-measured at the same preset
        res = analyse(meta, cfg, preset, contrast_k=ck)
        if res is None:
            logger.warning("unusable, skipped: %s", os.path.basename(meta["Paths"]["ThS"]))
            continue
        row = res["row"]
        row["Cohort_Role"] = "target" if meta in target else "baseline"
        if not args.no_images:
            paths = write_images(res, os.path.join(img_dir, row["Cohort_Role"]))
            row["Raw_Image"] = paths["raw"]
            row["Overlay_Image"] = paths["overlay"]
        rows.append(row)
        if row["Cohort_Role"] == "target":
            logger.info("  %-6s %-6s %-4s burden=%8.4f%%  plaques=%3d  tissue=%9.1f um2",
                        row["MouseID"], row["Tissue"], row["Slice"],
                        row["Plaque_Burden_Pct"], row["Plaque_Count"], row["Tissue_Area_um2"])

    if not rows:
        sys.exit("no FOV produced a usable measurement; nothing written")

    df = pd.DataFrame(rows)
    lead = ["Cohort_Role", "MouseID", "Genotype", "Tissue", "Slice", "FOV",
            "Plaque_Burden_Pct", "Plaque_Count", "Plaque_Area_um2", "Tissue_Area_um2"]
    df = df[[c for c in lead if c in df] + [c for c in df.columns if c not in lead]]
    csv_path = os.path.join(out_dir, "cohort_burden.csv")
    df.to_csv(csv_path, index=False)
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as fh:
        json.dump(run_manifest(preset, cfg, len(df)), fh, indent=2)

    # ---- Report ------------------------------------------------------------
    tgt = df[df.Cohort_Role == "target"]
    base = df[df.Cohort_Role == "baseline"]
    fp_objects = int(base["Plaque_Count"].sum())
    fp_fovs = int((base["Plaque_Count"] > 0).sum())

    report = {
        "generated": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "target_dir": os.path.abspath(args.target),
        "baseline_dir": os.path.abspath(args.baseline),
        "method": "dual evidence: local 520 brightness AND 520:580 ratio elevation; "
                  "noise-floor tissue mask on 580; pedestal-corrected",
        "preset": preset,
        "ratio_form": cfg["RATIO_FORM"],
        "field_normalisation": cfg["FIELD_NORMALISATION"],
        "tissue_sensitivity_scale": cfg.get("TISSUE_SENSITIVITY_SCALE"),
        "contrast_k": ck,
        "ratio_k": rk,
        "config_hash": config_hash(cfg),
        "calibration_status": status,
        "baseline_false_positive_objects": fp_objects,
        "baseline_fovs_with_false_positives": fp_fovs,
        "baseline_n_fovs": int(len(base)),
        "baseline_false_positive_rate_per_fov": (fp_objects / len(base)) if len(base) else 0.0,
        "baseline_mean_burden_pct": float(base["Plaque_Burden_Pct"].mean()) if len(base) else 0.0,
        "target_mean_burden_pct": float(tgt["Plaque_Burden_Pct"].mean()) if len(tgt) else 0.0,
        "target_total_plaques": int(tgt["Plaque_Count"].sum()),
        "target_n_fovs": int(len(tgt)),
        "fovs_without_sidecar": [os.path.basename(f["Paths"]["ThS"]) for f in no_sidecar],
        "cohort_default_scale_um_px": COHORT_40X_SCALE_UM_PX,
        "baseline_at_preset": baseline_stats,
    }
    with open(os.path.join(out_dir, "run_report.json"), "w") as fh:
        json.dump(report, fh, indent=2)

    logger.info("")
    logger.info("=" * 68)
    logger.info(" RESULTS")
    logger.info("=" * 68)
    logger.info(" BASELINE (WT) false positives : %d objects across %d/%d FOVs",
                fp_objects, fp_fovs, len(base))
    logger.info("   -> %.3f false positives per FOV; mean burden %.5f%%",
                report["baseline_false_positive_rate_per_fov"], report["baseline_mean_burden_pct"])
    logger.info(" TARGET  (FAD) : %d plaques across %d FOVs; mean burden %.4f%%",
                report["target_total_plaques"], len(tgt), report["target_mean_burden_pct"])
    logger.info("")
    for (mouse, tissue), grp in tgt.groupby(["MouseID", "Tissue"]):
        logger.info("   %-6s %-6s burden=%8.4f%%  plaques=%3d  (n=%d)",
                    mouse, tissue, grp["Plaque_Burden_Pct"].mean(),
                    int(grp["Plaque_Count"].sum()), len(grp))
    logger.info("")
    logger.info(" CSV    : %s", csv_path)
    logger.info(" Report : %s", os.path.join(out_dir, "run_report.json"))
    if not args.no_images:
        logger.info(" Images : %s", img_dir)


if __name__ == "__main__":
    main()
