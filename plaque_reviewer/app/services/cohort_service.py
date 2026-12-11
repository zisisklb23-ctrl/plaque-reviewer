"""Cohort sensitivity view: burden against the cut, 5xFAD against wild-type.

The same sensitivity on all images with burden plotted against it, a separate
cut for brain and for the eyes, and the statistical significance calculated
live. The numbers here are NOT recomputed by the app's own code:
they come from ``tools/sensitivity_sweep.py`` (``run_field`` per field,
``aggregate`` for mouse means and group mean ± SEM), so the app and the script
can never disagree.

Two sources, chosen on the page (default: the script's run when present):

* ``output/sensitivity_sweep/``  written by the script (all analysed fields);
* ``output/cohort_view/``        written by Recompute in the app, over whatever
  fields this installation can see (possibly only a few).

They are never merged and the newer one never silently replaces the other, so
a recompute over a few fields cannot stand in for the whole cohort.

When a source has ``summary.csv`` next to ``per_field.csv`` it is served as-is,
so the chart shows exactly the published table; otherwise it is aggregated
with the script's ``aggregate``.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import math
import os
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from plaque_reviewer.app import settings
from plaque_reviewer.app.services import storage
from plaque_reviewer.src.core.group_tests import genotype_contrast

logger = logging.getLogger("PlaqueReviewer")

TISSUES = ["Brain", "L-Eye", "R-Eye"]
# Tissues the statistics are reported for: each eye, and both eyes together
# (per mouse, the mean of its two eye means).
TEST_TISSUES = TISSUES + ["Retina"]
EYE_TISSUES = ("L-Eye", "R-Eye", "Retina")

# Plain-word names for the sweep's options. The script's own description is
# kept as the tooltip, so nothing is lost.
VARIANT_LABELS = {
    "thesis_aug": "August 2026 detector: 520/580 ratio, one median/MAD per field",
    "normdiff": "Normalised ratio (520−580)/(520+580)",
    "radial": "Cut varies with distance from centre",
    "normdiff+radial": "October 2026 detector: normalised ratio + distance-dependent cut, saturation in either channel",
    "bg100": "Wider local background (100 px)",
    "bg200": "Wider local background (200 px)",
    "sat520": "Saturation counted at 520 only",
    "normdiff+radial+sat520": "November 2026 detector (current): normalised ratio + distance-dependent cut, saturation at 520 only",
    "normdiff+sat520": "Normalised ratio, saturation at 520 only",
    "radial+sat520": "Cut varies with distance from centre, saturation at 520 only",
    "normdiff+radial+sat520+bg100": "November 2026 detector, wider local background (100 px)",
    "normdiff+radial+sat520+bg200": "November 2026 detector, wider local background (200 px)",
}

FIELD_COLUMNS = ["Filename", "MouseID", "Genotype", "Tissue", "Slice",
                 "Plaque_Count", "Plaque_Px", "Tissue_Px", "Plaque_Burden_Pct", "Plaque_Density_per_mm2"]
SUMMARY_COLUMNS = ["Tissue", "Genotype", "n_mice", "mean_burden", "sem_burden",
                   "n_fields", "fields_detected", "pct_fields_detected", "mean_density", "sem_density"]
# The two quantities the page can show, as named in the per-mouse table of
# tools/sensitivity_sweep.aggregate. Density (plaques per mm2) was added later;
# older sweeps have only burden.
METRICS = ("burden", "density")
TEST_COLUMNS = ["cut", "Tissue", "n_FAD", "n_WT", "FAD_mean", "WT_mean", "U", "p_exact", "p_floor",
                "cliffs_delta", "HL_shift", "HL_lo", "HL_hi", "HL_level"]


def sweep():
    """The sweep module, imported on first use (it pulls in the batch pipeline)."""
    from plaque_reviewer.tools import sensitivity_sweep
    return sensitivity_sweep


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
# One cache entry per source folder, refreshed when its files change.
_cache: Dict[str, Dict[str, Any]] = {}
_cache_lock = threading.Lock()

SOURCE_KINDS = ("sweep", "app")


def _sources() -> List[Dict[str, Any]]:
    """Available sources in display order: the sweep script's run first."""
    out = []
    for kind, folder in (("sweep", settings.SWEEP_DIR), ("app", settings.COHORT_DIR)):
        path = os.path.join(folder, "per_field.csv")
        if os.path.exists(path):
            out.append({"kind": kind, "dir": folder, "mtime": os.path.getmtime(path)})
    return out


def default_source() -> Optional[str]:
    """The sweep script's run when there is one (all analysed fields), otherwise
    whatever exists. Never "newest wins": a recompute on a smaller folder (a
    copy holding only a few fields) must not silently replace the full cohort."""
    kinds = [s["kind"] for s in _sources()]
    return "sweep" if "sweep" in kinds else (kinds[0] if kinds else None)


def _when(run_at: str) -> str:
    """'2026-10-17T01:20:00' -> '17 Oct 2026, 01:20'."""
    try:
        t = dt.datetime.fromisoformat(run_at)
        return f"{t.day} {t:%b %Y, %H:%M}"
    except ValueError:
        return run_at


def _label(kind: str, n_fields: int, run_at: str) -> str:
    when = _when(run_at)
    if kind == "sweep":
        return f"All analysed fields ({n_fields}, sweep script)"
    return f"Fields in this folder ({n_fields}, recomputed {when})"


def _load_one(src: Dict[str, Any]) -> Dict[str, Any]:
    summary_path = os.path.join(src["dir"], "summary.csv")
    key = (src["mtime"], os.path.getmtime(summary_path) if os.path.exists(summary_path) else None)
    hit = _cache.get(src["dir"])
    if hit and hit["key"] == key:
        return hit["data"]

    per_field = pd.read_csv(os.path.join(src["dir"], "per_field.csv"))
    density_missing = ("Plaque_Density_per_mm2" in per_field.columns and os.path.exists(summary_path)
                       and "mean_density" not in pd.read_csv(summary_path, nrows=0).columns)
    if (os.path.exists(summary_path) and os.path.getmtime(summary_path) >= src["mtime"] - 1
            and not density_missing):
        summary = pd.read_csv(summary_path)
        summary_from = "summary.csv"
    else:
        summary = sweep().aggregate(per_field)[1]
        summary_from = "aggregate(per_field.csv)"

    manifest: Dict[str, Any] = {}
    mpath = os.path.join(src["dir"], "manifest.json")
    if os.path.exists(mpath):
        with open(mpath, "r", encoding="utf-8") as fp:
            manifest = json.load(fp)

    order = list(sweep().VARIANTS)
    present = [v for v in order if v in set(per_field.variant)] + \
        sorted(set(per_field.variant) - set(order))
    run_at = manifest.get("run_at") or dt.datetime.fromtimestamp(src["mtime"]).isoformat(timespec="seconds")
    n_fields = int(per_field.Filename.nunique())
    data = {
        "per_field": per_field,
        "summary": summary,
        "source": {
            "kind": src["kind"], "label": _label(src["kind"], n_fields, run_at), "dir": src["dir"],
            "run_at": run_at, "when": _when(run_at), "n_fields": n_fields, "n_mice": int(per_field.MouseID.nunique()),
            "summary_from": summary_from,
        },
        "variants": present,
        "cuts": sorted(float(c) for c in per_field.cut.unique()),
    }
    _cache[src["dir"]] = {"key": key, "data": data}
    return data


def load(kind: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """One source's data (default: :func:`default_source`), or None if it does not exist."""
    kind = kind or default_source()
    src = next((s for s in _sources() if s["kind"] == kind), None)
    if src is None:
        return None
    with _cache_lock:
        return _load_one(src)


def sources_info() -> List[Dict[str, Any]]:
    """Every available source with its label, counts and date, for the switch."""
    out = []
    for s in _sources():
        with _cache_lock:
            info = _load_one(s)["source"]
        out.append({k: info[k] for k in ("kind", "label", "n_fields", "n_mice", "run_at", "when", "dir")})
    return out


def _clean(value: Any) -> Any:
    """JSON-safe scalar: numpy -> python, NaN -> None."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return None if math.isnan(f) else f
    return value


def has_density(data: Dict[str, Any]) -> bool:
    return "Plaque_Density_per_mm2" in data["per_field"].columns


def _records(df: pd.DataFrame, columns: List[str]) -> List[Dict[str, Any]]:
    columns = [c for c in columns if c in df.columns]   # older sweeps have no density
    return [{c: _clean(v) for c, v in zip(columns, row)}
            for row in df[columns].itertuples(index=False, name=None)]


def variant_info(names: List[str]) -> List[Dict[str, str]]:
    sw = sweep()
    return [{"id": v, "label": VARIANT_LABELS.get(v, v),
             "description": sw.VARIANTS[v][1] if v in sw.VARIANTS else v} for v in names]


def summary_rows(data: Dict[str, Any], variant: str) -> List[Dict[str, Any]]:
    s = data["summary"]
    s = s[s.variant == variant].sort_values(["Tissue", "Genotype", "cut"])
    return _records(s, ["cut"] + SUMMARY_COLUMNS)


_tests_lock = threading.Lock()


def tests_rows(data: Dict[str, Any], variant: str, metric: str = "burden") -> List[Dict[str, Any]]:
    """Exact 5xFAD-vs-wild-type statistics on mouse means, at every cut and tissue.

    ``metric`` is "burden" (% of tissue) or "density" (plaques per mm2); the test
    is the same on either, run on the per-mouse means of that quantity.

    Mouse means come from the sweep's own ``aggregate`` (the same per-mouse
    numbers the chart's mean ± SEM is built from), so the test, the chart and
    the published tables use one definition. Computed once per source and option: 19 cuts
    x 4 tissues, each an enumeration of at most 120 group assignments.
    """
    with _tests_lock:
        if metric not in METRICS:
            raise ValueError(f"unknown metric {metric!r}")
        if metric == "density" and not has_density(data):
            return []
        cached = data.setdefault("_tests", {}).get((variant, metric))
        if cached is not None:
            return cached
        pf = data["per_field"]
        per_mouse = sweep().aggregate(pf[pf.variant == variant])[0]
        rows = []
        for (cut, tissue), g in per_mouse.groupby(["cut", "Tissue"], sort=True):
            if tissue not in TEST_TISSUES:
                continue
            fad = g[g.Genotype == "FAD"][metric].to_numpy()
            wt = g[g.Genotype == "WT"][metric].to_numpy()
            if len(fad) == 0 or len(wt) == 0:
                continue
            rows.append({"cut": float(cut), "Tissue": tissue, **genotype_contrast(fad, wt)})
        rank = {t: i for i, t in enumerate(TEST_TISSUES)}
        rows.sort(key=lambda r: (rank[r["Tissue"]], r["cut"]))
        out = [{c: _clean(r[c]) for c in TEST_COLUMNS} for r in rows]
        data["_tests"][(variant, metric)] = out
        return out


def default_variant(data: Dict[str, Any]) -> str:
    """The option the page opens at: config REVIEWER["COHORT_DEFAULT_VARIANT"],
    the chosen detector (config.DEFAULT_DETECTOR_PRESET), when this source has it."""
    from plaque_reviewer.config import REVIEWER
    want = REVIEWER["COHORT_DEFAULT_VARIANT"]
    return want if want in data["variants"] else data["variants"][0]


def default_cuts(data: Dict[str, Any]) -> Dict[str, float]:
    """Where the page opens: config REVIEWER["COHORT_DEFAULT_CUTS"],
    each snapped to the nearest cut this source actually has."""
    from plaque_reviewer.config import REVIEWER
    want = REVIEWER["COHORT_DEFAULT_CUTS"]
    grid = data["cuts"]
    return {"Brain": min(grid, key=lambda c: abs(c - float(want["Brain"]))),
            "Eye": min(grid, key=lambda c: abs(c - float(want["Eye"])))}


def tissue_cuts(data: Dict[str, Any], cut: Optional[float] = None, brain_cut: Optional[float] = None,
                eye_cut: Optional[float] = None) -> Dict[str, float]:
    """The cut for each tissue: brain and eyes may differ.

    ``cut`` is the fallback for whichever of the two is not given. Every cut
    must be on the sweep grid."""
    brain = brain_cut if brain_cut is not None else cut
    eye = eye_cut if eye_cut is not None else cut
    if brain is None or eye is None:
        raise ValueError("give a cut, or both brain_cut and eye_cut")
    for c in (brain, eye):
        if not any(math.isclose(c, g) for g in data["cuts"]):
            raise ValueError(f"cut {c} is not on the sweep grid")
    return {"Brain": float(brain), **{t: float(eye) for t in EYE_TISSUES}}


def _at_cuts(df: pd.DataFrame, variant: str, cuts: Dict[str, float]) -> pd.DataFrame:
    """Rows of one option, each tissue at its own cut."""
    df = df[df.variant == variant]
    keep = np.zeros(len(df), dtype=bool)
    for tissue, c in cuts.items():
        keep |= (df.Tissue == tissue).to_numpy() & np.isclose(df.cut.to_numpy(), c)
    return df[keep]


def field_rows(data: Dict[str, Any], variant: str, cut: Optional[float] = None,
               brain_cut: Optional[float] = None, eye_cut: Optional[float] = None) -> List[Dict[str, Any]]:
    sel = _at_cuts(data["per_field"], variant, tissue_cuts(data, cut, brain_cut, eye_cut))
    tissue_rank = {t: i for i, t in enumerate(TISSUES)}
    sel = sel.assign(_t=sel.Tissue.map(tissue_rank).fillna(99),
                     _g=(sel.Genotype != "FAD").astype(int))
    sel = sel.sort_values(["_t", "_g", "MouseID", "Slice", "Filename"])
    return _records(sel, FIELD_COLUMNS)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export(variant: str, cut: Optional[float] = None, source: Optional[str] = None,
           brain_cut: Optional[float] = None, eye_cut: Optional[float] = None) -> Dict[str, str]:
    """Per-field table, group summary and statistics at the chosen cuts (brain
    and eyes may differ), from one source, as three CSVs in output/cohort_view/."""
    data = load(source)
    if data is None:
        raise ValueError("that data source is not available")
    if variant not in data["variants"]:
        raise ValueError(f"unknown option {variant!r}")
    cuts = tissue_cuts(data, cut, brain_cut, eye_cut)
    settings.ensure_output_dirs()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    tag = "allfields" if data["source"]["kind"] == "sweep" else "thisfolder"
    base = (f"cohort_{tag}_{variant.replace('+', '-')}_brain{cuts['Brain']:.2f}"
            f"_eye{cuts['L-Eye']:.2f}_{stamp}")

    fields = _at_cuts(data["per_field"], variant, cuts)
    summary = _at_cuts(data["summary"], variant, cuts)
    metrics = [m for m in METRICS if m == "burden" or has_density(data)]
    tests = pd.DataFrame([{"metric": m, **r} for m in metrics for r in tests_rows(data, variant, m)
                          if math.isclose(r["cut"], cuts[r["Tissue"]])], columns=["metric"] + TEST_COLUMNS)
    tests.insert(0, "variant", variant)
    tests["test"] = "exact two-sided Mann-Whitney on mouse means; Cliff's delta; Hodges-Lehmann shift (95% interval)"

    paths = {}
    for name, df in (("fields", fields), ("summary", summary), ("stats", tests)):
        path = settings.assert_write_allowed(os.path.join(settings.COHORT_DIR, f"{base}_{name}.csv"))
        storage.atomic_write_csv(path, df.assign(Source=data["source"]["label"], Source_Dir=data["source"]["dir"],
                                                 Source_Run_At=data["source"]["run_at"]))
        paths[name] = path
    logger.info("cohort export %s brain cut %.2f, eye cut %.2f -> %s",
                variant, cuts["Brain"], cuts["L-Eye"], paths["fields"])
    return paths


# --------------------------------------------------------------------------- #
# Recompute (background job)
# --------------------------------------------------------------------------- #
_job: Optional[Dict[str, Any]] = None
_job_lock = threading.Lock()


def app_fields() -> List[Dict[str, Any]]:
    """Every analysable field this installation can see, built exactly as the
    sweep script builds them (``load_fovs``: same exclusions, same scale).

    The validation phantom is left out: it is not a mouse."""
    from plaque_reviewer.pipelines.run_cohort_analysis import load_fovs

    log = logging.getLogger("PlaqueReviewer.cohort")
    roots: List[str] = []
    for d in settings.DATA_DIRS:
        if not os.path.isdir(d) or os.path.abspath(d) == os.path.abspath(settings.PHANTOM_DIR):
            continue
        groups = [os.path.join(d, g) for g in ("FAD", "WT") if os.path.isdir(os.path.join(d, g))]
        roots.extend(groups or [d])

    items = []
    for root in roots:
        for f in load_fovs(root, log):
            if f.get("Genotype") not in ("FAD", "WT"):
                continue
            items.append({
                "ths": f["Paths"]["ThS"], "auto": f["Paths"]["Auto"], "scale": f["_scale"],
                "meta": {"Filename": os.path.basename(f["Paths"]["ThS"]), "MouseID": f["MouseID"],
                         "Genotype": f["Genotype"], "Tissue": f["Tissue"], "Slice": f["Slice"]},
            })
    return items


def job_status() -> Optional[Dict[str, Any]]:
    with _job_lock:
        return dict(_job) if _job else None


def start_recompute() -> Dict[str, Any]:
    """Queue a full sweep (every option, every cut) over :func:`app_fields`."""
    global _job
    with _job_lock:
        if _job and _job["state"] in ("queued", "running"):
            raise RuntimeError("a recompute is already running")
        items = app_fields()
        if not items:
            raise ValueError("no analysable fields found")
        _job = {"state": "queued", "total": len(items), "completed": 0, "error": None,
                "started_at": dt.datetime.now().isoformat(timespec="seconds"), "finished_at": None,
                "n_variants": len(sweep().VARIANTS)}
        threading.Thread(target=_run, args=(items,), daemon=True, name="cohort-recompute").start()
        return dict(_job)


def _set(**kw) -> None:
    with _job_lock:
        if _job is not None:
            _job.update(kw)


def _quiet_run_field(item: Dict[str, Any], variants: List[str]) -> Dict[str, Any]:
    """``sweep.run_field`` with scikit-image's deprecation notices silenced.

    Runs in a worker process. Each field otherwise printed ~130 FutureWarnings
    about ``binary_closing`` (14,231 per Recompute), burying real messages in
    the server window. The pinned scikit-image behaves exactly as tested.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return sweep().run_field(item, variants)


def shutdown_workers() -> None:
    """Stop the Recompute worker processes (idle ones linger otherwise)."""
    try:
        from joblib.externals.loky import get_reusable_executor

        get_reusable_executor().shutdown(wait=False, kill_workers=True)
    except Exception:  # nothing to stop, or joblib changed its internals
        logger.debug("no recompute workers to stop", exc_info=True)


def _run(items: List[Dict[str, Any]]) -> None:
    from joblib import Parallel, delayed

    sw = sweep()
    variants = list(sw.VARIANTS)
    t0 = time.time()
    try:
        _set(state="running")
        n_jobs = max(1, min(len(items), (os.cpu_count() or 2) - 2))
        results = []
        for res in Parallel(n_jobs=n_jobs, return_as="generator_unordered")(
                delayed(_quiet_run_field)(it, variants) for it in items):
            results.append(res)
            with _job_lock:
                _job["completed"] += 1

        per_field = pd.DataFrame([r for res in results for r in res["rows"]])
        radial = pd.DataFrame([r for res in results for r in res["radial"]])
        per_field = per_field.sort_values(["variant", "cut", "Filename"], kind="stable")
        per_mouse, summary = sw.aggregate(per_field)

        settings.ensure_output_dirs()
        out = settings.COHORT_DIR
        w = lambda name: settings.assert_write_allowed(os.path.join(out, name))  # noqa: E731
        # Summary and manifest first, per_field last: per_field.csv is what
        # makes this source exist, so it must only appear (or change) once
        # everything it describes is on disk.
        # Every file is written atomically, so a crash mid-write leaves the
        # previous run intact rather than a half-written table.
        storage.atomic_write_csv(w("summary.csv"), summary)
        storage.atomic_write_csv(w("per_mouse.csv"), per_mouse)
        storage.atomic_write_csv(w("radial_profile.csv"), radial)
        storage.atomic_write_json(w("manifest.json"), {
            "run_at": dt.datetime.now().isoformat(timespec="seconds"),
            "source": "Plaque Reviewer recompute (tools/sensitivity_sweep.run_field + aggregate)",
            "n_fields": len(items), "cuts": sw.CUTS, "same_cut_all_tissues": True,
            "variants": {v: {"changes_from_august": sw.VARIANTS[v][0], "description": sw.VARIANTS[v][1]}
                         for v in variants},
            "seconds": round(time.time() - t0, 1)})
        storage.atomic_write_csv(w("per_field.csv"), per_field)
        logger.info("cohort recompute: %d fields in %.0f s -> %s", len(items), time.time() - t0, out)
        _set(state="done", finished_at=dt.datetime.now().isoformat(timespec="seconds"))
    except Exception as exc:  # reported to the UI; the previous results stay in place
        logger.exception("cohort recompute failed")
        _set(state="error", error=str(exc), finished_at=dt.datetime.now().isoformat(timespec="seconds"))
    finally:
        shutdown_workers()
