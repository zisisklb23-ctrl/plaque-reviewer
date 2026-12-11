"""Thioflavin-S detection by 520:580 intensity ratio.

Rationale
---------
ThS and tissue autofluorescence both emit into the 520 and 580 channels, but
with different relative intensities: ThS is comparatively far brighter at 520.
The discriminator is therefore the *ratio* 520/580, not the difference.

The previously used weighted subtraction (``520 - w*580``) removes the plaque
along with the background, because a plaque is bright in both channels. Measured
across the 46-FOV 40x cohort it returned 0 plaques for FAD as well as WT — no
discrimination whatsoever.

Method
------
1. Remove the detector DC pedestal from both channels.
2. Light Gaussian smoothing, so shot noise in a near-zero denominator cannot
   manufacture extreme ratios.
3. r = smoothed(520) / smoothed(580).
4. Tissue extent from the 580 channel by detector noise floor, or the whole
   frame when the section fills it (see tissue_mask). Histogram-shape methods
   (Li, Otsu, Triangle) are unusable here: they key off the bright
   autofluorescence tail, so a plaque-rich field reports less tissue and its
   burden is inflated by a shrinking denominator.
5. Positive where r exceeds the field's own median tissue ratio by k robust
   deviations (MAD). Per-field normalisation absorbs gain differences between
   acquisitions. Opt-in alternative (CUT_MODE "percent_above_median"): positive
   where r, and the local contrast, are both P % above their field medians.
6. Saturated pixels inside tissue are ThS-positive by construction: both channels
   clip at 65535 so the ratio is uninformative there, but only a very bright
   object saturates.

``k`` is calibrated against wild-type, which carries no amyloid, so every WT
detection is a false positive by definition.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import ndimage
from skimage import filters, morphology
from skimage import measure as skmeasure  # aliased: this module defines its own measure()

from plaque_reviewer.config import DEFAULT_DETECTOR_PRESET, DETECTOR_PRESETS, RATIO_SEG


def _drop_small_objects(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Remove connected objects (4-connectivity) with fewer than ``min_px`` pixels.

    Written out rather than calling skimage.morphology.remove_small_objects,
    whose cut moved between releases: 0.24 removes objects *smaller than*
    min_size, 0.26 objects *smaller than or equal to* it. An object of exactly
    the minimum size (315 px at 3 um2) therefore survived in the environment
    that produced the published numbers and vanished on Python 3.14 /
    scikit-image 0.26, moving 4 of 107 fields by one object. This keeps the
    published rule (keep >= min_px) on every version.
    """
    labels, n = ndimage.label(mask)   # default structure = 4-connectivity, as skimage's connectivity=1
    if n == 0:
        return mask.astype(bool, copy=True)
    keep = np.bincount(labels.ravel()) >= int(min_px)
    keep[0] = False
    return keep[labels]


def has_background(auto_img: np.ndarray, config: Optional[Dict] = None) -> bool:
    """Whether the frame contains empty (non-tissue) background at all.

    Empty background is where no light reached the detector, so it sits AT the
    DC pedestal. Real tissue — however dim — sits measurably above it. This is a
    physical test on the detector floor, deliberately not a histogram-shape one:
    a full-tissue frame still has a "darkest quartile", which is exactly what
    misled the noise-floor threshold into discarding half of every section.

    Measured separation on real acquisitions is absolute: the synthetic phantom
    has 42% of pixels at the pedestal, while all 78 frames of the Jul 2026 40x
    delivery have 0.0000% within 1000 counts of it (darkest pixel +1763).
    """
    cfg = config if config is not None else RATIO_SEG
    pedestal = float(cfg["PEDESTAL_COUNTS"])
    tol = float(cfg.get("TISSUE_BACKGROUND_TOLERANCE_COUNTS", 500.0))
    min_frac = float(cfg.get("TISSUE_BACKGROUND_MIN_FRAC", 0.005))
    at_floor = float(np.mean(auto_img.astype(np.float64) <= pedestal + tol))
    return at_floor >= min_frac


def tissue_mask(auto_img: np.ndarray, config: Optional[Dict] = None) -> np.ndarray:
    """Tissue extent from the 580 channel, by noise floor rather than histogram.

    The burden denominator must depend on how much tissue is in the frame, NOT
    on how bright that tissue happens to be. Histogram-shape thresholds (Li,
    Otsu, Triangle) are dragged upward by bright plaques, so a plaque-rich field
    reports less tissue and its burden is inflated by a shrinking denominator —
    the failure mode that produced 21-41% "burden" on FAD brain fields whose
    tissue mask had collapsed below 11% of frame.

    Tissue is instead everything above the detector noise floor, estimated from
    the darkest quartile (background by construction), then closed and hole-
    filled so the interior of a section counts as tissue even where a given
    pixel is dim.

    When the frame holds no background at all — the section fills it edge to
    edge — there is nothing to estimate a floor FROM, and the darkest quartile
    is just dim tissue. The mask is then the whole frame. See has_background().
    """
    cfg = config if config is not None else RATIO_SEG
    if not has_background(auto_img, cfg):
        return np.ones(auto_img.shape, dtype=bool)

    pedestal = float(cfg["PEDESTAL_COUNTS"])
    a = np.clip(auto_img.astype(np.float64) - pedestal, 0.0, None)
    smooth = filters.gaussian(a, sigma=float(cfg["TISSUE_SMOOTH_SIGMA_PX"]))

    background = smooth[smooth <= np.percentile(smooth, float(cfg["TISSUE_BACKGROUND_PCTILE"]))]
    if background.size == 0:
        return smooth > 0
    sigma = float(np.std(background))
    if sigma <= 0:
        # Uniform background (e.g. a synthetic phantom): anything above it is tissue.
        return smooth > float(np.median(background))

    cut = float(np.median(background)) + float(cfg["TISSUE_FLOOR_SIGMA"]) * sigma
    mask = smooth > cut
    mask = ndimage.binary_fill_holes(mask)
    mask = morphology.binary_closing(mask, morphology.disk(int(cfg["TISSUE_CLOSING_RADIUS_PX"])))
    return _drop_small_objects(mask, int(cfg["TISSUE_MIN_OBJECT_PX"]))


def tissue_ratio_k(tissue: str, base_ratio_k: float,
                   config: Optional[Dict] = None) -> float:
    """The operating point for one tissue.

    The frozen detector uses one cut for every tissue. A preset may still carry
    TISSUE_SENSITIVITY_SCALE (only "thesis_aug" does: brain at 0.75 x the cut),
    and both the reviewer and the batch runner call this, so a tissue can only
    ever have one operating point for a given preset.
    """
    cfg = config if config is not None else RATIO_SEG
    scale = cfg.get("TISSUE_SENSITIVITY_SCALE", {}).get(tissue, 1.0)
    return float(base_ratio_k) * float(scale)


# Keys of a preset that describe where it came from rather than the detector.
_PRESET_LABEL_KEYS = ("SWEEP_VARIANT",)


def detector_config(preset: Optional[str] = None) -> Dict:
    """RATIO_SEG with a named preset applied (config.DETECTOR_PRESETS).

    ``None`` means config.DEFAULT_DETECTOR_PRESET. Unknown names are refused,
    so a typo cannot silently run the default detector.
    """
    name = DEFAULT_DETECTOR_PRESET if preset is None else preset
    if name not in DETECTOR_PRESETS:
        raise ValueError(f"unknown detector preset {name!r}; known: {sorted(DETECTOR_PRESETS)}")
    over = {k: v for k, v in DETECTOR_PRESETS[name].items() if k not in _PRESET_LABEL_KEYS}
    return {**RATIO_SEG, **over}


def config_hash(cfg: Dict) -> str:
    """Short, stable fingerprint of a detector configuration.

    Written into every cohort_burden.csv row so a table records which detector
    made it. Sorted JSON, so key order does not matter.
    """
    blob = json.dumps(cfg, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:12]


def _robust_z(values: np.ndarray, within: np.ndarray) -> np.ndarray:
    """Robust z-score of ``values``, standardised over the ``within`` region.

    Median/MAD rather than mean/SD: a field containing plaques would otherwise
    have its own signal inflate the scale it is being judged against.
    """
    ref = values[within]
    med = float(np.median(ref))
    mad = float(np.median(np.abs(ref - med))) * 1.4826
    if mad <= 0:
        return np.zeros_like(values)
    return (values - med) / mad


def _robust_z_radial(values: np.ndarray, within: np.ndarray, n_rings: int) -> np.ndarray:
    """Robust z-score whose median and MAD vary with distance from the frame centre.

    The ``within`` pixels are split into ``n_rings`` rings about the frame centre
    holding equal numbers of pixels, so every ring's MAD rests on the same sample
    size (rings of equal width would give the outer rings far more pixels, and a
    wider MAD for that reason alone). Median and MAD are taken per ring and
    linearly interpolated in radius between ring centres, so the effective cut
    changes smoothly from the centre to the edge rather than in steps.

    With one ring this is exactly ``_robust_z``.
    """
    h, w = values.shape
    yy, xx = np.indices((h, w))
    rr = np.hypot(yy - (h - 1) / 2.0, xx - (w - 1) / 2.0)
    r_in = rr[within]
    ref_all = values[within]
    if n_rings <= 1 or r_in.size == 0:
        return _robust_z(values, within)

    edges = np.quantile(r_in, np.linspace(0.0, 1.0, int(n_rings) + 1))
    ring = np.clip(np.searchsorted(edges, r_in, side="right") - 1, 0, int(n_rings) - 1)
    centres, meds, mads = [], [], []
    for i in range(int(n_rings)):
        ref = ref_all[ring == i]
        if ref.size == 0:
            continue
        med = float(np.median(ref))
        mad = float(np.median(np.abs(ref - med))) * 1.4826
        if mad <= 0:
            continue
        centres.append(float(np.median(r_in[ring == i])))
        meds.append(med)
        mads.append(mad)
    if not centres:
        return np.zeros_like(values)
    med_map = np.interp(rr, centres, meds)
    mad_map = np.interp(rr, centres, mads)
    return (values - med_map) / mad_map


def _reject_line_artifacts(mask: np.ndarray, cfg: Dict) -> Tuple[np.ndarray, int]:
    """Drop near-linear objects: scan-line artifacts, not plaques.

    Measured over detected objects, wild-type artifacts have median eccentricity
    0.979 (56% above 0.97) while real plaques sit at 0.822 (4% above). The cut is
    kept permissive so an irregular plaque survives.
    """
    max_ecc = float(cfg.get("MAX_ECCENTRICITY", 0.98))
    min_area = int(cfg.get("ECCENTRICITY_MIN_AREA_PX", 20))

    labelled = morphology.label(mask)
    if labelled.max() == 0:
        return mask, 0

    out = mask.copy()
    rejected = 0
    for region in skmeasure.regionprops(labelled):
        if region.area < min_area:
            continue
        if region.eccentricity > max_ecc:
            out[labelled == region.label] = False
            rejected += 1
    return out, rejected


def evidence_maps(
    ths_img: np.ndarray,
    auto_img: np.ndarray,
    config: Optional[Dict] = None,
    with_contrast: bool = True,
) -> Optional[Dict[str, np.ndarray]]:
    """Everything the detector computes before a cut is applied.

    Kept separate from :func:`mask_from_evidence` so a sensitivity sweep can
    compute the expensive part (smoothing, tissue mask, local background,
    z-scores) once per field and then apply many cuts to it. Calling the two in
    sequence is exactly :func:`segment_by_ratio`.

    Returns ``None`` when the tissue mask is empty (nothing to normalise against).
    """
    cfg = config if config is not None else RATIO_SEG

    if ths_img.shape != auto_img.shape:
        raise ValueError(f"channel shape mismatch: {ths_img.shape} vs {auto_img.shape}")

    pedestal = float(cfg["PEDESTAL_COUNTS"])
    sat_level = cfg["SATURATION_COUNTS"]
    if cfg.get("SATURATION_CHANNELS", "either") == "520":
        saturated = ths_img >= sat_level
    else:
        saturated = (ths_img >= sat_level) | (auto_img >= sat_level)

    ths = np.clip(ths_img.astype(np.float64) - pedestal, 0.0, None)
    auto = np.clip(auto_img.astype(np.float64) - pedestal, 0.0, None)

    sigma = float(cfg["SMOOTH_SIGMA_PX"])
    ths_s = filters.gaussian(ths, sigma=sigma)
    auto_s = filters.gaussian(auto, sigma=sigma)

    tissue = tissue_mask(auto_img, cfg)
    if tissue.sum() == 0:
        return None

    if cfg.get("RATIO_FORM", "ratio") == "normalised_difference":
        # Bounded in [-1, 1]; the sum is floored at 1 count for the same reason
        # the ratio's denominator is.
        ratio = (ths_s - auto_s) / np.maximum(ths_s + auto_s, 1.0)
    else:
        # Denominator floored at 1 count: below that the ratio is noise, not signal.
        ratio = ths_s / np.maximum(auto_s, 1.0)

    if cfg.get("FIELD_NORMALISATION", "global") == "radial":
        rings = int(cfg.get("RADIAL_RINGS", 8))
        zscore = lambda v: _robust_z_radial(v, tissue, rings)  # noqa: E731
    else:
        zscore = lambda v: _robust_z(v, tissue)  # noqa: E731
    ratio_z = zscore(ratio)

    contrast = contrast_z = None
    if with_contrast:
        background = filters.gaussian(ths, sigma=float(cfg["BACKGROUND_SIGMA_PX"]))
        contrast = ths_s / np.maximum(background, 1.0)
        contrast_z = zscore(contrast)

    return {"ths": ths, "ratio": ratio, "ratio_z": ratio_z, "contrast": contrast,
            "contrast_z": contrast_z, "tissue": tissue, "saturated": saturated}


def mask_from_evidence(
    maps: Dict[str, np.ndarray],
    scale_um_px: float,
    ratio_k: Optional[float] = None,
    contrast_k: Optional[float] = None,
    mad_k: Optional[float] = None,
    config: Optional[Dict] = None,
    percent: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Apply a cut to :func:`evidence_maps` output: ``(plaque_mask, tissue, diagnostics)``.

    With ``CUT_MODE == "percent_above_median"`` the two tests are expressed as one
    percentage P (``percent``, else ``PERCENT_ABOVE_MEDIAN``) instead of robust
    spreads: ratio >= (1 + P/100) x median(ratio) and contrast >= (1 + P/100) x
    median(contrast), medians over the field's tissue. Every later step is shared.
    """
    cfg = config if config is not None else RATIO_SEG
    ths, ratio, ratio_z = maps["ths"], maps["ratio"], maps["ratio_z"]
    tissue, saturated = maps["tissue"], maps["saturated"]

    legacy = mad_k is not None
    percent_mode = cfg.get("CUT_MODE", "robust_z") == "percent_above_median"
    pct_diag: Dict = {}
    if percent is not None and not percent_mode:
        raise ValueError("percent given but CUT_MODE is not 'percent_above_median'")
    if percent_mode:
        if legacy:
            raise ValueError("percent cut mode has no legacy single-evidence path (mad_k)")
        if cfg.get("FIELD_NORMALISATION", "global") != "global":
            raise ValueError("percent cut mode uses one median per field; set FIELD_NORMALISATION='global'")
        if maps.get("contrast") is None:
            raise ValueError("evidence_maps was computed without the contrast map")
        p = percent if percent is not None else cfg.get("PERCENT_ABOVE_MEDIAN")
        if p is None:
            raise ValueError("percent cut mode needs a percent (argument or PERCENT_ABOVE_MEDIAN)")
        factor = 1.0 + float(p) / 100.0
        rt = factor * float(np.median(ratio[tissue]))
        ct = factor * float(np.median(maps["contrast"][tissue]))
        mask = (ratio >= rt) & (maps["contrast"] >= ct) & tissue
        rk = ck = None
        pct_diag = {"cut_mode": "percent_above_median", "percent": float(p),
                    "ratio_threshold": rt, "contrast_threshold": ct}
    elif legacy:
        # Single-evidence path, preserved for reproducibility.
        rk = float(mad_k)
        mask = (ratio_z > rk) & tissue
        ck = None
    else:
        if maps["contrast_z"] is None:
            raise ValueError("evidence_maps was computed without the contrast map")
        rk = float(cfg["RATIO_K"] if ratio_k is None else ratio_k)
        # Derived, not independent: one operating point = one number, so the
        # reviewer and the batch runner cannot drift apart.
        ck = float(contrast_k) if contrast_k is not None else rk * float(cfg["CONTRAST_PER_RATIO"])
        mask = (maps["contrast_z"] > ck) & (ratio_z > rk) & tissue

    # A saturated core inside tissue is ThS-positive by construction: both
    # channels clip so the ratio is uninformative, but only a very bright
    # object saturates in the first place.
    mask = mask | (saturated & tissue)

    # POSITIVITY GATE. A pixel that collected no photons cannot be a plaque, no
    # matter what the z-scores say about it.
    #
    # Both z-scores are standardised by the MAD of their own field. On a frame
    # that contains true empty background the median ratio sits near zero and
    # the MAD is vanishingly small, so ANY smoothing bleed from a nearby bright
    # pixel scores as an enormous z: measured on a synthetic sparse-signal frame,
    # pixels sitting at EXACTLY the detector pedestal reached ratio_z 38 and
    # contrast_z 41, and 2662 of them entered the mask at the k=1.0 default.
    #
    # This is the same failure shape as the Phansalkar underflow found on 2026-07-15
    # (there: uniform_filter roundoff made the threshold negative, so
    # `0.0 > -3.6e-20` admitted pure background). Lowering the operating point
    # for recall re-opened it in the ratio detector, which is why the gate is
    # applied here rather than left to the shape filters downstream.
    #
    # The cut is on the RAW pedestal-corrected 520 signal, not the smoothed one,
    # so bleed cannot manufacture eligibility. It removes nothing from the real
    # cohort, whose darkest pixel sits 1763 counts above the pedestal.
    mask = mask & (ths > float(cfg.get("MIN_SIGNAL_COUNTS", 0.0)))

    min_px = max(4, int(round(float(cfg["MIN_OBJECT_UM2"]) / (scale_um_px ** 2))))
    mask = _drop_small_objects(mask, min_px)

    rejected_lines = 0
    if not legacy:
        mask = morphology.binary_closing(mask, morphology.disk(2))
        mask, rejected_lines = _reject_line_artifacts(mask, cfg)

    diagnostics = {
        "mode": "ratio_only" if legacy else "dual_evidence",
        "contrast_k": ck,
        "ratio_k": rk,
        "median_tissue_ratio": float(np.median(ratio[tissue])),
        "min_object_px": int(min_px),
        "saturated_px": int(saturated.sum()),
        "saturated_in_tissue_px": int((saturated & tissue).sum()),
        "tissue_px": int(tissue.sum()),
        "line_artifacts_rejected": int(rejected_lines),
        **pct_diag,   # empty in the default mode, so its diagnostics are unchanged
    }
    return mask, tissue, diagnostics


def segment_by_ratio(
    ths_img: np.ndarray,
    auto_img: np.ndarray,
    scale_um_px: float,
    mad_k: Optional[float] = None,
    contrast_k: Optional[float] = None,
    ratio_k: Optional[float] = None,
    config: Optional[Dict] = None,
    percent: Optional[float] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, Dict]]:
    """Detect ThS-positive regions from a 520/580 channel pair.

    Requires two independent pieces of evidence:

      (a) LOCAL BRIGHTNESS — the 520 signal is elevated relative to its own
          local background, so a plaque stands out from the tissue around it
          regardless of that field's overall gain.
      (b) RATIO ELEVATION — 520:580 is elevated versus the field's tissue, which
          is what separates Thioflavin-S from autofluorescence (both are bright,
          but autofluorescence is bright in *both* channels).

    Noise satisfies neither; autofluorescent structure satisfies only (a);
    a plaque satisfies both. Requiring the conjunction is what allows each
    threshold to sit low enough to be sensitive.

    Args:
        ths_img: Raw 520 nm channel.
        auto_img: Raw 580 nm channel, same shape.
        scale_um_px: Pixel scale, used for the minimum object area.
        mad_k: Legacy ratio-only cut. When given, (a) is disabled and the old
            single-evidence behaviour is reproduced exactly.
        contrast_k: Override for the local-brightness cut.
        ratio_k: Override for the ratio cut.
        config: Override for ``RATIO_SEG`` (testing, and the options under review).
        percent: The cut in percent above the field median, used only when
            ``CUT_MODE`` is ``"percent_above_median"``.

    Returns:
        ``(plaque_mask, tissue_mask, diagnostics)``, or ``None`` when the tissue
        mask is empty (nothing to normalise against).
    """
    cfg = config if config is not None else RATIO_SEG
    maps = evidence_maps(ths_img, auto_img, cfg, with_contrast=mad_k is None)
    if maps is None:
        return None
    return mask_from_evidence(maps, scale_um_px, ratio_k=ratio_k, contrast_k=contrast_k,
                              mad_k=mad_k, config=cfg, percent=percent)


UM2_PER_MM2 = 1e6


def plaque_density_per_mm2(count: int, tissue_area_um2: float) -> float:
    """Plaques per mm2 of tissue (added 22 Oct 2026: plaques per unit area, as
    in published 5xFAD counts). Reported per mm2 rather than per um2 so the
    values read as whole numbers: one plaque in a 100 x 100 um field is 100 /mm2.
    """
    return (count / tissue_area_um2 * UM2_PER_MM2) if tissue_area_um2 > 0 else 0.0


def measure(mask: np.ndarray, tissue: np.ndarray, scale_um_px: float) -> Dict:
    """Burden, object count, density, and areas for a detection mask.

    Burden is normalised by tissue area, matching the existing pipeline
    definition so values remain comparable in meaning (though not in magnitude,
    since the detector changed). Density is the object count over the same
    tissue area, in plaques per mm2.
    """
    px2 = scale_um_px ** 2
    plaque_px = int(mask.sum())
    tissue_px = int(tissue.sum())
    labelled = morphology.label(mask)
    count = int(labelled.max())
    return {
        "Plaque_Burden_Pct": (plaque_px / tissue_px * 100.0) if tissue_px else 0.0,
        "Plaque_Count": count,
        "Plaque_Density_per_mm2": plaque_density_per_mm2(count, tissue_px * px2),
        "Plaque_Area_um2": plaque_px * px2,
        "Tissue_Area_um2": tissue_px * px2,
        "Plaque_Px": plaque_px,
        "Tissue_Px": tissue_px,
    }
