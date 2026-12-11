"""Segmentation engine adapter for the Plaque Reviewer.

The reviewer runs the SAME detector as the batch cohort pipeline
(``plaque_reviewer/src/core/ratio_segmentation.py``) so a FOV opened here reports
the same numbers as ``run_cohort_analysis``. Parity is asserted by
``tests/test_reviewer_parity.py``.

Detection is dual-evidence: a plaque is both locally brighter in 520
AND ratio-elevated in 520:580. The previous weighted-subtraction path detected
nothing at 40x and is no longer used.

The reviewer needs the *intermediate* products that the batch runner does not
return:

* ``corrected_clean`` — unmixed, zero-centered, CAA-suppressed signal. Required
  to re-threshold interactively and to extract region features.
* ``structure_mask``  — tissue extent. Required because plaque burden is
  normalised by tissue area, so any edit-time recomputation needs it.

To avoid a second, drifting copy of the science, this module imports every
mathematical operation from ``plaque_reviewer.src.core`` and reproduces only the
*call sequence* of ``process_single_fov``. Step-for-step
parity with the batch pipeline is asserted by
``tests/test_reviewer_parity.py`` — if the batch pipeline changes and this
adapter is not updated, that test fails rather than the reviewer silently
showing masks the pipeline would never produce.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from skimage.transform import resize

from plaque_reviewer.config import IMAGING, REVIEWER
from plaque_reviewer.config import COHORT_40X_SCALE_UM_PX, RATIO_SEG
from plaque_reviewer.src.core.ratio_segmentation import (
    detector_config, plaque_density_per_mm2, segment_by_ratio, tissue_mask, tissue_ratio_k,
)
from plaque_reviewer.src.utils.data_crawler import DataCrawler

from plaque_reviewer.app import settings

logger = logging.getLogger("PlaqueReviewer")

_crawler: Optional[DataCrawler] = None
_meta_index: Optional[Dict[str, Dict[str, Any]]] = None


# --------------------------------------------------------------------------- #
# Shared singletons
# --------------------------------------------------------------------------- #
def get_crawler() -> DataCrawler:
    """Return the process-wide crawler.

    ``DataCrawler`` walks every base dir at construction, so it is built once
    and reused. Uploads are not crawled (see :func:`resolve_meta`), so an upload
    needs no re-index; call :func:`reset_crawler` after the data folders change
    (``settings.configure``), e.g. in tests.
    """
    global _crawler
    if _crawler is None:
        _crawler = DataCrawler(settings.DATA_DIRS, logger, IMAGING)
    return _crawler


def reset_crawler() -> None:
    """Drop the cached crawler and meta index so the next call re-walks the data dirs."""
    global _crawler, _meta_index
    _crawler = None
    _meta_index = None


# The autofluorescence subtraction weight is GONE, not merely unused.
#
# It existed for ``520 - w*580``. The dual-evidence ratio detector does not
# subtract channels, so there is no weight to apply and nothing to calibrate:
# ``run_calibration.py`` is retired (it bisected against a self-defeating
# objective and locked weights above 1.0, i.e. subtracting more than the whole
# AF channel).
#
# It was carried as a dead field for a while: loaded at startup, threaded
# through the FOV context, published in the API and written into exports, while
# changing no pixel of any mask. That is exactly the "two sources of truth"
# hazard — a number sitting beside a burden figure implies it produced it.
# Removed outright so nothing can read a stale weight and believe it matters.


# --------------------------------------------------------------------------- #
# FOV context
# --------------------------------------------------------------------------- #
@dataclass
class FovContext:
    """Intermediate products for one FOV, reusable across interactive edits."""

    meta: Dict[str, Any]
    ths_img: np.ndarray
    auto_img: Optional[np.ndarray]
    corrected_clean: np.ndarray
    structure_mask: np.ndarray
    scale: float

    @property
    def tissue(self) -> str:
        return self.meta.get("Tissue", "Unknown")


def build_fov_context(meta: Dict[str, Any]) -> Optional[FovContext]:
    """Load a FOV and compute the tissue mask.

    Returns:
        Populated :class:`FovContext`, or ``None`` when the FOV is unusable
        (unreadable channel, mismatched shapes, or an empty tissue mask).
    """
    crawler = get_crawler()
    ths_path = meta["Paths"]["ThS"]
    auto_path = meta["Paths"].get("Auto")

    # A missing sidecar must not silently fall back to the 20x default, which
    # would inflate every area by 26x.
    if os.path.exists(ths_path.replace(".tif", ".json")):
        scale = crawler.get_pixel_scale(ths_path)
    else:
        scale = COHORT_40X_SCALE_UM_PX
        logger.warning("no sidecar for %s; using cohort default %.5f um/px",
                       os.path.basename(ths_path), scale)

    ths_img, auto_img = crawler.load_channels(ths_path, auto_path)
    if ths_img is None:
        return None
    if auto_img is None:
        logger.warning("no 580 pair for %s; ratio detection needs both channels",
                       os.path.basename(ths_path))
        return None
    if auto_img.shape != ths_img.shape:
        auto_img = resize(auto_img, ths_img.shape, preserve_range=True).astype(auto_img.dtype)

    struct = tissue_mask(auto_img)
    if struct.sum() == 0:
        return None

    # Pedestal-corrected 520 signal. Used for the region intensity features in
    # learning_service; it is NOT the detection input (see segment_context).
    corrected = np.clip(ths_img.astype(np.float64) - float(RATIO_SEG["PEDESTAL_COUNTS"]), 0.0, None)

    return FovContext(
        meta=meta,
        ths_img=ths_img,
        auto_img=auto_img,
        corrected_clean=corrected,
        structure_mask=struct,
        scale=scale,
    )


def unusable_reason(meta: Dict[str, Any]) -> str:
    """Plain-language reason :func:`build_fov_context` returned None."""
    name = os.path.basename(meta["Paths"]["ThS"])
    auto = meta["Paths"].get("Auto")
    if not auto or not os.path.exists(auto):
        return (f"{name} cannot be analysed: its 580 nm partner file is missing. "
                "The detector needs both channels.")
    if not os.path.exists(meta["Paths"]["ThS"]):
        return f"{name} cannot be analysed: the 520 nm file is missing."
    return (f"{name} cannot be analysed: one of its two images could not be read, "
            "or no tissue was found in it.")


def segment_context(ctx: FovContext, k: Optional[float] = None,
                    preset: Optional[str] = None) -> np.ndarray:
    """Detect plaques in a prepared context.

    Args:
        ctx: Context from :func:`build_fov_context`.
        k: Interactive sensitivity override, mapped to the ratio cut. ``None``
            uses the preset's operating point, which is what the batch cohort
            runner uses — so an untouched FOV in the reviewer matches the CSV.
        preset: Detector preset (config.DETECTOR_PRESETS). ``None`` is the chosen
            default; a saved correction passes the detector it was made on.

    Returns:
        The boolean plaque mask.
    """
    cfg = detector_config(preset)
    base_k = float(cfg["RATIO_K"]) if k is None else float(k)
    result = segment_by_ratio(
        ctx.ths_img,
        ctx.auto_img,
        ctx.scale,
        ratio_k=tissue_ratio_k(ctx.tissue, base_k, cfg),
        config=cfg,
    )
    if result is None:
        return np.zeros(ctx.structure_mask.shape, dtype=bool)
    mask, _tissue, _diag = result
    return mask


def validate_k(k: float) -> float:
    """Reject a sensitivity outside the supported range.

    Maps to the ratio cut in ``RATIO_SEG``; lower means more detections. Refused
    rather than clamped so an out-of-range request surfaces as an error instead
    of silently producing a different threshold than asked for.
    """
    k_min, k_max = REVIEWER["K_MIN"], REVIEWER["K_MAX"]
    if not (k_min <= k <= k_max):
        raise ValueError(f"sensitivity {k} outside supported range [{k_min}, {k_max}]")
    return float(k)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics_from_pipeline(final_mask: np.ndarray, ctx: FovContext) -> Dict[str, Any]:
    """Metrics for an unedited detector mask.

    ``Plaque_Count`` is the number of connected components, matching
    ``ratio_segmentation.measure`` so the reviewer and the batch CSV agree. (The
    20x size bins that used to ride along here started at 15 um2, below which
    real 40x cores fall; they were dropped when the detector was frozen.)
    """
    from skimage import morphology as _morph

    total_area_um2 = float(ctx.structure_mask.sum()) * (ctx.scale ** 2)
    plaque_area_um2 = float(final_mask.sum()) * (ctx.scale ** 2)
    burden_pct = (plaque_area_um2 / total_area_um2 * 100.0) if total_area_um2 > 0 else 0.0

    metrics: Dict[str, Any] = {
        "Plaque_Burden_Pct": burden_pct,
        "Plaque_Area_um2": plaque_area_um2,
        "Total_Area_um2": total_area_um2,
        "Plaque_Count": int(_morph.label(final_mask).max()),
    }
    metrics["Plaque_Density_per_mm2"] = plaque_density_per_mm2(metrics["Plaque_Count"], total_area_um2)
    return metrics


def metrics_from_edited_mask(mask: np.ndarray, ctx: FovContext) -> Dict[str, Any]:
    """Metrics for an operator-corrected mask.

    Deliberately does NOT re-apply :func:`filter_plaques`. Once the operator has
    adjudicated a region, re-running the shape/size gate would silently delete
    plaques they just painted in — the filter exists to triage *automated*
    candidates, not to overrule a human decision. Count is therefore the number
    of connected components in the corrected mask.

    Consequence: for a corrected FOV, ``Plaque_Count`` is a connected-component
    count, whereas the batch pipeline's count is a sum of accepted size bins.
    They agree on an unedited mask (every accepted region is one component) and
    may diverge once edits merge or split regions. Exports record which
    provenance produced the number.
    """
    from skimage import morphology as _morph

    # Plaque is counted inside tissue only, so burden can never exceed 100%.
    # (Replay already clips edits to tissue; this is the belt to that brace.)
    mask = np.logical_and(mask, ctx.structure_mask)
    total_area_um2 = float(ctx.structure_mask.sum()) * (ctx.scale ** 2)
    plaque_area_um2 = float(mask.sum()) * (ctx.scale ** 2)
    burden_pct = (plaque_area_um2 / total_area_um2 * 100.0) if total_area_um2 > 0 else 0.0
    labeled = _morph.label(mask)

    return {
        "Plaque_Burden_Pct": burden_pct,
        "Plaque_Area_um2": plaque_area_um2,
        "Total_Area_um2": total_area_um2,
        "Plaque_Count": int(labeled.max()),
        "Plaque_Density_per_mm2": plaque_density_per_mm2(int(labeled.max()), total_area_um2),
    }


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _get_meta_index() -> Dict[str, Dict[str, Any]]:
    """ThS path -> metadata, built once.

    ``scan_eligible_pairs`` walks the whole index and logs a warning for every
    unpaired FOV, so calling it per request both re-does O(n) work and floods
    the log. It is cached here and invalidated by :func:`reset_crawler`.
    """
    global _meta_index
    if _meta_index is None:
        _meta_index = {
            meta["Paths"]["ThS"]: meta
            for meta in get_crawler().scan_eligible_pairs(["all"])
        }
    return _meta_index


def upload_partner_name(name: str) -> Optional[str]:
    """The 580 file name that belongs to an uploaded 520 file name, or None.

    Lab files are named "FAD3Leye520S4.tif" / "FAD3Leye580S4.tif"; the older
    cohort export uses "_ThS" / "_Autofluorescence". The extension is matched
    without regard to case and kept as it was, so "x_ThS.TIF" pairs with
    "x_Autofluorescence.TIF".
    """
    stem, ext = os.path.splitext(name)
    if ext.lower() not in (".tif", ".tiff"):
        return None
    if stem.endswith("_ThS"):
        return stem[: -len("_ThS")] + "_Autofluorescence" + ext
    at = stem.rfind("520")
    if at < 0:
        return None
    return stem[:at] + "580" + stem[at + 3:] + ext


def find_meta(ths_path: str) -> Optional[Dict[str, Any]]:
    """Look up crawler metadata for a ThS path."""
    return _get_meta_index().get(ths_path)


def resolve_meta(ths_path: str) -> Dict[str, Any]:
    """Resolve metadata for any ThS path the reviewer is allowed to open.

    Handles both crawler-indexed acquisitions and ad-hoc uploads sitting in
    ``output/uploads/``. Any other location is refused, so a crafted path cannot
    make the server read arbitrary files off disk.

    Raises:
        FileNotFoundError: if the path is neither indexed nor a known upload.
    """
    meta = find_meta(ths_path)
    if meta is not None:
        return meta

    resolved = os.path.abspath(ths_path)
    upload_root = os.path.abspath(settings.UPLOAD_DIR) + os.sep
    if resolved.startswith(upload_root) and os.path.exists(resolved):
        from plaque_reviewer.src.utils.naming import parse_filename

        meta = parse_filename(resolved)
        # The 580 partner of an upload: the same name the upload route stored
        # it under (upload_partner_name), then the older spellings.
        folder, base = os.path.split(resolved)
        candidates = []
        partner = upload_partner_name(base)
        if partner is not None:
            candidates.append(os.path.join(folder, partner))
        candidates.append(resolved.replace("_ThS.tif", "_Autofluorescence.tif"))
        at = base.rfind("520")
        if at >= 0:
            candidates.append(os.path.join(folder, base[:at] + "580" + base[at + 3:]))
        auto_guess = next((c for c in candidates if c != resolved and os.path.exists(c)), None)
        meta["Paths"] = {"ThS": resolved, "Auto": auto_guess}
        return meta

    raise FileNotFoundError(f"unknown FOV: {ths_path}")


def scan_all() -> List[Dict[str, Any]]:
    """Return every eligible ThS/AF pair known to the crawler."""
    return list(_get_meta_index().values())
