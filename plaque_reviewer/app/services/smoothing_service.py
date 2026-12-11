"""Smoothing check for one field: which detected objects depend on the pre-smoothing.

The detector smooths both channels with a Gaussian (``SMOOTH_SIGMA_PX``) before
it scores a pixel. For the field on screen this runs the same detector a second
time with that Gaussian at ``REVIEWER["SMOOTHING_CHECK"]["COMPARISON_SIGMA_PX"]``
and nothing else changed: same preset, same cut, same tissue mask (it does not
depend on that Gaussian), same minimum object size, same saturation rule. An
object of the normal mask that shares no pixel with the comparison run's final
mask is *smoothing-dependent*; every other object is *robust*.

This describes how robust an object's detection is. It is not a false-positive
flag: small real deposits can depend on the smoothing as well.

Display only, and only on request: nothing here feeds a mask, a metric, a save,
an export or the training data. The open, preview and save routes never call it.
Results are kept in a small in-memory cache keyed by field (and the files' size
and modification time), detector preset, cut and comparison sigma.
"""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import numpy as np
from skimage import measure as skmeasure

from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.config import REVIEWER
from plaque_reviewer.src.core.ratio_segmentation import (
    detector_config, evidence_maps, mask_from_evidence, tissue_ratio_k,
)

SETTINGS = REVIEWER["SMOOTHING_CHECK"]


# --------------------------------------------------------------------------- #
# Classification (pure)
# --------------------------------------------------------------------------- #
def _detect(ths_img: np.ndarray, auto_img: np.ndarray, scale_um_px: float, ratio_k: float,
            cfg: Dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """``(mask, tissue)`` exactly as ``segment_by_ratio`` would return them."""
    maps = evidence_maps(ths_img, auto_img, cfg)
    if maps is None:
        return None
    mask, tissue, _diag = mask_from_evidence(maps, scale_um_px, ratio_k=ratio_k, config=cfg)
    return mask, tissue


def classify_smoothing_dependence(
    ths_img: np.ndarray,
    auto_img: np.ndarray,
    scale_um_px: float,
    ratio_k: float,
    config: Dict,
    comparison_sigma_px: float,
) -> Optional[Dict[str, Any]]:
    """Split the detector's objects into smoothing-dependent and robust ones.

    Args:
        ths_img: Raw 520 nm channel.
        auto_img: Raw 580 nm channel, same shape.
        scale_um_px: Pixel scale (sets the minimum object size, as in the detector).
        ratio_k: The ratio cut actually applied (already scaled per tissue).
        config: Detector configuration (``detector_config(preset)``). Not modified.
        comparison_sigma_px: Pre-smoothing sigma of the comparison run.

    Returns:
        ``None`` when the tissue mask is empty, else a dict with the boolean
        ``mask`` (normal detector), ``comparison_mask``, ``tissue``, ``labels``
        (objects of ``mask``, counted as ``ratio_segmentation.measure`` counts
        them), ``dependent`` (pixels of smoothing-dependent objects),
        ``dependent_ids`` and the counts.
    """
    cfg = dict(config)
    cfg_cmp = {**cfg, "SMOOTH_SIGMA_PX": float(comparison_sigma_px)}

    normal = _detect(ths_img, auto_img, scale_um_px, ratio_k, cfg)
    if normal is None:
        return None
    mask, tissue = normal
    comparison = _detect(ths_img, auto_img, scale_um_px, ratio_k, cfg_cmp)
    if comparison is None or not np.array_equal(comparison[1], tissue):
        # The tissue mask does not use SMOOTH_SIGMA_PX, so this cannot happen
        # unless the core changes; then the comparison is no longer like for like.
        raise RuntimeError("comparison run used a different tissue mask")
    comparison_mask = comparison[0]

    labels = skmeasure.label(mask)
    n_objects = int(labels.max())
    touched = np.zeros(n_objects + 1, dtype=bool)
    touched[np.unique(labels[mask & comparison_mask])] = True
    dependent_lut = ~touched
    dependent_lut[0] = False
    dependent = dependent_lut[labels]
    dependent_ids = np.flatnonzero(dependent_lut)

    return {
        "mask": mask,
        "comparison_mask": comparison_mask,
        "tissue": tissue,
        "labels": labels,
        "dependent": dependent,
        "dependent_ids": dependent_ids,
        "n_objects": n_objects,
        "n_dependent": int(dependent_ids.size),
        "n_robust": n_objects - int(dependent_ids.size),
    }


def summarise(result: Dict[str, Any]) -> Dict[str, Any]:
    """The numbers and the marks the Review page shows, JSON-ready."""
    mask, tissue, dependent = result["mask"], result["tissue"], result["dependent"]
    tissue_px = int(tissue.sum())
    mask_px = int(mask.sum())
    dependent_px = int(dependent.sum())
    wanted = set(result["dependent_ids"].tolist())
    boxes = []
    for region in skmeasure.regionprops(result["labels"]):
        if region.label in wanted:
            y0, x0, y1, x1 = region.bbox
            boxes.append([int(y0), int(x0), int(y1), int(x1)])
    return {
        "n_objects": result["n_objects"],
        "n_robust": result["n_robust"],
        "n_dependent": result["n_dependent"],
        "dependent_area_pct": (dependent_px / mask_px * 100.0) if mask_px else 0.0,
        "burden_pct": (mask_px / tissue_px * 100.0) if tissue_px else 0.0,
        "comparison_burden_pct": (int(result["comparison_mask"].sum()) / tissue_px * 100.0) if tissue_px else 0.0,
        "comparison_count": int(skmeasure.label(result["comparison_mask"]).max()),
        "dependent_packed_b64": ims.mask_to_packed_bytes(dependent),
        # [row0, col0, row1, col1) of each smoothing-dependent object.
        "dependent_boxes": boxes,
        "width": int(mask.shape[1]),
        "height": int(mask.shape[0]),
    }


# --------------------------------------------------------------------------- #
# The open field, cached
# --------------------------------------------------------------------------- #
_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
_cache_lock = threading.Lock()
_stats = {"hits": 0, "misses": 0}


def cache_info() -> Dict[str, int]:
    """Hits, misses and entries held (for tests and the log)."""
    with _cache_lock:
        return {**_stats, "entries": len(_cache)}


def cache_clear() -> None:
    with _cache_lock:
        _cache.clear()
        _stats.update(hits=0, misses=0)


def _file_signature(path: Optional[str]) -> Optional[Tuple[int, int]]:
    if not path or not os.path.exists(path):
        return None
    st = os.stat(path)
    return (int(st.st_mtime_ns), int(st.st_size))


def saved_k(meta: Dict[str, Any]) -> Optional[float]:
    """The cut the field's active saved version re-detects at, if it set one.

    Replay rebases the mask on the LAST ``threshold_adjust`` of the active
    version's lineage, so that is the detector mask under the saved edits.
    """
    record = cs.load_record(meta)
    if not record:
        return None
    active = cs.current_version(record)
    if active is None:
        return None
    ks = [float(op["new_k"]) for op in cs.ops_through_version(record, active)
          if op.get("type") == "threshold_adjust" and op.get("new_k") is not None]
    return ks[-1] if ks else None


def smoothing_check(meta: Dict[str, Any], k: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """The smoothing check for a field at sensitivity ``k``.

    ``k`` is the slider value; ``None`` means the cut the mask on screen was
    detected at: the field's saved one if its corrections set one, else the
    detector's default. The detector is the one the field is shown on
    (``correction_service.detector_for``). Returns ``None`` if the field
    cannot be analysed.

    Raises:
        ValueError: ``k`` outside the supported range.
    """
    preset = cs.detector_for(meta)
    cfg = detector_config(preset)
    if k is not None:
        base_k, source = ps.validate_k(float(k)), "request"
    else:
        stored = saved_k(meta)
        base_k, source = ((stored, "saved_corrections") if stored is not None
                          else (float(cfg["RATIO_K"]), "detector_default"))
    tissue = meta.get("Tissue", "Unknown")
    cut = tissue_ratio_k(tissue, base_k, cfg)
    sigma_cmp = float(SETTINGS["COMPARISON_SIGMA_PX"])
    ths_path = meta["Paths"]["ThS"]
    auto_path = meta["Paths"].get("Auto")
    key = (os.path.abspath(ths_path), _file_signature(ths_path), _file_signature(auto_path),
           preset, float(base_k), float(cut), sigma_cmp)

    with _cache_lock:
        hit = _cache.get(key)
        if hit is not None:
            _cache.move_to_end(key)
            _stats["hits"] += 1
    if hit is None:
        ctx = ps.build_fov_context(meta)
        if ctx is None:
            return None
        result = classify_smoothing_dependence(ctx.ths_img, ctx.auto_img, ctx.scale, cut, cfg, sigma_cmp)
        if result is None:
            return None
        hit = summarise(result)
        with _cache_lock:
            _stats["misses"] += 1
            _cache[key] = hit
            _cache.move_to_end(key)
            while len(_cache) > int(SETTINGS["CACHE_ENTRIES"]):
                _cache.popitem(last=False)

    return {
        **hit,
        "detector": preset,
        "k": float(base_k),
        "k_source": source,
        "cut": float(cut),
        "smooth_sigma_px": float(cfg["SMOOTH_SIGMA_PX"]),
        "comparison_sigma_px": sigma_cmp,
        "display": {
            "colour": SETTINGS["COLOUR"],
            "ring_dash_px": list(SETTINGS["RING_DASH_PX"]),
            "ring_pad_px": SETTINGS["RING_PAD_PX"],
            "label_dependent": SETTINGS["LABEL_DEPENDENT"],
            "label_robust": SETTINGS["LABEL_ROBUST"],
            "help": SETTINGS["HELP"],
        },
    }
