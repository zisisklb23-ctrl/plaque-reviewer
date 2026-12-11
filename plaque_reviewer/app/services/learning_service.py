"""Adaptive learning: region features, labelling, training, and post-filtering.

This module departs from the obvious design in two deliberate ways, both
documented here because they change what the numbers mean.

DEVIATION 1 — labelling.
    The obvious scheme labels every region "present in pipeline output AND not erased" as
    a positive. That treats *not yet looked at* as *confirmed correct*: a FOV
    the operator opened, fixed one plaque in, and saved would silently donate
    every other region as a verified positive. The classifier would then be
    trained largely on the pipeline's own unreviewed output and mostly learn to
    agree with it.

    Here, a kept region is a positive ONLY when the operator explicitly attests
    the FOV (``attested=True`` on the version). Un-attested kept regions are
    returned as ``label=None`` and excluded from training. Erased regions are
    always negatives and added regions always positives, since both are
    unambiguous acts of judgement.

DEVIATION 2 — cross-validation.
    Plain 5-fold K-fold assumes independent samples. Regions are nested within
    FOV within mouse, so ungrouped folds put regions from the same mouse in both
    train and test, leaking mouse identity and inflating accuracy — the same
    pseudo-replication the mixed-effects models avoid. ``GroupKFold`` on MouseID is
    used instead, and the reported accuracy is therefore a between-mouse
    generalisation estimate.

SCOPE WARNING.
    ``apply_postfilter`` mutates the mask, which propagates to
    ``Plaque_Burden_Pct`` and thus to the LME endpoint. A classifier trained on
    one operator's corrections is an operator-dependent instrument. Any burden
    produced with the post-filter enabled is tagged
    ``Metric_Provenance="model_filtered"`` in exports and must be declared as
    such in the methods; it is not interchangeable with physics-only output.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import scipy.ndimage as ndimage
from skimage import measure, morphology
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, cross_val_score

from plaque_reviewer.config import IMAGING, LEGACY_20X, REVIEWER
from plaque_reviewer.app import settings
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.app.services import storage
from plaque_reviewer.app.services.pipeline_service import FovContext
from plaque_reviewer.src.core.morphology import calculate_circularity

logger = logging.getLogger("PlaqueReviewer")

# Between-mouse accuracy below which the post-filter is not offered. The task
# is balanced (class_weight), so 0.5 is a coin toss; the brain model reaches
# about 0.70 and the eye models about 0.49.
RELIABLE_ACCURACY = 0.60

FEATURE_NAMES: List[str] = [
    "mean_intensity",
    "max_intensity",
    "local_mean_m",
    "local_std_s",
    "area_um2",
    "solidity",
    "eccentricity",
    "circularity",
    "af_mean_intensity",
    "ths_af_ratio",
]

# Overlap fraction above which a pipeline region is considered "kept" rather
# than "erased". A region the operator half-erased is ambiguous evidence, so the
# midpoint is used as the decision boundary.
_KEEP_OVERLAP = 0.5


@dataclass
class RegionSample:
    """One connected component with its features and adjudicated label."""

    features: np.ndarray
    label: Optional[int]  # 1 plaque, 0 not plaque, None = not adjudicated
    user_added: bool
    mouse_id: str
    fov_key: str


# --------------------------------------------------------------------------- #
# Feature extraction
# --------------------------------------------------------------------------- #
def _phansalkar_stats(image: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Local mean ``m`` and std ``s`` exactly as ``threshold_phansalkar`` computes them.

    Recomputed with the configured window rather than a hardcoded 64, which
    belonged to the legacy config.
    """
    window = IMAGING["PHANSALKAR"]["WINDOW_SIZE"]
    m = ndimage.uniform_filter(image.astype(float), window)
    m2 = ndimage.uniform_filter(image.astype(float) ** 2, window)
    s = np.sqrt(np.clip(m2 - m ** 2, 0.0, None))
    return m, s


def extract_region_features(mask: np.ndarray, ctx: FovContext) -> Tuple[np.ndarray, List[Any]]:
    """Feature matrix for every connected component in ``mask``.

    Returns:
        (X, regions) where ``X`` has shape (n_regions, len(FEATURE_NAMES)) and
        ``regions`` are the corresponding skimage regionprops, in label order.
    """
    labeled = morphology.label(mask)
    regions = measure.regionprops(labeled, intensity_image=ctx.corrected_clean)
    if not regions:
        return np.empty((0, len(FEATURE_NAMES))), []

    m_map, s_map = _phansalkar_stats(ctx.corrected_clean)
    af = ctx.auto_img.astype(float) if ctx.auto_img is not None else None

    rows: List[List[float]] = []
    for r in regions:
        coords = r.coords
        rr, cc = coords[:, 0], coords[:, 1]

        area_um2 = r.area * (ctx.scale ** 2)
        circ = calculate_circularity(r.area, r.perimeter)
        ths_mean = float(r.intensity_mean)

        if af is not None:
            af_mean = float(af[rr, cc].mean())
        else:
            af_mean = 0.0
        # Guard the ratio: an AF-dark region is the informative case (strong ThS
        # over no autofluorescence), so fall back to the ThS mean rather than
        # emitting inf/NaN, which RandomForest cannot split on.
        ratio = (ths_mean / af_mean) if af_mean > 1e-9 else ths_mean

        rows.append([
            ths_mean,
            float(r.intensity_max),
            float(m_map[rr, cc].mean()),
            float(s_map[rr, cc].mean()),
            float(area_um2),
            float(r.solidity),
            float(r.eccentricity),
            float(circ),
            af_mean,
            float(ratio),
        ])

    return np.asarray(rows, dtype=float), regions


# --------------------------------------------------------------------------- #
# Labelling
# --------------------------------------------------------------------------- #
def adjudicate_fov(ctx: FovContext, meta: Dict[str, Any]) -> List[RegionSample]:
    """Derive labelled region samples for one reviewed FOV.

    Compares the pipeline's own mask against the operator's final mask:

    * pipeline region mostly gone  -> label 0 (false positive)
    * region only in final mask    -> label 1, ``user_added=True``
    * pipeline region kept         -> label 1 iff the FOV was attested, else None
    """
    record = cs.load_record(meta)
    if record is None or not record.get("versions"):
        return []

    active = cs.current_version(record)
    if active is None:
        return []

    attested = any(
        v.get("attested") for v in record["versions"] if v["version"] == active
    )

    base_mask = ps.segment_context(ctx, k=None, preset=cs.record_detector(record))
    final_mask = cs.mask_at_version(ctx, record, active)

    mouse_id = meta.get("MouseID", "Unknown")
    key = cs.fov_key(meta)
    samples: List[RegionSample] = []

    # --- pipeline regions: kept or erased --------------------------------- #
    base_X, base_regions = extract_region_features(base_mask, ctx)
    for i, r in enumerate(base_regions):
        rr, cc = r.coords[:, 0], r.coords[:, 1]
        overlap = float(final_mask[rr, cc].sum()) / float(r.area)
        if overlap < _KEEP_OVERLAP:
            label: Optional[int] = 0
        else:
            label = 1 if attested else None
        samples.append(
            RegionSample(base_X[i], label, user_added=False, mouse_id=mouse_id, fov_key=key)
        )

    # --- regions the operator painted in ---------------------------------- #
    added_only = final_mask & ~morphology.binary_dilation(base_mask)
    if added_only.any():
        add_X, add_regions = extract_region_features(added_only, ctx)
        for i, r in enumerate(add_regions):
            if r.area * (ctx.scale ** 2) < LEGACY_20X["MIN_SIZE_UM2"]:
                continue  # brush slivers are not plaques
            samples.append(
                RegionSample(add_X[i], 1, user_added=True, mouse_id=mouse_id, fov_key=key)
            )

    return samples


def collect_training_set(tissue: str) -> List[RegionSample]:
    """Gather adjudicated regions across every reviewed FOV of a tissue."""
    samples: List[RegionSample] = []
    for meta in ps.scan_all():
        if meta.get("Tissue") != tissue:
            continue
        if cs.load_record(meta) is None:
            continue
        ctx = ps.build_fov_context(meta)
        if ctx is None:
            continue
        samples.extend(adjudicate_fov(ctx, meta))
    return samples


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def model_path(tissue: str, version: int) -> str:
    safe = tissue.replace(os.sep, "_")
    return os.path.join(settings.MODELS_DIR, f"{safe}_plaque_classifier_v{version}.joblib")


def _next_model_version(tissue: str) -> int:
    settings.ensure_output_dirs()
    safe = tissue.replace(os.sep, "_")
    existing = [
        f for f in os.listdir(settings.MODELS_DIR)
        if f.startswith(f"{safe}_plaque_classifier_v") and f.endswith(".joblib")
    ]
    versions = []
    for f in existing:
        try:
            versions.append(int(f.rsplit("_v", 1)[1].split(".joblib")[0]))
        except (IndexError, ValueError):
            continue
    return max(versions, default=0) + 1


def train_tissue(tissue: str) -> Dict[str, Any]:
    """Train and persist a RandomForest post-filter for one tissue.

    Raises:
        ValueError: when the adjudicated set is too small, single-class, or
            spans too few mice to validate between-mouse generalisation.
    """
    samples = collect_training_set(tissue)
    labelled = [s for s in samples if s.label is not None]

    n_unlabelled = len(samples) - len(labelled)
    min_regions = REVIEWER["LEARNING_MIN_REGIONS"]

    if len(labelled) < min_regions:
        raise ValueError(
            f"only {len(labelled)} adjudicated regions for {tissue}; need {min_regions}. "
            f"({n_unlabelled} kept regions are excluded because their FOV was not "
            f"attested — open them and confirm to include them.)"
        )

    X = np.vstack([s.features for s in labelled])
    y = np.array([s.label for s in labelled], dtype=int)
    groups = np.array([s.mouse_id for s in labelled])

    if len(np.unique(y)) < 2:
        raise ValueError(
            f"training set for {tissue} contains only class {int(y[0])}; "
            "a classifier needs both plaques and rejected regions."
        )

    n_mice = len(np.unique(groups))
    if n_mice < 2:
        raise ValueError(
            f"all {tissue} corrections come from a single mouse ({groups[0]}). "
            "Between-mouse accuracy cannot be estimated; review a second mouse first."
        )

    clf = RandomForestClassifier(
        n_estimators=REVIEWER["LEARNING_N_ESTIMATORS"],
        class_weight="balanced",
        random_state=0,
    )

    n_splits = min(REVIEWER["LEARNING_CV_FOLDS"], n_mice)
    scores = cross_val_score(clf, X, y, groups=groups, cv=GroupKFold(n_splits=n_splits))
    clf.fit(X, y)

    version = _next_model_version(tissue)
    path = settings.assert_write_allowed(model_path(tissue, version))
    storage.atomic_write(path, lambda tmp: joblib.dump({"model": clf, "features": FEATURE_NAMES}, tmp))
    accuracy = float(np.mean(scores))

    report = {
        "tissue": tissue,
        "version": version,
        "n_samples": int(len(y)),
        "n_positive": int((y == 1).sum()),
        "n_negative": int((y == 0).sum()),
        "n_user_added": int(sum(1 for s in labelled if s.user_added)),
        "n_excluded_unattested": int(n_unlabelled),
        "n_mice": int(n_mice),
        "cv_scheme": f"GroupKFold(n_splits={n_splits}, groups=MouseID)",
        "accuracy": accuracy,
        # Spread across folds (sample SD; a single fold has none).
        "accuracy_std": float(np.std(scores, ddof=1)) if len(scores) > 1 else 0.0,
        # Below this the model is little better than guessing and is not
        # offered as a post-filter.
        "reliable": accuracy >= RELIABLE_ACCURACY,
        # A model file is pickled code; it is only loaded if it still matches
        # the checksum recorded here when it was trained.
        "sha256": _sha256(path),
        "feature_importances": {
            name: float(imp) for name, imp in zip(FEATURE_NAMES, clf.feature_importances_)
        },
        "trained_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "model_path": path,
    }

    meta_path = settings.assert_write_allowed(path.replace(".joblib", "_report.json"))
    storage.atomic_write_json(meta_path, report)
    return report


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _report(tissue: str, version: int) -> Optional[Dict[str, Any]]:
    path = model_path(tissue, version).replace(".joblib", "_report.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            return json.load(fp)
    except (OSError, ValueError):
        return None


def _is_reliable(report: Optional[Dict[str, Any]]) -> bool:
    if not report or report.get("accuracy") is None:
        return False
    return bool(report.get("reliable", report["accuracy"] >= RELIABLE_ACCURACY))


def latest_model(tissue: str) -> Optional[Tuple[Any, int]]:
    """Load the newest classifier for a tissue, or None.

    A joblib file is a pickle, i.e. code. It is loaded only if its training
    report records a SHA-256 and the file still matches it; a model without a
    recorded checksum is refused (retrain it). The checksum catches a damaged or
    swapped model file. It is NOT a defence against someone who can write to the
    models folder, since the report sits beside the model: that folder must be
    trusted like the code itself.
    """
    version = _next_model_version(tissue) - 1
    if version < 1:
        return None
    path = model_path(tissue, version)
    if not os.path.exists(path):
        return None
    report = _report(tissue, version) or {}
    expected = report.get("sha256")
    if not expected:
        logger.error("model %s has no recorded checksum; not loaded (retrain it)", path)
        return None
    if _sha256(path) != expected:
        logger.error("model %s does not match its recorded checksum; not loaded", path)
        return None
    return joblib.load(path)["model"], version


def status() -> Dict[str, Optional[Dict[str, Any]]]:
    """Per-tissue model status for ``GET /api/learning/status``."""
    settings.ensure_output_dirs()
    tissues = sorted({m.get("Tissue", "Unknown") for m in ps.scan_all()})
    out: Dict[str, Optional[Dict[str, Any]]] = {}
    for tissue in tissues:
        version = _next_model_version(tissue) - 1
        if version < 1:
            out[tissue] = None
            continue
        report = _report(tissue, version)
        if report is not None:
            out[tissue] = {
                "version": version,
                "n_samples": report.get("n_samples"),
                "accuracy": report.get("accuracy"),
                "accuracy_std": report.get("accuracy_std"),
                "n_mice": report.get("n_mice"),
                "cv_scheme": report.get("cv_scheme"),
                "reliable": _is_reliable(report),
            }
        else:
            out[tissue] = {"version": version}
    return out


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def apply_postfilter(mask: np.ndarray, ctx: FovContext) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Drop regions the tissue's classifier rejects.

    Refinement only: the physics pipeline remains the sole detector, and this
    can only remove regions it proposed, never add new ones.

    Returns:
        (refined_mask, info). When no model exists the mask is returned
        untouched with ``info["applied"] = False``.
    """
    version = _next_model_version(ctx.tissue) - 1
    if version >= 1 and not _is_reliable(_report(ctx.tissue, version)):
        return mask, {"applied": False, "unreliable": True,
                      "reason": f"the {ctx.tissue} model is at chance accuracy on unseen mice, "
                                "so it is not applied"}
    loaded = latest_model(ctx.tissue)
    if loaded is None:
        return mask, {"applied": False, "reason": f"no usable model for {ctx.tissue}"}

    clf, version = loaded
    X, regions = extract_region_features(mask, ctx)
    if len(regions) == 0:
        return mask, {"applied": True, "model_version": version, "removed": 0, "kept": 0}

    preds = clf.predict(X)
    refined = mask.copy()
    removed = 0
    for r, pred in zip(regions, preds):
        if int(pred) == 0:
            refined[r.coords[:, 0], r.coords[:, 1]] = False
            removed += 1

    return refined, {
        "applied": True,
        "model_version": version,
        "removed": int(removed),
        "kept": int(len(regions) - removed),
    }
