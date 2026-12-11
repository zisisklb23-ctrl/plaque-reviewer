"""Versioned correction storage and mask reconstruction.

Design note — corrections are stored as an *operation log*, not as mask images.
A version records the edits that produced it; the mask is rebuilt by replaying
those edits from the pipeline's own output. This keeps provenance auditable
(every reviewed number traces back to pipeline output plus an explicit,
inspectable list of human edits) and keeps the files small.

Replay determinism: ``skimage.morphology.label`` labels components in a fixed
raster order, so ``select_remove`` region ids resolve identically on every
replay from the same base mask.

Layout: one file per field holding a ``versions`` array with ``parent_version``
links, rather than one file per version (``{fov}_v{N}.json``). Branching history
needs the whole tree to be addressable at once.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from skimage import draw, measure, morphology

from plaque_reviewer.app import settings
from plaque_reviewer.app.services import storage
from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.app.services.pipeline_service import FovContext
from plaque_reviewer.config import DEFAULT_DETECTOR_PRESET, PRE_FREEZE_DETECTOR_PRESET, REVIEWER

# Status values surfaced to the sidebar.
STATUS_UNPROCESSED = "unprocessed"
STATUS_SEGMENTED = "segmented"
STATUS_REVIEWED = "reviewed"
STATUS_FLAGGED = "flagged"
# The record exists but cannot be read (truncated or hand-edited JSON). Shown in
# the tree so the operator can find it; never overwritten automatically.
STATUS_CORRUPT = "corrupt"

VALID_OPS = {
    "erase",
    "add",
    "select_remove",
    "lasso_add",
    "lasso_remove",
    "threshold_adjust",
}

# Size limits for one save. Generous for real review (a long session is a few
# hundred operations and tens of thousands of stamps), but they stop a malformed
# or hostile request from creating a record that takes minutes to replay.
MAX_OPS_PER_SAVE = 5_000
MAX_POINTS_PER_OP = 50_000
MAX_POINTS_PER_SAVE = 500_000
MAX_MESSAGE_CHARS = 500
# Coordinates further than this outside the frame are rejected as nonsense.
_COORD_LIMIT = 100_000
# Replay-cost limits (config.REVIEWER). Checked when a version is SAVED, never on
# replay, so a record already on disk always reopens exactly as it was saved.
MAX_THRESHOLD_OPS_PER_SAVE = REVIEWER["MAX_THRESHOLD_OPS_PER_SAVE"]
MAX_POLYGON_VERTICES_PER_OP = REVIEWER["MAX_POLYGON_VERTICES_PER_OP"]
MAX_POLYGON_VERTICES_PER_SAVE = REVIEWER["MAX_POLYGON_VERTICES_PER_SAVE"]
# Brush radius (px) assumed when replaying a brush op saved without
# ``brush_size``. Saved corrections replay through this value, so it must NEVER
# change; it is deliberately not tied to the UI default (BRUSH_DEFAULT_PX).
LEGACY_REPLAY_BRUSH_PX = 8


class CorruptRecordError(RuntimeError):
    """A correction record exists but is not valid JSON or not a valid record."""

    def __init__(self, path: str, reason: str):
        self.path = path
        super().__init__(
            f"The saved corrections for this field cannot be read ({reason}). "
            f"The file was left untouched: {path}")


class VersionConflict(RuntimeError):
    """The save was made on a version that is no longer the active one."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _structure_problem(record: Any) -> Optional[str]:
    """What is wrong with a parsed record's structure, or None if it is usable.

    Checks every field the replay indexes into, so a hand-edited record that is
    valid JSON but the wrong shape is reported as damaged instead of crashing.
    """
    if not isinstance(record, dict):
        return "the file does not hold a record"
    versions = record.get("versions", [])
    if not isinstance(versions, list):
        return "'versions' is not a list"
    known = set()
    for i, node in enumerate(versions, 1):
        if not isinstance(node, dict) or not _is_int(node.get("version")):
            return f"version entry {i} has no version number"
        known.add(node["version"])
        if node.get("parent_version") is not None and not _is_int(node["parent_version"]):
            return f"version {node['version']} has an invalid parent_version"
        ops = node.get("corrections", [])
        if not isinstance(ops, list) or not all(isinstance(op, dict) and isinstance(op.get("type"), str)
                                                for op in ops):
            return f"version {node['version']} has malformed operations"
    active = record.get("active_version")
    if active is not None and (not _is_int(active) or active not in known):
        return f"active_version {active!r} is not one of the saved versions"
    return None


# --------------------------------------------------------------------------- #
# Storage layout
# --------------------------------------------------------------------------- #
def fov_key(meta: Dict[str, Any]) -> str:
    """Stable identifier for a FOV, independent of absolute path."""
    return os.path.splitext(os.path.basename(meta["Paths"]["ThS"]))[0]


def staging_id(ths_path: str) -> str:
    """Folder-name-safe id of the staging folder holding ``ths_path``.

    The folder's own name plus a short hash of its full path, so two staging
    folders with the same name (two ``WT/`` deliveries) never share records.
    """
    root = settings.staging_root(ths_path) or ""
    real = os.path.realpath(root)
    digest = hashlib.sha1(real.encode("utf-8")).hexdigest()[:8]
    return f"{os.path.basename(os.path.normpath(real)) or 'staging'}_{digest}"


def corrections_path(meta: Dict[str, Any]) -> str:
    """Where a FOV's correction record lives.

    Cohort fields: ``output/corrections/{MouseID}/{Tissue}/{fov}_corrections.json``.
    Uploads: ``output/corrections/_uploads/{upload folder}/{fov}_corrections.json``,
    so an upload can never read or overwrite a cohort field's record, however
    it is named.
    Staging folders: ``output/corrections/_staging/{folder id}/{MouseID}/{Tissue}/``,
    for the same reason (:func:`staging_id`).
    """
    ths = meta["Paths"]["ThS"]
    if settings.is_upload(ths):
        upload_id = os.path.basename(os.path.dirname(os.path.abspath(ths)))
        directory = os.path.join(settings.UPLOAD_CORRECTIONS_DIR, upload_id)
    elif settings.is_staging(ths):
        directory = os.path.join(settings.CORRECTIONS_DIR, "_staging", staging_id(ths),
                                 meta.get("MouseID", "Unknown"), meta.get("Tissue", "Unknown"))
    else:
        mouse = meta.get("MouseID", "Unknown")
        tissue = meta.get("Tissue", "Unknown")
        directory = os.path.join(settings.CORRECTIONS_DIR, mouse, tissue)
    return os.path.join(directory, f"{fov_key(meta)}_corrections.json")


def load_record(meta: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Load the correction record for a FOV, or None if never corrected.

    Raises:
        CorruptRecordError: the file exists but is not a valid record. It is
            never silently treated as "no corrections", because the next save
            would then overwrite the operator's history with a fresh record.
    """
    path = corrections_path(meta)
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as fp:
            record = json.load(fp)
    except (ValueError, UnicodeDecodeError) as exc:
        raise CorruptRecordError(path, f"{type(exc).__name__}: {exc}") from exc
    problem = _structure_problem(record)
    if problem is not None:
        raise CorruptRecordError(path, f"unexpected structure: {problem}")
    record.setdefault("versions", [])
    return record


def _write_record(meta: Dict[str, Any], record: Dict[str, Any]) -> None:
    """Persist a record atomically, enforcing the Zero-Data-Loss write guard.

    Callers hold :func:`storage.locked` on the record for the whole
    read-modify-write, so concurrent saves cannot interleave.
    """
    path = settings.assert_write_allowed(corrections_path(meta))
    storage.atomic_write_json(path, record)


def _record_lock(meta: Dict[str, Any]):
    return storage.locked(settings.assert_write_allowed(corrections_path(meta)))


def status_for(meta: Dict[str, Any]) -> str:
    """Review status for the sidebar icons."""
    try:
        record = load_record(meta)
    except CorruptRecordError:
        return STATUS_CORRUPT
    if record is None:
        return STATUS_SEGMENTED if _has_batch_mask(meta) else STATUS_UNPROCESSED
    if record.get("flagged"):
        return STATUS_FLAGGED
    if record.get("versions"):
        return STATUS_REVIEWED
    return STATUS_SEGMENTED


def has_corrections(meta: Dict[str, Any]) -> bool:
    """True if at least one correction version is saved (False if unreadable)."""
    try:
        record = load_record(meta)
    except CorruptRecordError:
        return False
    return bool(record and record.get("versions"))


def _has_batch_mask(meta: Dict[str, Any]) -> bool:
    """True when the batch pipeline already emitted a mask for this FOV."""
    mouse = meta.get("MouseID", "Unknown")
    fname = os.path.basename(meta["Paths"]["ThS"])
    return os.path.exists(os.path.join(settings.OUTPUT_DIR, mouse, "masks", f"mask_{fname}"))


def set_flag(meta: Dict[str, Any], flagged: bool) -> str:
    """Flag / unflag a FOV for re-review."""
    with _record_lock(meta):
        record = load_record(meta) or _new_record(meta)
        record["flagged"] = bool(flagged)
        _write_record(meta, record)
    return status_for(meta)


def _new_record(meta: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "ths_path": meta["Paths"]["ThS"],
        "metadata": {k: v for k, v in meta.items() if k != "Paths"},
        "flagged": False,
        # The detector every version of this record is replayed on. Edits are
        # brush strokes on top of a detector mask; replaying them onto another
        # detector's mask would silently produce a different measurement.
        "detector": DEFAULT_DETECTOR_PRESET,
        "versions": [],
    }


def record_detector(record: Optional[Dict[str, Any]]) -> str:
    """The detector preset a record's edits were made on.

    Records saved before the detector was frozen carry no "detector" field; every
    one of them was made on the earlier detector (config.PRE_FREEZE_DETECTOR_PRESET).
    """
    if record is None:
        return DEFAULT_DETECTOR_PRESET
    return record.get("detector", PRE_FREEZE_DETECTOR_PRESET)


def detector_for(meta: Dict[str, Any]) -> str:
    """The detector the reviewer must show for a field: its saved corrections'
    detector when it has any, otherwise the chosen default (config.DEFAULT_DETECTOR_PRESET)."""
    try:
        record = load_record(meta)
    except CorruptRecordError:
        return DEFAULT_DETECTOR_PRESET
    if record is None or not record.get("versions"):
        return DEFAULT_DETECTOR_PRESET
    return record_detector(record)


# --------------------------------------------------------------------------- #
# Edit application
# --------------------------------------------------------------------------- #
def _paint(mask: np.ndarray, pixels: List[List[int]], radius: int, value: bool) -> None:
    """Stamp a disk of ``radius`` at each (x, y) centre, in place.

    ``brush_size`` is interpreted as a radius in image pixels, matching the
    circular brush cursor the UI draws.
    """
    h, w = mask.shape
    r = max(1, int(radius))
    for point in pixels:
        x, y = int(point[0]), int(point[1])
        if not (0 <= x < w and 0 <= y < h):
            continue
        rr, cc = draw.disk((y, x), r, shape=mask.shape)
        mask[rr, cc] = value


def _polygon_fill(mask: np.ndarray, polygon: List[List[int]], value: bool) -> None:
    """Set every pixel whose CENTRE falls inside a closed polygon, in place.

    Uses centre sampling rather than ``skimage.draw.polygon``. The two differ:
    ``draw.polygon`` includes the boundary row and column, so an 80x80 lasso
    rasterises to 81x81 = 6561 px, while the browser's even-odd centre test
    yields 6400. That 161 px gap means the operator would not save the mask they
    drew. Centre sampling here matches ``pointInPolygon`` in static/tools.js
    exactly, keeping the client preview and the stored mask identical.
    """
    if len(polygon) < 3:
        return

    h, w = mask.shape
    xs = [float(p[0]) for p in polygon]
    ys = [float(p[1]) for p in polygon]

    x0 = max(0, int(np.floor(min(xs))))
    x1 = min(w - 1, int(np.ceil(max(xs))))
    y0 = max(0, int(np.floor(min(ys))))
    y1 = min(h - 1, int(np.ceil(max(ys))))
    if x1 < x0 or y1 < y0:
        return

    grid_y, grid_x = np.mgrid[y0:y1 + 1, x0:x1 + 1]
    centres = np.column_stack([grid_x.ravel() + 0.5, grid_y.ravel() + 0.5])
    verts = np.column_stack([xs, ys])

    inside = measure.points_in_poly(centres, verts).reshape(grid_y.shape)
    mask[y0:y1 + 1, x0:x1 + 1][inside] = value


def _remove_region_at(mask: np.ndarray, seed: Sequence[int]) -> None:
    """Delete the connected component containing pixel ``seed`` = (x, y).

    Identifying the region by a pixel inside it, rather than by a label index,
    is what makes a multi-region delete replay correctly. Labels are recomputed
    from scratch on every removal, so they SHIFT: deleting recorded ids 2 and 4
    removed region 2, then whatever had become 4 after relabelling — a different
    plaque than the operator selected. A seed cannot shift.
    """
    h, w = mask.shape
    x, y = int(seed[0]), int(seed[1])
    if not (0 <= x < w and 0 <= y < h) or not mask[y, x]:
        return
    labeled = morphology.label(mask)
    mask[labeled == labeled[y, x]] = False


def _remove_region(mask: np.ndarray, region_id: int) -> None:
    """Delete one connected component by its label id, in place.

    LEGACY. Retained only to replay correction records written before ops
    carried a seed; see :func:`_remove_region_at` for why ids are unsafe.
    """
    labeled = morphology.label(mask)
    if 1 <= int(region_id) <= int(labeled.max()):
        mask[labeled == int(region_id)] = False


def _point(value: Any, what: str) -> None:
    if (not isinstance(value, (list, tuple)) or len(value) != 2
            or not all(isinstance(c, (int, float)) and not isinstance(c, bool)
                       and math.isfinite(c) and abs(c) <= _COORD_LIMIT for c in value)):
        raise ValueError(f"{what} must be an [x, y] pair of numbers")


def validate_ops(ops: List[Dict[str, Any]], message: str = "") -> None:
    """Reject unknown, malformed or oversized operations before they enter the log.

    Every shape the replay code indexes into is checked here, so a malformed
    request is refused with a clear message instead of crashing the replay.
    """
    if len(ops) > MAX_OPS_PER_SAVE:
        raise ValueError(f"too many operations in one save ({len(ops)} > {MAX_OPS_PER_SAVE})")
    if len(message or "") > MAX_MESSAGE_CHARS:
        raise ValueError(f"description is too long ({len(message)} > {MAX_MESSAGE_CHARS} characters)")
    total = 0
    n_threshold = 0
    n_vertices = 0
    for i, op in enumerate(ops, 1):
        kind = op.get("type")
        where = f"operation {i} ({kind})"
        if kind not in VALID_OPS:
            raise ValueError(f"unknown correction type: {kind!r}")
        if kind == "threshold_adjust":
            if op.get("new_k") is None:
                raise ValueError(f"{where} needs new_k")
            ps.validate_k(float(op["new_k"]))
            n_threshold += 1
            if n_threshold > MAX_THRESHOLD_OPS_PER_SAVE:
                raise ValueError(f"too many sensitivity changes in one save "
                                 f"(more than {MAX_THRESHOLD_OPS_PER_SAVE}); save in smaller steps")
        elif kind in ("erase", "add"):
            pixels = op.get("pixels")
            if not isinstance(pixels, list) or not pixels:
                raise ValueError(f"{where} needs at least one pixel")
            if len(pixels) > MAX_POINTS_PER_OP:
                raise ValueError(f"{where} has too many points ({len(pixels)})")
            for p in pixels:
                _point(p, f"{where}: each pixel")
            total += len(pixels)
        elif kind == "select_remove":
            if op.get("seed") is not None:
                _point(op["seed"], f"{where}: seed")
            elif op.get("region_id") is None:
                raise ValueError("select_remove needs a seed (or a legacy region_id)")
            elif int(op["region_id"]) < 1:
                raise ValueError(f"{where}: region_id must be 1 or more")
        elif kind in ("lasso_add", "lasso_remove"):
            poly = op.get("polygon")
            if not isinstance(poly, list) or len(poly) < 3:
                raise ValueError(f"{where} needs a polygon of at least 3 points")
            if len(poly) > min(MAX_POINTS_PER_OP, MAX_POLYGON_VERTICES_PER_OP):
                raise ValueError(f"{where} has too many points ({len(poly)} > "
                                 f"{min(MAX_POINTS_PER_OP, MAX_POLYGON_VERTICES_PER_OP)})")
            for p in poly:
                _point(p, f"{where}: each polygon vertex")
            total += len(poly)
            n_vertices += len(poly)
            if n_vertices > MAX_POLYGON_VERTICES_PER_SAVE:
                raise ValueError(f"this save has too many lasso points "
                                 f"({n_vertices} > {MAX_POLYGON_VERTICES_PER_SAVE}); save in smaller steps")
        if total > MAX_POINTS_PER_SAVE:
            raise ValueError(f"this save has too many points ({total} > {MAX_POINTS_PER_SAVE})")


def replay(ctx: FovContext, ops: List[Dict[str, Any]],
           detector: Optional[str] = None) -> np.ndarray:
    """Rebuild a mask by replaying an operation log over the pipeline output.

    Args:
        ctx: FOV context.
        ops: Ordered operations, flattened across every version being replayed.
        detector: Preset the edits were made on (:func:`record_detector`).
            ``None`` is the frozen default.

    Returns:
        The reconstructed boolean mask.
    """
    mask = ps.segment_context(ctx, k=None, preset=detector).copy()

    for op in ops:
        kind = op["type"]
        if kind == "threshold_adjust":
            # Re-thresholding rebases the mask; later edits stack on the new base.
            mask = ps.segment_context(ctx, k=ps.validate_k(float(op["new_k"])), preset=detector).copy()
        elif kind == "erase":
            _paint(mask, op.get("pixels", []), op.get("brush_size", LEGACY_REPLAY_BRUSH_PX), False)
        elif kind == "add":
            _paint(mask, op.get("pixels", []), op.get("brush_size", LEGACY_REPLAY_BRUSH_PX), True)
        elif kind == "select_remove":
            if op.get("seed") is not None:
                _remove_region_at(mask, op["seed"])
            else:
                _remove_region(mask, op["region_id"])   # pre-seed record
        elif kind == "lasso_add":
            _polygon_fill(mask, op.get("polygon", []), True)
        elif kind == "lasso_remove":
            _polygon_fill(mask, op.get("polygon", []), False)
    # Plaque exists only inside tissue. Painting over background used to count,
    # which could push burden past 100% (a whole-frame lasso gave 157.6% on a
    # phantom). The client clips to the same tissue mask, so the screen and the
    # saved mask still agree. In the cohort, tissue is the whole frame, so no
    # saved cohort correction changes.
    mask &= ctx.structure_mask.astype(bool)
    return mask


def ops_through_version(record: Dict[str, Any], version: int) -> List[Dict[str, Any]]:
    """Flatten the operation log along the branch ending at ``version``.

    Walks ``parent_version`` links back to the root so that a branched history
    replays only its own lineage, not unrelated siblings.
    """
    by_version = {v["version"]: v for v in record.get("versions", [])}
    chain: List[Dict[str, Any]] = []
    cursor: Optional[int] = version
    guard = 0
    while cursor is not None:
        node = by_version.get(cursor)
        if node is None:
            break
        chain.append(node)
        cursor = node.get("parent_version")
        guard += 1
        if guard > len(by_version) + 1:
            raise ValueError("cycle detected in correction version graph")
    chain.reverse()

    ops: List[Dict[str, Any]] = []
    for node in chain:
        ops.extend(node.get("corrections", []))
    return ops


def mask_at_version(ctx: FovContext, record: Dict[str, Any], version: int) -> np.ndarray:
    """Reconstruct the mask as of a specific version, on the record's own detector."""
    return replay(ctx, ops_through_version(record, version), detector=record_detector(record))


def current_version(record: Dict[str, Any]) -> Optional[int]:
    """The record's active version, defaulting to the newest."""
    if not record.get("versions"):
        return None
    return record.get("active_version", record["versions"][-1]["version"])


def current_mask(ctx: FovContext, meta: Dict[str, Any]) -> Tuple[np.ndarray, Optional[int]]:
    """Latest corrected mask for a FOV, or the pipeline mask if uncorrected."""
    record = load_record(meta)
    active = current_version(record) if record else None
    if record is None or active is None:
        return ps.segment_context(ctx, k=None), None
    return mask_at_version(ctx, record, active), active


# --------------------------------------------------------------------------- #
# Version creation
# --------------------------------------------------------------------------- #
def save_version(
    ctx: FovContext,
    meta: Dict[str, Any],
    ops: List[Dict[str, Any]],
    message: str,
    attested: bool = False,
    base_version: Optional[int] = None,
    check_base: bool = False,
) -> Dict[str, Any]:
    """Append a correction version and return it with recomputed metrics.

    Args:
        attested: The operator explicitly asserts every remaining region in this
            FOV is a true plaque. Only attested versions contribute "kept"
            regions as positive training labels — see ``learning_service``. This
            is deliberately opt-in: silence is not evidence.
        base_version: The active version the edits were made on (None = the
            automated mask). Compared only when ``check_base`` is True.
        check_base: Refuse the save if ``base_version`` is no longer the active
            version, e.g. because another tab saved or reverted meanwhile.

    Raises:
        VersionConflict: ``check_base`` and the active version has moved on.

    Returns:
        The new version node, including ``metrics_after``.
    """
    validate_ops(ops, message)
    if not ops and not attested:
        raise ValueError("nothing to save: make an edit first")

    # The whole read-modify-write runs under the record's lock. Without it two
    # simultaneous saves (two tabs, or two servers on one folder) both read
    # version N, both wrote N+1, and one of them vanished while its client was
    # told "Saved".
    with _record_lock(meta):
        record = load_record(meta) or _new_record(meta)

        parent = current_version(record)
        if check_base and base_version != parent:
            raise VersionConflict(
                f"This field changed since you opened it: you edited "
                f"{'the automated mask' if base_version is None else f'version {base_version}'}, "
                f"but {'no version' if parent is None else f'version {parent}'} is active now "
                "(saved or reverted in another window). Reopen the field before saving.")
        next_version = max((v["version"] for v in record["versions"]), default=0) + 1

        if not record["versions"]:
            # A record with no edits yet (only flagged) has nothing to pin, so
            # it takes the detector the operator is looking at now.
            record["detector"] = DEFAULT_DETECTOR_PRESET
        node: Dict[str, Any] = {
            "version": next_version,
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "message": message,
            "corrections": ops,
            "attested": bool(attested),
            "detector": record_detector(record),
        }
        if parent is not None:
            node["parent_version"] = parent

        record["versions"].append(node)
        record["active_version"] = next_version

        mask = mask_at_version(ctx, record, next_version)
        metrics = ps.metrics_from_edited_mask(mask, ctx)
        metrics["Metric_Provenance"] = "reviewer_corrected"
        node["metrics_after"] = metrics

        _write_record(meta, record)
    node["_mask"] = mask
    return node


def revert(ctx: FovContext, meta: Dict[str, Any], version: int) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Make ``version`` active again and return its mask and metrics.

    Reverting does not delete history. A subsequent edit branches from here by
    recording ``parent_version = version``.
    """
    with _record_lock(meta):
        record = load_record(meta)
        if record is None:
            raise ValueError("no corrections recorded for this FOV")
        known = {v["version"] for v in record["versions"]}
        if version not in known:
            raise ValueError(f"unknown version {version}; have {sorted(known)}")

        record["active_version"] = version
        _write_record(meta, record)

    mask = mask_at_version(ctx, record, version)
    metrics = ps.metrics_from_edited_mask(mask, ctx)
    metrics["Metric_Provenance"] = "reviewer_corrected"
    return mask, metrics
