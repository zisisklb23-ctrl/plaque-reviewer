"""Export corrected masks, QC overlays, and CSV rows.

Outputs land in ``output/reviewed/`` rather than overwriting ``output/{mouse}/``,
so the batch pipeline's physics-only results stay intact and comparable. Every
row carries ``Metric_Provenance`` so a reviewed burden is never silently pooled
with an unreviewed one in the LME.

Naming follows the batch pipeline: ``mask_{fname}.tif`` and ``qc_{fname}.png``.

Only analysed cohort fields reach ``master_reviewed_burden.csv``, the table the
statistics read. Fields in ``config.EXCLUDED_FOVS`` are refused, and validation
phantoms, uploads and staging-folder fields go to a separate
``non_cohort_reviewed.csv`` (matched by full path) so they can never be pooled
with cohort data.
"""

from __future__ import annotations

import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd
from skimage import color, io
from skimage.util import img_as_float, img_as_ubyte

from plaque_reviewer.app import settings
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.app.services import storage
from plaque_reviewer.app.services.pipeline_service import FovContext
from plaque_reviewer.config import EXCLUDED_FOVS

MASTER_CSV = "master_reviewed_burden.csv"
NON_COHORT_CSV = "non_cohort_reviewed.csv"


class ExportRefused(ValueError):
    """This field must not be written to the results table."""


def exclusion_reason(meta: Dict[str, Any]) -> Optional[str]:
    """Why a field is not part of the analysed cohort, or None if it is."""
    ths = meta["Paths"]["ThS"]
    name = os.path.basename(ths)
    if settings.is_upload(ths):
        return "Uploaded file, not part of the analysed cohort"
    if settings.is_phantom(ths):
        return "Validation phantom (synthetic image), not part of the cohort"
    if settings.is_staging(ths):
        return "Staging folder (not migrated), not part of the analysed cohort"
    if name in EXCLUDED_FOVS:
        return f"Excluded from analysis: {EXCLUDED_FOVS[name]}"
    return None


def field_kind(meta: Dict[str, Any]) -> str:
    ths = meta["Paths"]["ThS"]
    if settings.is_upload(ths):
        return "upload"
    if settings.is_phantom(ths):
        return "phantom"
    if settings.is_staging(ths):
        return "staging"
    return "cohort"


def _table_for(meta: Dict[str, Any]) -> str:
    name = MASTER_CSV if field_kind(meta) == "cohort" else NON_COHORT_CSV
    return os.path.join(settings.REVIEWER_EXPORT_DIR, name)


def _export_dirs(meta: Dict[str, Any]) -> Dict[str, str]:
    """Create and return the export directories for one field."""
    kind = field_kind(meta)
    if kind == "cohort":
        base = os.path.join(settings.REVIEWER_EXPORT_DIR, meta.get("MouseID", "Unknown"))
    elif kind == "upload":
        upload_id = os.path.basename(os.path.dirname(os.path.abspath(meta["Paths"]["ThS"])))
        base = os.path.join(settings.REVIEWER_EXPORT_DIR, "_uploads", upload_id)
    elif kind == "staging":
        base = os.path.join(settings.REVIEWER_EXPORT_DIR, "_staging", cs.staging_id(meta["Paths"]["ThS"]),
                            meta.get("MouseID", "Unknown"))
    else:
        base = os.path.join(settings.REVIEWER_EXPORT_DIR, "_phantoms")
    dirs = {"base": base, "masks": os.path.join(base, "masks"), "overlays": os.path.join(base, "overlays")}
    for path in dirs.values():
        settings.assert_write_allowed(path)
        os.makedirs(path, exist_ok=True)
    return dirs


def export_fov(ctx: FovContext, meta: Dict[str, Any]) -> Dict[str, Any]:
    """Write the corrected mask, QC overlay, and metrics row for one FOV.

    Raises:
        ExportRefused: the field is in ``config.EXCLUDED_FOVS``.

    Returns:
        The exported row, including output paths and ``Table`` (which CSV).
    """
    ths = meta["Paths"]["ThS"]
    fname = os.path.basename(ths)
    if fname in EXCLUDED_FOVS and field_kind(meta) == "cohort":
        raise ExportRefused(
            f"{fname} is excluded from the analysis ({EXCLUDED_FOVS[fname]}), so it is "
            "not written to the results table. Its corrections stay saved.")

    mask, version = cs.current_mask(ctx, meta)
    dirs = _export_dirs(meta)

    mask_path = settings.assert_write_allowed(os.path.join(dirs["masks"], f"mask_{fname}"))
    storage.atomic_write(mask_path, lambda tmp: io.imsave(tmp, img_as_ubyte(mask), check_contrast=False))

    overlay_name = f"qc_{os.path.splitext(fname)[0]}.png"
    overlay_path = settings.assert_write_allowed(os.path.join(dirs["overlays"], overlay_name))
    rgb = color.gray2rgb(img_as_float(ims.stretch_for_display(ctx.ths_img)))
    rgb[mask.astype(bool)] = [1.0, 0.0, 0.0]
    storage.atomic_write(overlay_path, lambda tmp: io.imsave(tmp, img_as_ubyte(rgb), check_contrast=False))

    if version is None:
        metrics = ps.metrics_from_pipeline(mask, ctx)
        provenance = "pipeline_only"
    else:
        metrics = ps.metrics_from_edited_mask(mask, ctx)
        provenance = "reviewer_corrected"

    row: Dict[str, Any] = {k: v for k, v in meta.items() if k != "Paths"}
    row.update(metrics)
    # SubtractionWeight / Weight_Calibrated are deliberately NOT exported. The
    # dual-evidence detector does not subtract channels, so the weight has had
    # no bearing on any number in this row since that change.

    # ONE SPELLING PER QUANTITY, shared with cohort_burden.csv. The metrics dict
    # calls the burden denominator Total_Area_um2 internally and the batch
    # runner calls the same number Tissue_Area_um2. The batch spelling wins
    # because it says what the area IS.
    row["Tissue_Area_um2"] = row.pop("Total_Area_um2", metrics.get("Total_Area_um2"))
    row["Scale_um_px"] = ctx.scale
    row["Correction_Version"] = version
    row["Metric_Provenance"] = provenance
    # Which detector the mask sits on (pinned per record since the detector freeze).
    row["Detector_Preset"] = cs.detector_for(meta)
    row["Exported_At"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    row["Mask_Path"] = mask_path
    row["Overlay_Path"] = overlay_path

    table = _table_for(meta)
    _upsert_row(table, row, by_name=field_kind(meta) == "cohort")
    row["Table"] = table
    return row


def _row_key(filename: Any, by_name: bool) -> str:
    text = str(filename)
    return os.path.basename(text.replace("\\", "/")) if by_name else os.path.abspath(text)


def _upsert_row(path: str, row: Dict[str, Any], by_name: bool) -> None:
    """Replace this field's row (or add it) in ``path``, atomically, under a lock.

    Cohort rows are matched by FILE NAME, not by absolute path. The path
    differs between machines and folders, so matching on it added a second row
    for the same field whenever the project was moved, and the statistics then
    counted that field twice.
    """
    path = settings.assert_write_allowed(path)
    new = pd.DataFrame([row])
    key = _row_key(row.get("Filename"), by_name)
    with storage.locked(path):
        if os.path.exists(path) and os.path.getsize(path) > 0:
            existing = pd.read_csv(path)
            if "Filename" in existing.columns:
                keep = existing["Filename"].map(lambda f: _row_key(f, by_name)) != key
                existing = existing[keep]
            combined = pd.concat([existing, new], ignore_index=True)
        else:
            combined = new
        storage.atomic_write_csv(path, combined)


def exported_version(meta: Dict[str, Any]) -> Optional[int]:
    """Correction version of this field's exported row.

    Returns 0 for a row exported from the automated mask, None if the field
    has never been exported (or the table cannot be read).
    """
    path = _table_for(meta)
    if not os.path.exists(path):
        return None
    by_name = field_kind(meta) == "cohort"
    key = _row_key(meta["Paths"]["ThS"], by_name)
    try:
        table = pd.read_csv(path, usecols=["Filename", "Correction_Version"])
    except (ValueError, OSError, pd.errors.EmptyDataError):
        return None
    hits = table[table["Filename"].map(lambda f: _row_key(f, by_name)) == key]
    if hits.empty:
        return None
    value = hits["Correction_Version"].iloc[-1]
    return 0 if value is None or (isinstance(value, float) and math.isnan(value)) else int(value)
