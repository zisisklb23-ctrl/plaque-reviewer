"""Export endpoints — /api/export/*."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from plaque_reviewer.app.models.schemas import ExportFovRequest, ExportResponse
from plaque_reviewer.app.services import export_service as es
from plaque_reviewer.app.services import pipeline_service as ps

router = APIRouter(prefix="/api/export", tags=["export"])


@router.post("/fov", response_model=ExportResponse)
def export_fov(req: ExportFovRequest) -> ExportResponse:
    """Export one FOV's corrected mask, QC overlay, and CSV row."""
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    ctx = ps.build_fov_context(meta)
    if ctx is None:
        raise HTTPException(422, ps.unusable_reason(meta))

    row = es.export_fov(ctx, meta)
    return ExportResponse(
        exported=[row.get("Filename")],
        failed=[],
        master_csv=row["Table"],
        correction_version=row.get("Correction_Version"),
        cohort=es.field_kind(meta) == "cohort",
    )
