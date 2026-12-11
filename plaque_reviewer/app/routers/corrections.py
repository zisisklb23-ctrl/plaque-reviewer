"""Correction persistence — /api/corrections/*."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from plaque_reviewer.app.models.schemas import (
    FlagRequest,
    FlagResponse,
    HistoryResponse,
    HistoryVersion,
    RevertRequest,
    RevertResponse,
    SaveCorrectionsRequest,
    SaveCorrectionsResponse,
)
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import export_service as es
from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services import pipeline_service as ps

router = APIRouter(prefix="/api/corrections", tags=["corrections"])


def _ctx_for(ths_path: str):
    try:
        meta = ps.resolve_meta(ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        raise HTTPException(422, ps.unusable_reason(meta))
    return meta, ctx


@router.post("/save", response_model=SaveCorrectionsResponse)
def save(req: SaveCorrectionsRequest) -> SaveCorrectionsResponse:
    """Append a correction version and return recomputed metrics."""
    meta, ctx = _ctx_for(req.ths_path)
    ops = [op.model_dump(exclude_none=True) for op in req.corrections]

    try:
        node = cs.save_version(ctx, meta, ops, req.version_message, attested=req.attested,
                               base_version=req.base_version,
                               check_base="base_version" in req.model_fields_set)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    # The mask the save itself replayed, under the record lock. Re-reading the
    # record here could pick up a version another request wrote meanwhile.
    mask = node.pop("_mask")
    return SaveCorrectionsResponse(
        version=node["version"],
        metrics=node["metrics_after"],
        mask_png_b64=ims.mask_png(mask),
        status=cs.status_for(meta),
    )


@router.get("/history/{fov_id:path}", response_model=HistoryResponse)
def history(fov_id: str) -> HistoryResponse:
    """All correction versions for a FOV, including branch links."""
    try:
        meta = ps.resolve_meta(fov_id)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    record = cs.load_record(meta)
    exported = es.exported_version(meta)
    if record is None:
        return HistoryResponse(ths_path=fov_id, active_version=None, flagged=False, versions=[],
                               exported_version=exported)

    return HistoryResponse(
        ths_path=fov_id,
        active_version=cs.current_version(record),
        flagged=bool(record.get("flagged")),
        exported_version=exported,
        versions=[
            HistoryVersion(
                version=v["version"],
                timestamp=v["timestamp"],
                message=v.get("message", ""),
                parent_version=v.get("parent_version"),
                attested=bool(v.get("attested")),
                n_operations=len(v.get("corrections", [])),
                metrics_after=v.get("metrics_after", {}),
            )
            for v in record.get("versions", [])
        ],
    )


@router.post("/revert", response_model=RevertResponse)
def revert(req: RevertRequest) -> RevertResponse:
    """Make an earlier version active. History is preserved, not truncated."""
    meta, ctx = _ctx_for(req.ths_path)
    try:
        mask, metrics = cs.revert(ctx, meta, req.version)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    return RevertResponse(version=req.version, metrics=metrics, mask_png_b64=ims.mask_png(mask))


@router.post("/flag", response_model=FlagResponse)
def flag(req: FlagRequest) -> FlagResponse:
    """Flag or unflag a FOV for re-review."""
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return FlagResponse(ths_path=req.ths_path, status=cs.set_flag(meta, req.flagged))
