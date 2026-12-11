"""Segmentation endpoints — /api/process/*."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Query

from plaque_reviewer.app.models.schemas import ProcessRequest, ProcessResponse, SmoothingCheckRequest
from plaque_reviewer.app.services import channel_service as chs
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import export_service as es
from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services import learning_service as ls
from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.app.services import smoothing_service as sms

router = APIRouter(prefix="/api/process", tags=["process"])

@router.post("/single", response_model=ProcessResponse)
def process_single(req: ProcessRequest, use_model: bool = Query(False)) -> ProcessResponse:
    """Segment one FOV and return raw/mask/overlay renderings plus metrics.

    If the FOV already has saved corrections, the corrected mask is returned so
    reopening a reviewed FOV shows the operator's work, not a fresh segmentation.
    """
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    ctx = ps.build_fov_context(meta)
    if ctx is None:
        raise HTTPException(422, ps.unusable_reason(meta))

    mask, version = cs.current_mask(ctx, meta)

    if version is None:
        metrics = ps.metrics_from_pipeline(mask, ctx)
        metrics["Metric_Provenance"] = "pipeline_only"
    else:
        metrics = ps.metrics_from_edited_mask(mask, ctx)
        metrics["Metric_Provenance"] = "reviewer_corrected"

    model_info = None
    if use_model:
        mask, model_info = ls.apply_postfilter(mask, ctx)
        if model_info.get("applied"):
            metrics = ps.metrics_from_edited_mask(mask, ctx)
            metrics["Metric_Provenance"] = "model_filtered"

    return ProcessResponse(
        metrics=metrics,
        raw_png_b64=ims.raw_png(ctx.ths_img),
        mask_png_b64=ims.mask_png(mask),
        overlay_png_b64=ims.overlay_png(ctx.ths_img, mask),
        mask_packed_b64=ims.mask_to_packed_bytes(mask),
        width=int(mask.shape[1]),
        height=int(mask.shape[0]),
        scale_um_px=ctx.scale,
        correction_version=version,
        model_info=model_info,
        # Sent only when tissue does not fill the frame, so the client can clip
        # its edits exactly as the server's replay does.
        tissue_packed_b64=(None if bool(ctx.structure_mask.all())
                           else ims.mask_to_packed_bytes(ctx.structure_mask.astype(bool))),
        excluded=es.exclusion_reason(meta),
        kind=es.field_kind(meta),
        exported_version=es.exported_version(meta),
        detector=cs.detector_for(meta),
    )


@router.post("/channels")
def channels(req: ProcessRequest) -> Dict[str, Any]:
    """580 channel, ratio z-map and centre-to-edge profile for the channel views.

    Display only; nothing here changes a mask or a metric.
    """
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        raise HTTPException(422, ps.unusable_reason(meta))
    try:
        return chs.channels(ctx)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/smoothing_check")
def smoothing_check(req: SmoothingCheckRequest) -> Dict[str, Any]:
    """Which of the detector's objects depend on its pre-smoothing (opt-in view).

    Describes the unedited detector mask at the requested sensitivity; saved or
    unsaved edits are not classified. Display only; nothing here changes a mask,
    a metric, a save, an export or the training data.
    """
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    try:
        result = sms.smoothing_check(meta, req.k)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if result is None:
        raise HTTPException(422, ps.unusable_reason(meta))
    return result
