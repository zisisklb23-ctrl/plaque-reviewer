"""Live Phansalkar K preview — /api/threshold/*."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from plaque_reviewer.app.models.schemas import ThresholdPreviewRequest, ThresholdPreviewResponse
from plaque_reviewer.app.services import correction_service as cs
from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services import pipeline_service as ps

router = APIRouter(prefix="/api/threshold", tags=["threshold"])


@router.post("/preview", response_model=ThresholdPreviewResponse)
def preview(req: ThresholdPreviewRequest) -> ThresholdPreviewResponse:
    """Re-run steps 5-6 at a new K and return the mask. Saves nothing.

    Steps 1-4 (unmixing, zero-centering, CAA, structure mask) are unaffected by
    K, so only thresholding and morphological filtering are recomputed.
    """
    try:
        meta = ps.resolve_meta(req.ths_path)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    ctx = ps.build_fov_context(meta)
    if ctx is None:
        raise HTTPException(422, ps.unusable_reason(meta))

    try:
        k = ps.validate_k(req.k)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc

    # A field with saved corrections previews on the detector they were made
    # on, so a threshold edit saved from this preview replays to the same mask.
    mask = ps.segment_context(ctx, k=k, preset=cs.detector_for(meta))
    metrics = ps.metrics_from_pipeline(mask, ctx)
    metrics["Metric_Provenance"] = "threshold_preview"
    metrics["Phansalkar_K"] = k

    return ThresholdPreviewResponse(
        mask_png_b64=ims.mask_png(mask),
        mask_packed_b64=ims.mask_to_packed_bytes(mask),
        metrics=metrics,
        k=k,
    )
