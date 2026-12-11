"""Adaptive learning endpoints — /api/learning/*."""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException

from plaque_reviewer.app.models.schemas import TrainRequest, TrainResponse
from plaque_reviewer.app.services import learning_service as ls

router = APIRouter(prefix="/api/learning", tags=["learning"])


@router.post("/train", response_model=TrainResponse)
def train(req: TrainRequest) -> TrainResponse:
    """Train a RandomForest post-filter from adjudicated corrections.

    Fails with 400 rather than training a misleading model when the evidence is
    insufficient: too few adjudicated regions, only one class, or corrections
    from a single mouse (which makes between-mouse accuracy unmeasurable).
    """
    try:
        report = ls.train_tissue(req.tissue)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return TrainResponse(**report)


@router.get("/status")
def status() -> Dict[str, Optional[Dict[str, Any]]]:
    """Current model version, sample count, and CV accuracy per tissue."""
    return ls.status()
