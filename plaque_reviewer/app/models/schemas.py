"""Pydantic request/response models for the Plaque Reviewer API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from plaque_reviewer.config import REVIEWER


# --------------------------------------------------------------------------- #
# File discovery
# --------------------------------------------------------------------------- #
class FovNode(BaseModel):
    filename: str
    ths_path: str
    auto_path: Optional[str] = None
    slice_id: str
    fov: str
    status: str
    has_af: bool = True
    # Why this field is not part of the analysed cohort (config.EXCLUDED_FOVS,
    # a validation phantom, an upload or a staging folder). None for an analysed field.
    excluded: Optional[str] = None
    kind: str = "cohort"   # "cohort" | "phantom" | "upload" | "staging"
    # Saved corrections exist (independent of the flag, which can hide this).
    corrected: bool = False


class TissueNode(BaseModel):
    name: str
    fovs: List[FovNode]


class MouseNode(BaseModel):
    id: str
    genotype: str
    fixative: str
    tissues: List[TissueNode]


class ScanResponse(BaseModel):
    mice: List[MouseNode]
    total_fovs: int
    reviewed_fovs: int
    # Fields that belong to the analysed cohort (not excluded, not a phantom or
    # upload) and how many of those carry saved corrections.
    analysed_fovs: int = 0
    analysed_reviewed: int = 0
    corrupt_fovs: List[str] = []


# --------------------------------------------------------------------------- #
# Processing
# --------------------------------------------------------------------------- #
class ProcessRequest(BaseModel):
    ths_path: str


class ProcessResponse(BaseModel):
    metrics: Dict[str, Any]
    raw_png_b64: str
    mask_png_b64: str
    overlay_png_b64: str
    mask_packed_b64: str
    width: int
    height: int
    scale_um_px: float
    correction_version: Optional[int] = None
    model_info: Optional[Dict[str, Any]] = None
    tissue_packed_b64: Optional[str] = None
    excluded: Optional[str] = None
    kind: str = "cohort"
    exported_version: Optional[int] = None
    # Detector preset the field is shown on: its saved corrections' detector,
    # or the frozen default (correction_service.detector_for).
    detector: Optional[str] = None


# --------------------------------------------------------------------------- #
# Threshold preview
# --------------------------------------------------------------------------- #
class ThresholdPreviewRequest(BaseModel):
    ths_path: str
    k: float = Field(
        ...,
        ge=REVIEWER["K_MIN"],
        le=REVIEWER["K_MAX"],
        description="Ratio cut (robust deviations above the field's median tissue ratio). Lower = more detections.",
    )


class SmoothingCheckRequest(BaseModel):
    ths_path: str
    k: Optional[float] = Field(
        default=None,
        ge=REVIEWER["K_MIN"],
        le=REVIEWER["K_MAX"],
        description="Sensitivity on screen; null = the cut the field's mask was detected at.",
    )


class ThresholdPreviewResponse(BaseModel):
    mask_png_b64: str
    mask_packed_b64: str
    metrics: Dict[str, Any]
    k: float


# --------------------------------------------------------------------------- #
# Corrections
# --------------------------------------------------------------------------- #
class CorrectionOp(BaseModel):
    type: str
    pixels: Optional[List[List[int]]] = None
    brush_size: Optional[int] = Field(
        default=None, ge=REVIEWER["BRUSH_MIN_PX"], le=REVIEWER["BRUSH_MAX_PX"]
    )
    # Pixel (x, y) inside the region to remove. Stable across the re-labelling
    # that happens between replayed removals, which `region_id` was not.
    seed: Optional[List[int]] = None
    # LEGACY: label index, kept so pre-seed correction records still replay.
    region_id: Optional[int] = None
    polygon: Optional[List[List[int]]] = None
    new_k: Optional[float] = Field(default=None, ge=REVIEWER["K_MIN"], le=REVIEWER["K_MAX"])


class SaveCorrectionsRequest(BaseModel):
    ths_path: str
    corrections: List[CorrectionOp]
    version_message: str = ""
    attested: bool = Field(
        default=False,
        description=(
            "Operator asserts every remaining region in this FOV is a true "
            "plaque. Required for kept regions to count as positive training "
            "labels; unattested FOVs contribute only erasures and additions."
        ),
    )
    # The active version the edits were made on: ``correction_version`` from
    # /api/process/single, then ``version`` from each save or revert response
    # (null = the automated mask). When the field is sent and no longer matches
    # the record's active version, the save is refused with 409
    # (code "version_conflict"). Omitted = no check.
    base_version: Optional[int] = None


class SaveCorrectionsResponse(BaseModel):
    version: int
    metrics: Dict[str, Any]
    mask_png_b64: str
    status: str


class HistoryVersion(BaseModel):
    version: int
    timestamp: str
    message: str
    parent_version: Optional[int] = None
    attested: bool = False
    n_operations: int
    metrics_after: Dict[str, Any] = {}


class HistoryResponse(BaseModel):
    ths_path: str
    active_version: Optional[int]
    flagged: bool
    versions: List[HistoryVersion]
    # Correction version of this field's row in the exported results table:
    # 0 = exported before any correction (automated), None = never exported.
    exported_version: Optional[int] = None


class RevertRequest(BaseModel):
    ths_path: str
    version: int


class RevertResponse(BaseModel):
    version: int
    metrics: Dict[str, Any]
    mask_png_b64: str


class FlagRequest(BaseModel):
    ths_path: str
    flagged: bool = True


class FlagResponse(BaseModel):
    ths_path: str
    status: str


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
class ExportFovRequest(BaseModel):
    ths_path: str


class ExportResponse(BaseModel):
    exported: List[Optional[str]]
    failed: List[Dict[str, str]] = []
    master_csv: str
    correction_version: Optional[int] = None
    # False for phantoms, uploads and staging fields, which go to non_cohort_reviewed.csv.
    cohort: bool = True


# --------------------------------------------------------------------------- #
# Learning
# --------------------------------------------------------------------------- #
class TrainRequest(BaseModel):
    tissue: str


class TrainResponse(BaseModel):
    tissue: str
    version: int
    n_samples: int
    n_positive: int
    n_negative: int
    n_user_added: int
    n_excluded_unattested: int
    n_mice: int
    cv_scheme: str
    accuracy: float
    accuracy_std: float
    feature_importances: Dict[str, float]
    trained_at: str
    model_path: str
