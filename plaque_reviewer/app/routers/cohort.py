"""Cohort sensitivity view — /api/cohort/*.

Burden against the cut, 5xFAD against wild-type, with a separate cut for brain
and eyes and live exact statistics. Burden numbers come from tools/sensitivity_sweep.py, the tests from
src/core/group_tests.py; see services/cohort_service.py.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from plaque_reviewer.app.services import cohort_service as cos

router = APIRouter(prefix="/api/cohort", tags=["cohort"])


class CohortExportRequest(BaseModel):
    variant: str
    cut: Optional[float] = None        # one cut for every tissue (fallback)
    brain_cut: Optional[float] = None
    eye_cut: Optional[float] = None
    source: Optional[str] = None


def _data(source: Optional[str]) -> Dict[str, Any]:
    if source is not None and source not in cos.SOURCE_KINDS:
        raise HTTPException(400, f"unknown source {source!r}")
    data = cos.load(source)
    if data is None:
        raise HTTPException(404, "that data source is not available: run Recompute, or tools/sensitivity_sweep.py")
    return data


def _variant(data: Dict[str, Any], variant: str) -> str:
    if variant not in data["variants"]:
        raise HTTPException(400, f"unknown option {variant!r}")
    return variant


@router.get("")
def overview(source: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Available sources, the chosen one's options and cuts, and any recompute in progress.

    ``source`` is "sweep" (all analysed fields, from the script) or "app" (a
    recompute on this folder); without it, the default is the script's run."""
    job = cos.job_status()
    sources = cos.sources_info()
    if not sources:
        return {"available": False, "sources": [], "job": job}
    data = _data(source)
    return {
        "available": True,
        "sources": sources,
        "default_source": cos.default_source(),
        "source": data["source"],
        "variants": cos.variant_info(data["variants"]),
        "cuts": data["cuts"],
        "tissues": cos.TISSUES,
        "default_cuts": cos.default_cuts(data),
        "default_variant": cos.default_variant(data),
        "has_density": cos.has_density(data),
        "job": job,
    }


@router.get("/summary")
def summary(variant: str = Query(...), source: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Group mean ± SEM of mouse means (burden and, where the sweep has it, plaque
    density) and % of fields with any detection at every cut, plus the exact
    5xFAD-vs-wild-type statistics at every cut and tissue for each quantity."""
    data = _data(source)
    _variant(data, variant)
    return {"variant": variant, "rows": cos.summary_rows(data, variant),
            "tests": cos.tests_rows(data, variant),
            "tests_density": cos.tests_rows(data, variant, "density")}


@router.get("/fields")
def fields(variant: str = Query(...), cut: Optional[float] = Query(None),
           brain_cut: Optional[float] = Query(None), eye_cut: Optional[float] = Query(None),
           source: Optional[str] = Query(None)) -> Dict[str, Any]:
    """Every field, brain fields at ``brain_cut`` and eye fields at ``eye_cut``
    (``cut`` stands in for whichever is not given)."""
    data = _data(source)
    _variant(data, variant)
    try:
        cuts = cos.tissue_cuts(data, cut, brain_cut, eye_cut)
        rows = cos.field_rows(data, variant, cut, brain_cut, eye_cut)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {"variant": variant, "cut": cut, "brain_cut": cuts["Brain"], "eye_cut": cuts["L-Eye"], "rows": rows}


@router.post("/export")
def export(req: CohortExportRequest) -> Dict[str, str]:
    """Write the per-field table, group summary and statistics at the chosen cuts to output/cohort_view/."""
    try:
        if req.source is not None and req.source not in cos.SOURCE_KINDS:
            raise ValueError(f"unknown source {req.source!r}")
        return cos.export(req.variant, req.cut, req.source, req.brain_cut, req.eye_cut)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/recompute")
def recompute() -> Dict[str, Any]:
    """Run the sweep (every option, every cut) on the fields this app can see, in the background."""
    try:
        return cos.start_recompute()
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.get("/recompute")
def recompute_status() -> Optional[Dict[str, Any]]:
    """Progress of the current or last recompute (null if none ran)."""
    return cos.job_status()
