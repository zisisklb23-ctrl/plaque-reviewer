"""The reviewer must segment identically to the batch cohort pipeline.

The reviewer (``app/services/pipeline_service.py``) and the batch runner
(``pipelines/run_cohort_analysis.py``) both quantify the same acquisitions, so a
FOV opened in the GUI must report the same mask and the same numbers as the row
in ``cohort_burden.csv``. If they drift, the operator would hand-correct a mask
that the analysis never produced.

HISTORY: this file previously asserted parity against ``process_single_fov``,
the weighted-subtraction path. That detector was measured to find 0 plaques in
FAD as well as WT at 40x and has been replaced by the dual-evidence
ratio detector. Asserting parity against it would now pin the reviewer
to a known-dead detector, so the target of the comparison was changed.
"""

from __future__ import annotations

import logging
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.app.services import pipeline_service as ps
from plaque_reviewer.config import RATIO_SEG
from plaque_reviewer.src.core.ratio_segmentation import (
    detector_config, measure, segment_by_ratio, tissue_ratio_k,
)

logging.getLogger("PlaqueReviewer").addHandler(logging.NullHandler())


def _synthetic_metas() -> list:
    """Phantom pairs named like cohort fields (brain and both eyes), for a fresh
    clone with no acquisitions. Written to a temporary folder at collection time."""
    import atexit
    import shutil
    import tempfile

    import tifffile

    from plaque_reviewer.config import IMAGING
    from plaque_reviewer.src.utils.data_crawler import DataCrawler
    from plaque_reviewer.tools.make_validation_phantom import build

    root = tempfile.mkdtemp(prefix="parity-fields-")
    atexit.register(shutil.rmtree, root, True)
    ths, af, _tissue, _plaques = build(frame_filling=True)
    for tissue in ("Brain", "Leye", "Reye"):
        folder = os.path.join(root, "FAD", "FAD1", f"FAD1{tissue}")
        os.makedirs(folder)
        tifffile.imwrite(os.path.join(folder, f"FAD1{tissue}520S1.tif"), ths)
        tifffile.imwrite(os.path.join(folder, f"FAD1{tissue}580S1.tif"), af)
    return DataCrawler([root], logging.getLogger("PlaqueReviewer"), IMAGING).scan_eligible_pairs(["all"])


def _sample_metas(limit: int = 3):
    """A few real FOVs spanning tissues; synthetic fields when none are on disk."""
    try:
        metas = ps.scan_all()
    except Exception:  # pragma: no cover
        metas = []
    if not metas:
        metas = _synthetic_metas()

    picked, seen = [], set()
    for meta in metas:
        tissue = meta.get("Tissue")
        if tissue in seen:
            continue
        seen.add(tissue)
        picked.append(meta)
        if len(picked) >= limit:
            break
    return picked


@pytest.mark.parametrize("preset", [None, "chosen_2026-11-14", "frozen_2026-10-26", "thesis_aug"])
@pytest.mark.parametrize("meta", _sample_metas(), ids=lambda m: os.path.basename(m["Paths"]["ThS"]))
def test_reviewer_mask_matches_batch_detector(meta, preset):
    """Reviewer mask must be bit-identical to the core detector's output, per preset.

    ``None`` is the Review page's default and must be the chosen detector
    (chosen_2026-11-14 since 14 Nov 2026; frozen_2026-10-26 before);
    "thesis_aug" is what a pre-freeze correction is replayed on.
    """
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        pytest.skip("FOV unusable")

    reviewer_mask = ps.segment_context(ctx, preset=preset)

    # Parity is against the operating point the BATCH RUNNER uses for that
    # preset (run_cohort_analysis.analyse -> tissue_ratio_k with the preset's
    # own tissue scale, 1.0 everywhere for the frozen detector).
    cfg = detector_config(preset if preset is not None else "chosen_2026-11-14")
    expected = segment_by_ratio(
        ctx.ths_img, ctx.auto_img, ctx.scale,
        ratio_k=tissue_ratio_k(ctx.tissue, float(cfg["RATIO_K"]), cfg),
        config=cfg,
    )
    assert expected is not None, "core detector rejected a FOV the reviewer accepted"
    core_mask, core_tissue, _diag = expected

    assert reviewer_mask.shape == core_mask.shape
    assert np.array_equal(reviewer_mask, core_mask), (
        f"reviewer diverged from the batch detector: "
        f"{int(np.logical_xor(reviewer_mask, core_mask).sum())} pixels differ"
    )
    # The denominator must match too, or burden differs even with an equal mask.
    assert np.array_equal(ctx.structure_mask, core_tissue)


@pytest.mark.parametrize("meta", _sample_metas(), ids=lambda m: os.path.basename(m["Paths"]["ThS"]))
def test_reviewer_metrics_match_batch_metrics(meta):
    """Burden, count and areas must agree with the batch measurement."""
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        pytest.skip("FOV unusable")

    mask = ps.segment_context(ctx)
    reviewer = ps.metrics_from_pipeline(mask, ctx)
    batch = measure(mask, ctx.structure_mask, ctx.scale)

    assert reviewer["Plaque_Burden_Pct"] == pytest.approx(batch["Plaque_Burden_Pct"])
    assert reviewer["Plaque_Area_um2"] == pytest.approx(batch["Plaque_Area_um2"])
    assert reviewer["Total_Area_um2"] == pytest.approx(batch["Tissue_Area_um2"])


@pytest.mark.parametrize("meta", _sample_metas(1), ids=lambda m: os.path.basename(m["Paths"]["ThS"]))
def test_edited_metrics_agree_on_unedited_mask(meta):
    """Edited-mask metrics must reproduce pipeline metrics when nothing changed."""
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        pytest.skip("FOV unusable")

    mask = ps.segment_context(ctx)
    pipeline_metrics = ps.metrics_from_pipeline(mask, ctx)
    edited_metrics = ps.metrics_from_edited_mask(mask, ctx)

    assert edited_metrics["Plaque_Burden_Pct"] == pytest.approx(pipeline_metrics["Plaque_Burden_Pct"])
    assert edited_metrics["Plaque_Area_um2"] == pytest.approx(pipeline_metrics["Plaque_Area_um2"])
    assert edited_metrics["Plaque_Count"] == pipeline_metrics["Plaque_Count"]


@pytest.mark.parametrize("meta", _sample_metas(1), ids=lambda m: os.path.basename(m["Paths"]["ThS"]))
def test_scale_never_falls_back_to_20x(meta):
    """A missing sidecar must use the 40x cohort default, not the 20x config.

    The 20x fallback inflates every area by 26x.
    """
    from plaque_reviewer.config import COHORT_40X_SCALE_UM_PX, IMAGING, LEGACY_20X

    # The 20x scale is no longer a live parameter at all.
    assert "DEFAULT_SCALE_UM_PX" not in IMAGING
    ctx = ps.build_fov_context(meta)
    if ctx is None:
        pytest.skip("FOV unusable")
    assert ctx.scale != pytest.approx(LEGACY_20X["DEFAULT_SCALE_UM_PX"]), (
        "FOV is using the stale 20x scale"
    )
    assert ctx.scale == pytest.approx(COHORT_40X_SCALE_UM_PX, rel=0.2)


def test_sensitivity_validation_rejects_out_of_range():
    """Sensitivity outside the supported range is refused, not clamped."""
    from plaque_reviewer.config import REVIEWER

    mid = (REVIEWER["K_MIN"] + REVIEWER["K_MAX"]) / 2
    assert ps.validate_k(mid) == mid
    for bad in (REVIEWER["K_MIN"] - 0.5, REVIEWER["K_MAX"] + 0.5, 0.0, 100.0):
        with pytest.raises(ValueError):
            ps.validate_k(bad)


def test_zdl_guard_refuses_raw_data_writes():
    """No write may resolve inside a raw acquisition tree."""
    from plaque_reviewer.app import settings

    with pytest.raises(PermissionError):
        settings.assert_write_allowed(
            os.path.join(settings.DATA_DIRS[0], "FAD3", "evil.tif")
        )
    with pytest.raises(PermissionError):
        settings.assert_write_allowed("/tmp/escape.tif")

    ok = settings.assert_write_allowed(os.path.join(settings.CORRECTIONS_DIR, "x.json"))
    assert ok.startswith(os.path.abspath(settings.OUTPUT_DIR))
