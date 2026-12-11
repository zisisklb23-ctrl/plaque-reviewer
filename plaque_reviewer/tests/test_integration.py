"""End-to-end integration of the LIVE pipeline, and the one-implementation rule.

WHAT THIS REPLACED
------------------
This file used to import ``src.config`` / ``src.core.*`` — the V1 tree at the
REPOSITORY ROOT, not plaque_reviewer. It exercised the weighted-subtraction path of
a superseded codebase and passed, which is worse than not existing: a green
integration test in the V2 suite reads as "the pipeline works" while testing
code no analysis has used since the ratio detector replaced it, against a config whose scale default is
the 20x 0.498 µm/px.

It now covers the pipeline that actually produces numbers, and pins the property
that matters most across this project's history: the reviewer and the batch
runner must be ONE implementation, not two that agree today.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.config import COHORT_40X_SCALE_UM_PX, IMAGING, RATIO_SEG
from plaque_reviewer.src.core.ratio_segmentation import (
    measure, segment_by_ratio, tissue_ratio_k,
)


def _synthetic_pair(seed: int = 0):
    """A tissue field with three bright, ratio-elevated discs — i.e. plaques."""
    rng = np.random.default_rng(seed)
    ped = RATIO_SEG["PEDESTAL_COUNTS"]
    h = w = 512
    # Full-frame tissue, like the real 40x delivery (no empty background).
    ths = ped + 2000 + rng.normal(0, 60, (h, w))
    auto = ped + 1800 + rng.normal(0, 60, (h, w))
    yy, xx = np.mgrid[0:h, 0:w]
    for cy, cx in ((128, 128), (256, 300), (380, 150)):
        d = (yy - cy) ** 2 + (xx - cx) ** 2 < 30 ** 2
        ths[d] += 9000          # bright in 520
        auto[d] += 900          # only slightly brighter in 580 -> ratio elevated
    return (np.clip(ths, 0, 65535).astype(np.uint16),
            np.clip(auto, 0, 65535).astype(np.uint16))


def test_detector_finds_planted_plaques_and_measures_them():
    """Detect -> measure, on a field whose answer is known by construction."""
    ths, auto = _synthetic_pair()
    result = segment_by_ratio(ths, auto, COHORT_40X_SCALE_UM_PX,
                              ratio_k=tissue_ratio_k("Brain", RATIO_SEG["RATIO_K"]))
    assert result is not None, "detector rejected a frame containing obvious plaques"
    mask, tissue, diag = result

    m = measure(mask, tissue, COHORT_40X_SCALE_UM_PX)
    assert m["Plaque_Count"] == 3, f"expected the 3 planted discs, got {m['Plaque_Count']}"
    assert m["Plaque_Area_um2"] > 0
    assert m["Tissue_Area_um2"] > 0
    assert 0 < m["Plaque_Burden_Pct"] < 100
    assert diag["mode"] == "dual_evidence"


def test_reviewer_and_batch_are_one_implementation():
    """The GUI must call the same function, not a parallel copy of the maths.

    Two implementations that agree today drift tomorrow. This asserts they are
    literally the same object, which no amount of later editing can weaken into
    a coincidence.
    """
    from plaque_reviewer.app.services import pipeline_service as ps
    from plaque_reviewer.pipelines import run_cohort_analysis as batch
    import plaque_reviewer.src.core.ratio_segmentation as core

    assert ps.segment_by_ratio is core.segment_by_ratio
    assert batch.segment_by_ratio is core.segment_by_ratio
    assert ps.tissue_ratio_k is core.tissue_ratio_k
    assert batch.tissue_ratio_k is core.tissue_ratio_k


def test_burden_is_scale_invariant():
    """Burden is a ratio, so it must not move when the pixel scale does.

    Guards the metric that carries the thesis result against the ~3% residual
    uncertainty in the confirmed 40x scale: areas shift with it, burden cannot.
    """
    ths, auto = _synthetic_pair()
    ek = tissue_ratio_k("Brain", RATIO_SEG["RATIO_K"])
    a = segment_by_ratio(ths, auto, COHORT_40X_SCALE_UM_PX, ratio_k=ek)
    b = segment_by_ratio(ths, auto, COHORT_40X_SCALE_UM_PX * 1.10, ratio_k=ek)
    assert a is not None and b is not None

    ma = measure(a[0], a[1], COHORT_40X_SCALE_UM_PX)
    mb = measure(b[0], b[1], COHORT_40X_SCALE_UM_PX * 1.10)
    assert ma["Plaque_Burden_Pct"] == pytest.approx(mb["Plaque_Burden_Pct"], rel=1e-9)
    assert mb["Plaque_Area_um2"] > ma["Plaque_Area_um2"]   # areas DO move


def test_no_live_path_uses_the_20x_default_scale():
    """The retired 20x scale must never reach a 40x measurement.

    Falling back to it is a 5.1x linear / 26x AREA error that returns a
    plausible number, which is why it went unnoticed. The crawler's fallback is
    now the 40x cohort default; this pins that they are not the same value.
    """
    from plaque_reviewer.config import LEGACY_20X
    assert "DEFAULT_SCALE_UM_PX" not in IMAGING   # not a live parameter since the 26 Oct clean-up
    assert LEGACY_20X["DEFAULT_SCALE_UM_PX"] != pytest.approx(COHORT_40X_SCALE_UM_PX)

    import logging
    from plaque_reviewer.src.utils.data_crawler import DataCrawler
    crawler = DataCrawler([], logging.getLogger("test"), IMAGING)
    missing = crawler.get_pixel_scale("/nonexistent/FAD9Brain520S1.tif")
    assert missing == pytest.approx(COHORT_40X_SCALE_UM_PX), (
        "a missing sidecar fell back to the 20x default"
    )
