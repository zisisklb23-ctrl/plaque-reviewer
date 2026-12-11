"""Correction replay, versioning, and client/server rasterisation agreement.

The reviewer paints a mask in the browser but stores only an *operation log*;
the server rebuilds the mask by replaying it. If the two rasterise differently,
the operator silently saves something other than what they drew. These tests
pin the conventions that keep them identical:

* brush  -> strict disk (d^2 < r^2), matching ``skimage.draw.disk`` and
  ``paintDisk`` in static/tools.js
* lasso  -> pixel-centre sampling, matching ``pointInPolygon`` in
  static/tools.js (NOT ``skimage.draw.polygon``, which also fills the boundary)

Verified against the live UI on 2026-07-15: a combined add+lasso+erase session
replayed to 7799/7799 pixels with 0 differing.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from skimage import draw

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.app.services import correction_service as cs


def test_skimage_disk_uses_strict_inequality():
    """Pins the convention the JS brush must mirror.

    If a skimage upgrade ever switches to `<=`, this fails and tells us
    static/tools.js must change with it.
    """
    for radius in (3, 5, 12):
        mask = np.zeros((41, 41), dtype=bool)
        rr, cc = draw.disk((20, 20), radius, shape=mask.shape)
        mask[rr, cc] = True

        yy, xx = np.ogrid[:41, :41]
        d2 = (yy - 20) ** 2 + (xx - 20) ** 2
        assert np.array_equal(mask, d2 < radius ** 2), f"disk r={radius} is not strict"
        assert not np.array_equal(mask, d2 <= radius ** 2)


def test_polygon_fill_uses_centre_sampling():
    """An 80x80 lasso must fill 6400 px, not 6561.

    ``skimage.draw.polygon`` would include the boundary row+column (81x81) and
    disagree with the browser by 161 px.
    """
    mask = np.zeros((256, 256), dtype=bool)
    square = [[100, 100], [180, 100], [180, 180], [100, 180]]
    cs._polygon_fill(mask, square, True)

    assert mask.sum() == 80 * 80, f"expected 6400 px, got {int(mask.sum())}"

    boundary = np.zeros((256, 256), dtype=bool)
    rr, cc = draw.polygon(np.array([p[1] for p in square]),
                          np.array([p[0] for p in square]), shape=boundary.shape)
    boundary[rr, cc] = True
    assert int(boundary.sum()) - int(mask.sum()) == 161, "the 161 px gap this guards against"


def test_polygon_fill_ignores_degenerate_polygons():
    mask = np.zeros((32, 32), dtype=bool)
    cs._polygon_fill(mask, [[1, 1], [2, 2]], True)
    assert mask.sum() == 0


def test_paint_disk_is_clipped_to_bounds():
    """A brush at the border must not wrap or raise."""
    mask = np.zeros((32, 32), dtype=bool)
    cs._paint(mask, [[0, 0]], 5, True)
    assert mask[0, 0]
    assert mask[:6, :6].any()
    assert not mask[20:, 20:].any()


def test_paint_ignores_out_of_frame_centres():
    mask = np.zeros((32, 32), dtype=bool)
    cs._paint(mask, [[999, 999], [-5, -5]], 4, True)
    assert mask.sum() == 0


def test_validate_ops_rejects_unknown_type():
    with pytest.raises(ValueError, match="unknown correction type"):
        cs.validate_ops([{"type": "sudo_delete_everything"}])


def test_validate_ops_rejects_out_of_range_k():
    with pytest.raises(ValueError):
        cs.validate_ops([{"type": "threshold_adjust", "new_k": 99.0}])
    cs.validate_ops([{"type": "threshold_adjust", "new_k": 3.0}])  # in range


def test_ops_through_version_follows_only_its_own_branch():
    """A branched history must replay its lineage, not sibling branches."""
    record = {
        "versions": [
            {"version": 1, "corrections": [{"type": "erase", "pixels": [[1, 1]]}]},
            {"version": 2, "parent_version": 1, "corrections": [{"type": "add", "pixels": [[2, 2]]}]},
            {"version": 3, "parent_version": 1, "corrections": [{"type": "add", "pixels": [[3, 3]]}]},
        ]
    }
    branch = cs.ops_through_version(record, 3)
    assert [o["type"] for o in branch] == ["erase", "add"]
    assert branch[1]["pixels"] == [[3, 3]], "v3 must not inherit v2's sibling edit"

    other = cs.ops_through_version(record, 2)
    assert other[1]["pixels"] == [[2, 2]]


def test_ops_through_version_detects_cycles():
    """A corrupted record must raise rather than spin forever."""
    record = {
        "versions": [
            {"version": 1, "parent_version": 2, "corrections": []},
            {"version": 2, "parent_version": 1, "corrections": []},
        ]
    }
    with pytest.raises(ValueError, match="cycle"):
        cs.ops_through_version(record, 1)


def test_remove_region_deletes_only_that_component():
    """select_remove must resolve labels in skimage's raster order."""
    mask = np.zeros((32, 32), dtype=bool)
    mask[2:6, 2:6] = True     # component 1 (first in raster order)
    mask[20:24, 20:24] = True  # component 2
    cs._remove_region(mask, 1)
    assert not mask[2:6, 2:6].any()
    assert mask[20:24, 20:24].all()


def test_remove_region_ignores_unknown_label():
    mask = np.zeros((16, 16), dtype=bool)
    mask[2:5, 2:5] = True
    cs._remove_region(mask, 99)
    assert mask.sum() == 9
