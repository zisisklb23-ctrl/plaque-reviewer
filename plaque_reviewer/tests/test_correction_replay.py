"""Replay fidelity: the saved mask must equal the mask the operator saw.

Every test here corresponds to a defect that silently changed a burden figure
after Save. The reviewer is a measuring instrument; a correction that does not
replay to the same pixels is a wrong measurement, not a cosmetic glitch.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from skimage import morphology

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.app.services import correction_service as cs


def _blobs(centres, shape=(100, 100), r=4):
    """A mask of square blobs, one per centre, in raster order."""
    mask = np.zeros(shape, bool)
    for (y, x) in centres:
        mask[y - r:y + r + 1, x - r:x + r + 1] = True
    return mask


CENTRES = [(10, 10), (10, 50), (40, 20), (60, 60), (80, 30)]


def test_seed_removal_targets_the_region_the_operator_clicked():
    """A seed identifies a region by position, so re-labelling cannot move it."""
    mask = _blobs(CENTRES)
    labels = morphology.label(mask)

    # Remove the blob at (40, 20) -- label 3 -- via a seed inside it.
    server = mask.copy()
    cs._remove_region_at(server, (20, 40))   # seed is (x, y)

    assert not server[40, 20], "the clicked region survived"
    for (y, x) in CENTRES:
        if (y, x) != (40, 20):
            assert server[y, x], f"blob at {(y, x)} was removed but was not selected"
    assert morphology.label(server).max() == len(CENTRES) - 1


def test_multi_region_delete_removes_exactly_the_selected_regions():
    """The defect: sequential removal re-labels, so later ids hit other blobs.

    Recorded label ids [2, 4] used to remove blob 2 and then whatever had
    BECOME 4 after the first removal -- blob 5. Seeds remove 2 and 4.
    """
    mask = _blobs(CENTRES)
    labels = morphology.label(mask)

    targets = [(10, 50), (60, 60)]          # (y, x) of labels 2 and 4
    client = mask.copy()
    for (y, x) in targets:
        client[labels == labels[y, x]] = False

    server = mask.copy()
    for (y, x) in targets:
        cs._remove_region_at(server, (x, y))

    assert np.array_equal(client, server), (
        f"{int(np.logical_xor(client, server).sum())} px differ between the "
        f"operator's mask and the replayed mask"
    )
    for (y, x) in CENTRES:
        expected = (y, x) not in targets
        assert bool(server[y, x]) is expected, f"blob {(y, x)}: wrong survival"


def test_legacy_region_id_path_still_replays():
    """Records written before seeds existed must still open."""
    mask = _blobs(CENTRES)
    server = mask.copy()
    cs._remove_region(server, 1)
    assert not server[10, 10]
    assert morphology.label(server).max() == len(CENTRES) - 1


def test_seed_on_empty_pixel_is_a_no_op():
    """A seed that lands on background must not delete an arbitrary region."""
    mask = _blobs(CENTRES)
    server = mask.copy()
    cs._remove_region_at(server, (0, 0))
    assert np.array_equal(mask, server)


def test_seed_out_of_bounds_is_a_no_op():
    mask = _blobs(CENTRES)
    server = mask.copy()
    cs._remove_region_at(server, (10_000, 10_000))
    cs._remove_region_at(server, (-5, -5))
    assert np.array_equal(mask, server)


def test_validate_ops_rejects_select_remove_without_a_target():
    with pytest.raises(ValueError):
        cs.validate_ops([{"type": "select_remove"}])
    # Either form is acceptable.
    cs.validate_ops([{"type": "select_remove", "seed": [1, 2]}])
    cs.validate_ops([{"type": "select_remove", "region_id": 1}])
