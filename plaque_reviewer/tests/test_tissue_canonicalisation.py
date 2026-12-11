"""Pins the canonical tissue mapping (code audit, fix A).

Before this fix the standard-format parser took the filename's tissue field
verbatim while the raw-shortcode parser normalised it, so one physical eye
entered the pipeline as both "Reye" and "R-Eye". Measured on the archived 20x
cohort: 16 Reye + 16 Leye files sat alongside their R-Eye/L-Eye twins.

Consequences that these tests guard against returning:
  * phantom LME levels Tissue[T.Leye]/Tissue[T.Reye] that exist for one mouse
    only, absorbing that mouse's variance;
  * the crawler de-duplication key failing to collide, double-counting FOVs;
  * the per-tissue calibration-weight lookup missing, silently applying a
    default weight to one copy and the calibrated weight to the other.

This must hold for INGESTION of new files, not merely display, because the
incoming 40x cohort is written by the same naming conventions.
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.config import TISSUE_UNKNOWN, TISSUE_VALID
from plaque_reviewer.src.utils.naming import (
    canonical_tissue,
    is_canonical_tissue,
    parse_filename,
)


@pytest.mark.parametrize("raw,expected", [
    # Variants observed on disk in _ARCHIVE/ and 30-06-26/
    ("Brain", "Brain"),
    ("L-Eye", "L-Eye"),
    ("R-Eye", "R-Eye"),
    ("Leye", "L-Eye"),
    ("Reye", "R-Eye"),
    # Case and separator robustness for incoming files
    ("brain", "Brain"),
    ("BRAIN", "Brain"),
    ("leye", "L-Eye"),
    ("LEYE", "L-Eye"),
    ("l-eye", "L-Eye"),
    ("left_eye", "L-Eye"),
    ("LeftEye", "L-Eye"),
    ("right_eye", "R-Eye"),
    ("RightEye", "R-Eye"),
    ("r-eye", "R-Eye"),
    # Tokens used as calibration-weight keys elsewhere in the project
    ("EyeL", "L-Eye"),
    ("EyeR", "R-Eye"),
    # Whitespace tolerance
    ("  R-Eye  ", "R-Eye"),
    ("L Eye", "L-Eye"),
])
def test_canonical_mapping(raw, expected):
    assert canonical_tissue(raw) == expected


@pytest.mark.parametrize("ambiguous", ["Eye", "eye", "EYE"])
def test_bare_eye_is_ambiguous_and_not_guessed(ambiguous):
    """A bare "Eye" does not identify a side, so it must not be assigned one."""
    assert canonical_tissue(ambiguous) == TISSUE_UNKNOWN


@pytest.mark.parametrize("junk", ["Liver", "Cortex", "", "   ", None, "S1", "520"])
def test_unrecognised_tokens_resolve_to_unknown_not_brain(junk):
    """Regression guard: the raw parser used to coerce anything to "Brain".

    That silently mislabelled an unrecognised eye FOV as brain tissue. An
    unrecognised token must be visible as Unknown, never absorbed into a real
    tissue class.
    """
    assert canonical_tissue(junk) == TISSUE_UNKNOWN


def test_canonical_outputs_are_all_valid():
    for raw in ["Brain", "Leye", "Reye", "L-Eye", "R-Eye", "EyeL"]:
        assert is_canonical_tissue(canonical_tissue(raw))
    assert not is_canonical_tissue(TISSUE_UNKNOWN)


def test_both_parser_branches_agree_on_the_same_physical_tissue():
    """The two filename conventions must yield identical Tissue for one FOV.

    This is the exact defect: standard-format
    ``cohort_30-06-26_FAD3_M_8mo_Reye_S1_FOV1_Autofluorescence.tif`` and raw
    shortcode ``FAD3Reye580S1FOV1.tif`` are the same physical acquisition.
    """
    standard = parse_filename("cohort_30-06-26_FAD3_M_8mo_Reye_S1_FOV1_Autofluorescence.tif")
    raw = parse_filename("FAD3Reye580S1FOV1.tif")

    assert standard["Tissue"] == raw["Tissue"] == "R-Eye"
    assert standard["MouseID"] == raw["MouseID"] == "FAD3"
    assert standard["Slice"] == raw["Slice"] == "S1"
    assert standard["FOV"] == raw["FOV"] == "FOV1"

    left_standard = parse_filename("cohort_30-06-26_FAD3_M_8mo_Leye_S2_FOV1_ThS.tif")
    left_raw = parse_filename("FAD3Leye520S2FOV1.tif")
    assert left_standard["Tissue"] == left_raw["Tissue"] == "L-Eye"


def test_crawler_dedup_key_collides_for_duplicate_acquisitions():
    """Fix A must make the de-dup key collide for the same physical FOV.

    The crawler keys on (cohort-from-PATH, MouseID, Tissue, Slice, FOV). While
    the two parsers disagreed on Tissue the key never collided, so both copies
    entered the master CSV as independent observations.

    Cohort is deliberately excluded from the filename-derived part of the key:
    a shortcode name encodes no cohort, and the crawler supplies it from the
    mounted data directory instead (see DataCrawler._build_index). Two names for
    the SAME acquisition in the SAME directory must therefore still collide.
    """
    def key(name):
        m = parse_filename(name)
        return (m["MouseID"], m["Tissue"], m["Slice"], m["FOV"], m["Channel"])

    assert key("cohort_30-06-26_FAD3_M_8mo_Reye_S1_FOV1_Autofluorescence.tif") == \
           key("FAD3Reye580S1FOV1.tif")
