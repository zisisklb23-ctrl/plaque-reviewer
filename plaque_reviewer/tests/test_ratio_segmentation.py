"""Guards for the 520:580 ratio detector and its tissue denominator.

Two properties matter for the numbers to mean anything:

1. The detector fires on a ThS-like object (high 520 relative to 580) and not on
   bright autofluorescence (high in both channels). Brightness alone must not
   trigger it, or wild-type would score positive.

2. The tissue mask — the burden DENOMINATOR — depends on how much tissue is in
   frame, not on how bright it is. A histogram-shape threshold fails this:
   measured on real brain FOVs, Li reported 44.1% tissue for WT but only 27.5%
   for FAD (min 0.8%), so plaque-rich fields got a shrinking denominator and
   burdens of 21-41%. The noise-floor rule gives 47.8% vs 46.7% (1.02x).
"""

import os
import sys

import numpy as np
import pytest
from skimage import draw, filters

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.config import DEFAULT_DETECTOR_PRESET, DETECTOR_PRESETS, RATIO_SEG
from plaque_reviewer.src.core.ratio_segmentation import (
    config_hash, detector_config, measure, segment_by_ratio, tissue_mask,
)

PEDESTAL = int(RATIO_SEG["PEDESTAL_COUNTS"])
SCALE = 100.0 / 1024.0
# The August detector (ratio, one median/MAD per field): the legacy single-
# evidence path and the percent mode were defined on it and are tested on it.
AUG = detector_config("thesis_aug")
H = W = 512


def _frame(base_520, base_580, seed=0):
    """Tissue-filled frame on the detector pedestal, with realistic noise."""
    rng = np.random.default_rng(seed)
    ths = np.full((H, W), PEDESTAL + base_520, dtype=np.float64)
    auto = np.full((H, W), PEDESTAL + base_580, dtype=np.float64)
    ths += rng.normal(0, 12, ths.shape)
    auto += rng.normal(0, 12, auto.shape)
    return ths, auto


def _disc(img, cy, cx, r, value):
    rr, cc = draw.disk((cy, cx), r, shape=img.shape)
    img[rr, cc] += value


def test_detects_ths_like_object():
    """High 520 relative to 580 is a plaque."""
    ths, auto = _frame(400, 1200)
    _disc(ths, 256, 256, 30, 6000)   # strongly 520-dominant
    _disc(auto, 256, 256, 30, 400)

    out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE)
    assert out is not None
    mask, tissue, _ = out
    assert mask[256, 256], "ThS-like object not detected"
    assert mask.sum() > 0


def test_ignores_object_bright_in_both_channels():
    """Autofluorescent debris is bright in 520 AND 580 — ratio unchanged.

    This is the property weighted subtraction lacked, and the reason wild-type
    scored false positives before.
    """
    ths, auto = _frame(400, 1200)
    _disc(ths, 256, 256, 30, 3000)
    _disc(auto, 256, 256, 30, 9000)   # proportionally just as bright

    out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE)
    assert out is not None
    mask, _, _ = out
    assert not mask[256, 256], "bright autofluorescence must not read as plaque"


def test_clean_tissue_yields_no_detections():
    """A wild-type-like field with no ThS object must score zero."""
    ths, auto = _frame(400, 1200, seed=3)
    out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE)
    assert out is not None
    mask, tissue, _ = out
    assert mask.sum() == 0
    assert tissue.sum() > 0, "tissue must still be found"


def test_tissue_mask_is_independent_of_plaque_brightness():
    """The denominator must not shrink when plaques get brighter.

    Regression guard for the real failure: FAD brain fields reported 0.8-8% of
    frame as tissue and produced 21-41% burden purely from a collapsed
    denominator.
    """
    ths, auto = _frame(400, 1200, seed=7)
    plain = tissue_mask(auto.astype(np.uint16))

    bright = auto.copy()
    for cy, cx in [(120, 120), (200, 300), (350, 180), (400, 400)]:
        _disc(bright, cy, cx, 35, 20000)
    with_plaques = tissue_mask(bright.astype(np.uint16))

    a, b = plain.mean(), with_plaques.mean()
    assert a > 0.5, "a tissue-filled frame should read as mostly tissue"
    assert abs(a - b) / max(a, b) < 0.10, (
        f"denominator moved {a:.3f} -> {b:.3f} when plaques were added"
    )


def test_burden_uses_tissue_denominator():
    """Burden is plaque area over tissue area, both in um^2."""
    mask = np.zeros((100, 100), dtype=bool)
    mask[:10, :10] = True                 # 100 px
    tissue = np.zeros((100, 100), dtype=bool)
    tissue[:50, :50] = True               # 2500 px

    m = measure(mask, tissue, SCALE)
    assert m["Plaque_Burden_Pct"] == pytest.approx(4.0)
    assert m["Plaque_Area_um2"] == pytest.approx(100 * SCALE ** 2)
    assert m["Tissue_Area_um2"] == pytest.approx(2500 * SCALE ** 2)
    assert m["Plaque_Count"] == 1


def test_density_is_plaques_per_mm2_of_tissue():
    """Three objects in a full 1024 px field at the cohort scale (100 x 100 um) = 300 /mm2."""
    mask = np.zeros((1024, 1024), dtype=bool)
    for y in (100, 500, 900):
        mask[y:y + 20, 100:120] = True
    tissue = np.ones_like(mask)
    m = measure(mask, tissue, SCALE)
    assert m["Tissue_Area_um2"] == pytest.approx(10_000.0)
    assert m["Plaque_Count"] == 3
    assert m["Plaque_Density_per_mm2"] == pytest.approx(300.0)
    assert measure(mask, np.zeros_like(mask), SCALE)["Plaque_Density_per_mm2"] == 0.0


def test_higher_k_never_increases_detections():
    """The cut is monotone: raising k cannot add detections.

    The old bisection calibration assumed monotonicity of a quantity that did
    not have it. This one does, so a sweep is well-posed.
    """
    ths, auto = _frame(400, 1200, seed=11)
    for cy, cx in [(150, 150), (300, 300)]:
        _disc(ths, cy, cx, 25, 5000)

    counts = []
    for k in (2, 4, 8, 16, 32):
        out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE, mad_k=k)
        counts.append(int(out[0].sum()) if out else 0)
    assert counts == sorted(counts, reverse=True), f"not monotone in k: {counts}"


def test_channel_shape_mismatch_raises():
    ths, auto = _frame(400, 1200)
    with pytest.raises(ValueError, match="shape mismatch"):
        segment_by_ratio(ths.astype(np.uint16), auto[:256].astype(np.uint16), SCALE)


# --------------------------------------------------------------------------- #
# Dual-evidence detection
# --------------------------------------------------------------------------- #
def _textured_frame(base_520, base_580, seed=21):
    """Frame with realistic tissue texture.

    A uniform synthetic background has a near-zero MAD, so any object scores an
    enormous z and both detectors trivially fire. Real tissue has structure that
    sets a meaningful scale, which is what makes the ratio-only cut miss weak
    objects. The texture here reproduces that.
    """
    rng = np.random.default_rng(seed)
    coarse = rng.normal(0, 1, (H // 16, W // 16))
    texture = np.kron(coarse, np.ones((16, 16)))
    texture = filters.gaussian(texture, sigma=8)
    texture /= max(np.abs(texture).max(), 1e-9)

    ths = np.full((H, W), float(PEDESTAL + base_520)) + texture * base_520 * 0.5
    auto = np.full((H, W), float(PEDESTAL + base_580)) + texture * base_580 * 0.5
    ths += rng.normal(0, 20, ths.shape)
    auto += rng.normal(0, 20, auto.shape)
    return ths, auto


def test_dual_evidence_requires_both_signals():
    """The conjunction is what buys specificity.

    An object that is locally bright but NOT ratio-elevated (bright in both
    channels, i.e. autofluorescence) must be rejected, even though its intensity
    contrast alone would pass. This is the property that lets the individual
    thresholds sit low enough to be sensitive.

    NOTE: the *sensitivity* advantage of dual evidence over ratio-only is an
    aggregate result on real data, not something a single synthetic object
    shows -- measured on the 40x cohort at zero baseline false positives,
    brain FOV detection went from 21.3% (ratio-only k=12) to 70.8% (dual).
    It is recorded in the project log rather than asserted here.
    """
    ths, auto = _textured_frame(800, 6000)
    # Scale BOTH channels by the same factor: bright, but ratio unchanged.
    _disc(ths, 256, 256, 30, 1600)
    _disc(auto, 256, 256, 30, 12000)

    out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE)
    assert out is not None
    assert not out[0][256, 256], (
        "an object bright in both channels is autofluorescence, not a plaque"
    )


def test_line_artifacts_are_rejected():
    """Horizontal scan lines are the dominant baseline false positive.

    Measured: wild-type artifacts median eccentricity 0.979 (56% > 0.97) versus
    real plaques 0.822 (4% > 0.97).
    """
    from plaque_reviewer.src.core.ratio_segmentation import _reject_line_artifacts

    mask = np.zeros((256, 256), dtype=bool)
    mask[100, 40:220] = True          # a thin scan line
    mask[101, 40:220] = True
    cleaned, rejected = _reject_line_artifacts(mask, RATIO_SEG)
    assert rejected == 1
    assert cleaned.sum() == 0, "scan line should be removed"


def test_line_filter_keeps_a_compact_plaque():
    """The artifact filter must not remove a round object."""
    from plaque_reviewer.src.core.ratio_segmentation import _reject_line_artifacts

    mask = np.zeros((256, 256), dtype=bool)
    rr, cc = draw.disk((128, 128), 20, shape=mask.shape)
    mask[rr, cc] = True
    cleaned, rejected = _reject_line_artifacts(mask, RATIO_SEG)
    assert rejected == 0
    assert cleaned.sum() == mask.sum()


def test_legacy_ratio_only_mode_still_available():
    """mad_k reproduces the single-evidence path for comparability."""
    ths, auto = _frame(400, 1200, seed=5)
    _disc(ths, 256, 256, 30, 6000)
    out = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE,
                           mad_k=RATIO_SEG["MAD_K"], config=AUG)
    assert out is not None
    assert out[2]["mode"] == "ratio_only"

    dual = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE)
    assert dual[2]["mode"] == "dual_evidence"


# --------------------------------------------------------------------------- #
# Options under review (Oct 2026). Defaults must stay bit-identical.
# --------------------------------------------------------------------------- #
from plaque_reviewer.src.core.ratio_segmentation import (  # noqa: E402
    evidence_maps, mask_from_evidence,
)
from skimage import measure as skmeasure  # noqa: E402


def _plaque_field(seed=21):
    """Textured tissue with one ThS-like object and one autofluorescent one."""
    ths, auto = _textured_frame(800, 2400, seed=seed)
    _disc(ths, 150, 150, 25, 6000)     # plaque: 520-dominant
    _disc(auto, 150, 150, 25, 600)
    _disc(ths, 360, 360, 25, 1600)     # autofluorescence: bright in both
    _disc(auto, 360, 360, 25, 4800)
    return ths.astype(np.uint16), auto.astype(np.uint16)


def test_split_pipeline_equals_segment_by_ratio():
    """evidence_maps + mask_from_evidence is exactly segment_by_ratio."""
    ths, auto = _plaque_field()
    for k in (0.75, 1.0, 2.0):
        mask_a, tissue_a, diag_a = segment_by_ratio(ths, auto, SCALE, ratio_k=k)
        mask_b, tissue_b, diag_b = mask_from_evidence(evidence_maps(ths, auto), SCALE, ratio_k=k)
        assert np.array_equal(mask_a, mask_b)
        assert np.array_equal(tissue_a, tissue_b)
        assert diag_a == diag_b


def test_radial_normalisation_with_one_ring_equals_global():
    ths, auto = _plaque_field()
    for form in ("ratio", "normalised_difference"):
        base = dict(AUG, RATIO_FORM=form)
        a = segment_by_ratio(ths, auto, SCALE, config=dict(base, FIELD_NORMALISATION="global"))[0]
        b = segment_by_ratio(ths, auto, SCALE,
                             config=dict(base, FIELD_NORMALISATION="radial", RADIAL_RINGS=1))[0]
        assert np.array_equal(a, b), form


def test_normalised_difference_is_bounded_and_monotonic_in_the_ratio():
    """(G520-G580)/(G520+G580) = (r-1)/(r+1): same ordering, bounded in [-1, 1]."""
    ths, auto = _plaque_field()
    r = evidence_maps(ths, auto, AUG)["ratio"]
    nd = evidence_maps(ths, auto, dict(AUG, RATIO_FORM="normalised_difference"))["ratio"]
    assert nd.min() >= -1.0 and nd.max() <= 1.0
    # Away from the 1-count floors (every pixel of this field), nd is exactly (r-1)/(r+1).
    assert np.allclose(nd, (r - 1.0) / (r + 1.0), rtol=0, atol=1e-12)


def test_normalised_difference_still_separates_plaque_from_autofluorescence():
    ths, auto = _plaque_field()
    cfg = dict(RATIO_SEG, RATIO_FORM="normalised_difference")
    mask = segment_by_ratio(ths, auto, SCALE, config=cfg)[0]
    assert mask[150, 150], "ThS-like object missed with the normalised ratio"
    assert not mask[360, 360], "autofluorescent object detected with the normalised ratio"


def test_radial_normalisation_keeps_exact_count_under_vignetting():
    """Ten plaques spread from centre to corner, with a strong radial falloff.

    The falloff multiplies both channels (as optics would), so the ratio is
    unchanged but the brightness and noise scale are not.
    """
    ths, auto = _textured_frame(800, 2400, seed=5)
    spots = [(256, 256), (256, 330), (180, 256), (330, 180), (120, 120),
             (60, 256), (256, 450), (450, 450), (60, 450), (450, 60)]
    for cy, cx in spots:
        _disc(ths, cy, cx, 18, 6000)
        _disc(auto, cy, cx, 18, 600)
    yy, xx = np.indices((H, W))
    rr = np.hypot(yy - (H - 1) / 2, xx - (W - 1) / 2) / np.hypot(H / 2, W / 2)
    falloff = 1.0 - 0.45 * rr ** 2
    ths = PEDESTAL + (ths - PEDESTAL) * falloff
    auto = PEDESTAL + (auto - PEDESTAL) * falloff
    cfg = dict(RATIO_SEG, FIELD_NORMALISATION="radial")
    mask = segment_by_ratio(ths.astype(np.uint16), auto.astype(np.uint16), SCALE, config=cfg)[0]
    assert skmeasure.label(mask).max() == len(spots)
    assert all(mask[cy, cx] for cy, cx in spots)


def test_saturation_at_580_only_counts_unless_restricted_to_520():
    """A pixel clipped at 580 but not at 520 has the autofluorescence pattern."""
    ths, auto = _frame(400, 1200)
    _disc(ths, 256, 256, 25, 2000)
    rr, cc = draw.disk((256, 256), 25, shape=auto.shape)
    auto[rr, cc] = 65535
    ths, auto = ths.astype(np.uint16), auto.astype(np.uint16)
    either = segment_by_ratio(ths, auto, SCALE)[0]
    only_520 = segment_by_ratio(ths, auto, SCALE, config=dict(RATIO_SEG, SATURATION_CHANNELS="520"))[0]
    assert either[256, 256], "default: any clipped tissue pixel is positive"
    assert not only_520[256, 256], "520-only: a 580-only clip is not a plaque"


def test_size_filter_keeps_an_object_of_exactly_the_minimum_size():
    """The published rule keeps objects of >= the minimum area on every scikit-image version.

    scikit-image 0.26 changed remove_small_objects to drop objects equal to the
    limit, which moved 4 of 107 published fields by one object; the detector
    uses its own filter so the published numbers reproduce everywhere.
    """
    from plaque_reviewer.src.core.ratio_segmentation import _drop_small_objects
    mask = np.zeros((40, 40), dtype=bool)
    mask[2:7, 2:7] = True        # 25 px: exactly the limit, kept
    mask[20:24, 20:26] = True    # 24 px: below the limit, dropped
    mask[30, 30] = mask[31, 31] = True   # diagonal neighbours are separate 1-px objects (4-connectivity)
    out = _drop_small_objects(mask, 25)
    assert out[2:7, 2:7].all()
    assert not out[20:24, 20:26].any()
    assert not out[30, 30] and not out[31, 31]
    assert out.sum() == 25


# --------------------------------------------------------------------------- #
# Percent cut mode (21 Oct 2026): one percentage above the field median.
# --------------------------------------------------------------------------- #
PERCENT_CFG = dict(AUG, CUT_MODE="percent_above_median")


def test_percent_mode_refuses_the_radial_detector():
    """Percent mode needs one median per field; on the frozen (radial) detector it must refuse."""
    ths, auto = _plaque_field()
    with pytest.raises(ValueError):
        segment_by_ratio(ths, auto, SCALE, config=dict(RATIO_SEG, CUT_MODE="percent_above_median"),
                         percent=50.0)


def test_percent_mode_equals_hand_computation():
    """Thresholds are (1 + P/100) x the tissue medians of the raw ratio and contrast."""
    from plaque_reviewer.src.core.ratio_segmentation import _drop_small_objects, _reject_line_artifacts
    from skimage import morphology

    ths, auto = _plaque_field()
    p = 50.0
    # By hand, from the raw channels, without the detector's maps.
    a = np.clip(ths.astype(float) - PEDESTAL, 0, None)
    b = np.clip(auto.astype(float) - PEDESTAL, 0, None)
    a_s = filters.gaussian(a, sigma=RATIO_SEG["SMOOTH_SIGMA_PX"])
    b_s = filters.gaussian(b, sigma=RATIO_SEG["SMOOTH_SIGMA_PX"])
    ratio = a_s / np.maximum(b_s, 1.0)
    contrast = a_s / np.maximum(filters.gaussian(a, sigma=RATIO_SEG["BACKGROUND_SIGMA_PX"]), 1.0)
    tissue = tissue_mask(auto)
    assert tissue.all()   # frame-filling: medians are over the whole frame
    rt = 1.5 * np.median(ratio)
    ct = 1.5 * np.median(contrast)

    mask, _tissue, diag = segment_by_ratio(ths, auto, SCALE, config=PERCENT_CFG, percent=p)
    assert diag["cut_mode"] == "percent_above_median" and diag["percent"] == p
    assert diag["ratio_threshold"] == pytest.approx(rt, rel=1e-12)
    assert diag["contrast_threshold"] == pytest.approx(ct, rel=1e-12)

    # Same shared post-steps as the default mode (no saturation in this field).
    expected = (ratio >= rt) & (contrast >= ct) & (a > RATIO_SEG["MIN_SIGNAL_COUNTS"])
    min_px = max(4, int(round(RATIO_SEG["MIN_OBJECT_UM2"] / SCALE ** 2)))
    expected = morphology.binary_closing(_drop_small_objects(expected, min_px), morphology.disk(2))
    expected, _ = _reject_line_artifacts(expected, RATIO_SEG)
    assert np.array_equal(mask, expected)
    # And it behaves like a plaque detector: the ThS-like disc, not the autofluorescent one.
    assert mask[150, 150] and not mask[360, 360]


def test_percent_mode_reads_the_config_value_and_needs_one():
    ths, auto = _plaque_field()
    by_arg = segment_by_ratio(ths, auto, SCALE, config=PERCENT_CFG, percent=40.0)[0]
    by_cfg = segment_by_ratio(ths, auto, SCALE, config=dict(PERCENT_CFG, PERCENT_ABOVE_MEDIAN=40.0))[0]
    assert np.array_equal(by_arg, by_cfg)
    with pytest.raises(ValueError):
        segment_by_ratio(ths, auto, SCALE, config=PERCENT_CFG)


def test_percent_mode_is_invariant_to_global_gain():
    """x2 and x0.5 on both channels' signal (above the pedestal) give the same mask."""
    ths, auto = _plaque_field()
    ref = segment_by_ratio(ths, auto, SCALE, config=PERCENT_CFG, percent=50.0)[0]
    assert ref.any()
    for g in (2.0, 0.5):
        t = (ths.astype(float) - PEDESTAL) * g + PEDESTAL
        u = (auto.astype(float) - PEDESTAL) * g + PEDESTAL
        out = segment_by_ratio(t, u, SCALE, config=PERCENT_CFG, percent=50.0)[0]
        assert np.array_equal(out, ref), g


def test_default_cut_mode_is_unchanged():
    """No CUT_MODE key (the pre-change config), or 'robust_z', give identical output."""
    ths, auto = _plaque_field()
    old_cfg = {k: v for k, v in RATIO_SEG.items() if k not in ("CUT_MODE", "PERCENT_ABOVE_MEDIAN")}
    assert RATIO_SEG["CUT_MODE"] == "robust_z"
    for k in (0.75, 1.0, 2.0):
        m0, t0, d0 = segment_by_ratio(ths, auto, SCALE, ratio_k=k, config=old_cfg)
        m1, t1, d1 = segment_by_ratio(ths, auto, SCALE, ratio_k=k)
        assert np.array_equal(m0, m1) and np.array_equal(t0, t1)
        assert d0 == d1 and "cut_mode" not in d1
    with pytest.raises(ValueError):
        segment_by_ratio(ths, auto, SCALE, percent=50.0)   # percent only in percent mode


# --------------------------------------------------------------------------- #
# Chosen detector (14 Nov 2026): the 26 Oct detector with saturation counted
# only where the 520 nm channel clips (decided 13 Nov 2026).
# --------------------------------------------------------------------------- #
def test_default_is_the_chosen_preset():
    """detector_config() and the named default are one detector: the 26 Oct 2026 detector with 520-only saturation."""
    assert DEFAULT_DETECTOR_PRESET == "chosen_2026-11-14"
    chosen = detector_config()
    assert chosen == detector_config(DEFAULT_DETECTOR_PRESET)
    assert chosen["RATIO_FORM"] == "normalised_difference"
    assert chosen["FIELD_NORMALISATION"] == "radial" and chosen["RADIAL_RINGS"] == 8
    assert chosen["RATIO_K"] == 1.5 and chosen["CONTRAST_PER_RATIO"] == 1.6
    assert set(chosen["TISSUE_SENSITIVITY_SCALE"].values()) == {1.0}
    assert chosen["SATURATION_CHANNELS"] == "520"
    # Kept parameters (smoothing, background, minimum object, pedestal).
    assert (chosen["SMOOTH_SIGMA_PX"], chosen["BACKGROUND_SIGMA_PX"]) == (1.5, 40.0)
    assert (chosen["MIN_OBJECT_UM2"], chosen["PEDESTAL_COUNTS"]) == (3.0, 32768)
    # Only the saturation rule differs from the shared defaults.
    rest = {k: v for k, v in chosen.items() if k not in ("TISSUE_SENSITIVITY_SCALE", "SATURATION_CHANNELS")}
    assert rest == {k: v for k, v in RATIO_SEG.items() if k != "SATURATION_CHANNELS"}
    ths, auto = _plaque_field()
    a = segment_by_ratio(ths, auto, SCALE, config=chosen)
    b = segment_by_ratio(ths, auto, SCALE, config=detector_config("chosen_2026-11-14"))
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]


def test_frozen_26_oct_preset_is_kept_unchanged():
    """frozen_2026-10-26 still exists, still counts saturation in either channel, still
    equals RATIO_SEG, and keeps the config hash written into every 26 Oct cohort_burden.csv row."""
    frozen = detector_config("frozen_2026-10-26")
    assert frozen["SATURATION_CHANNELS"] == "either"
    assert (frozen["SATURATION_CHANNELS"], frozen["MIN_OBJECT_UM2"]) == ("either", 3.0)
    assert {k: v for k, v in frozen.items() if k != "TISSUE_SENSITIVITY_SCALE"} == RATIO_SEG
    assert config_hash(frozen) == "cad77f9af00c"
    chosen = detector_config("chosen_2026-11-14")
    assert {k for k in chosen if chosen[k] != frozen[k]} == {"SATURATION_CHANNELS"}
    assert config_hash(chosen) != config_hash(frozen)
    ths, auto = _plaque_field()
    a = segment_by_ratio(ths, auto, SCALE)
    b = segment_by_ratio(ths, auto, SCALE, config=frozen)
    assert np.array_equal(a[0], b[0]) and a[2] == b[2]   # segment_by_ratio's bare default is RATIO_SEG


def test_august_preset_is_the_previous_detector():
    aug = detector_config("thesis_aug")
    assert (aug["RATIO_FORM"], aug["FIELD_NORMALISATION"], aug["RATIO_K"]) == ("ratio", "global", 1.0)
    assert aug["TISSUE_SENSITIVITY_SCALE"] == {"Brain": 0.75, "L-Eye": 1.0, "R-Eye": 1.0}
    assert config_hash(aug) != config_hash(detector_config())
    with pytest.raises(ValueError):
        detector_config("balanced")   # the retired cut-only presets are gone, not silently defaulted
    assert set(DETECTOR_PRESETS) == {"chosen_2026-11-14", "frozen_2026-10-26", "thesis_aug"}
