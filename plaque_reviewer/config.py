"""
Plaque Reviewer - centralised configuration
======================================================================
Stores hardware parameters, pixel-to-micron ratios, dynamic autofluorescence
subtraction weights, local threshold sizes, and minimum plaque region shape filters.
"""

import os

# ---------------------------------------------------------------------------
# Canonical tissue labels (code audit, fix A)
# ---------------------------------------------------------------------------
# The ONLY permitted Tissue values downstream are TISSUE_VALID. Every parser
# routes its raw token through TISSUE_CANONICAL so that one physical tissue
# yields exactly one label.
#
# Why this matters: the standard-format parser previously took the filename
# field verbatim while the raw-shortcode parser normalised it, so the same
# physical eye entered the pipeline as both "Reye" and "R-Eye". That
# simultaneously (a) invented phantom LME levels, (b) defeated the crawler's
# de-duplication key so FOVs were double-counted, and (c) missed the
# per-tissue calibration-weight lookup, silently applying a default weight.
#
# Lookup is on the token lower-cased with spaces removed. Ambiguous tokens are
# deliberately ABSENT: a bare "Eye" does not identify a side, so it must not be
# guessed. Unmapped tokens resolve to TISSUE_UNKNOWN, never to a real tissue.
TISSUE_CANONICAL = {
    "brain": "Brain",

    "l-eye": "L-Eye",
    "leye": "L-Eye",
    "left_eye": "L-Eye",
    "lefteye": "L-Eye",
    "eyel": "L-Eye",

    "r-eye": "R-Eye",
    "reye": "R-Eye",
    "right_eye": "R-Eye",
    "righteye": "R-Eye",
    "eyer": "R-Eye",
}

# Canonical labels permitted downstream. Anything else is a parsing failure.
TISSUE_VALID = ("Brain", "L-Eye", "R-Eye")

# Sentinel for an unrecognised tissue token. Chosen over raising so that one
# malformed file cannot abort ingestion of a whole cohort; the pipeline is
# expected to assert that no Unknown survives before quantification.
TISSUE_UNKNOWN = "Unknown"

# ---------------------------------------------------------------------------
# Ratio segmentation (40x cohort, Jul 2026)
# ---------------------------------------------------------------------------
# Thioflavin-S emits into BOTH the 520 and 580 channels, and so does tissue
# autofluorescence — but with a different 520:580 intensity ratio. Weighted
# subtraction (520 - w*580) therefore removes plaque signal along with the
# background: measured on the 40x cohort it detects 0 plaques in FAD as well as
# WT, i.e. no discrimination at all. The ratio preserves the discriminator.
#
# The cut is expressed in robust deviations (+k sigma, sigma = 1.4826 x MAD)
# above each field's own median tissue score, so it adapts to per-field gain
# rather than assuming a global intensity. WT carries no amyloid: any WT
# detection is by definition a false positive.
RATIO_SEG = {
    # Detector DC pedestal in raw counts. Every frame in the 40x delivery sits
    # on a half-scale offset (observed minima ~32670-32760); it must be removed
    # before any ratio is taken or the ratio is compressed toward 1.
    "PEDESTAL_COUNTS": 32768.0,

    # Gaussian pre-smoothing (px) applied to both channels before the ratio, to
    # stop shot noise in the near-zero denominator from producing wild ratios.
    "SMOOTH_SIGMA_PX": 1.5,

    # --- Dual-evidence detection ------------------------------------------
    # A plaque is BOTH (a) locally brighter than its surroundings in 520 and
    # (b) ratio-elevated against the field's tissue. Autofluorescent structure
    # is bright in both channels so it fails (b); noise fails (a). Requiring
    # both lets each threshold sit far lower than either could alone, which is
    # where the sensitivity comes from.
    #
    # Ratio-only detection missed real plaques: one transgenic brain plaque was
    # 2.1x brighter than local background but only 4.3 MAD above the median
    # ratio, so a ratio-only cut strict enough to keep WT clean (k=12) rejected
    # it. Measured detection rate in BRAIN, at zero WT false positives:
    #     ratio-only k=12          -> 21.3% of FAD FOVs
    #     dual (contrast 5, ratio 3) -> 70.8% of FAD FOVs
    #
    # Operating point, FROZEN 2026-10-26: the
    # ratio cut is +1.5 sigma in brain and both eyes, sigma = 1.4826 x MAD of
    # the field's tissue, with no per-tissue scale. It was chosen after viewing
    # every option x cut of tools/sensitivity_sweep.py, which is reported as a
    # sensitivity analysis. The August setting (cut 1.0, brain x 0.75, chosen
    # for hand review) stays reproducible as DETECTOR_PRESETS["thesis_aug"].
    "RATIO_K": 1.5,      # robust deviations of the 520/580 score (+k sigma)
    "BACKGROUND_SIGMA_PX": 40.0,  # scale of the local background estimate (kept)

    # A single operating point is defined by ONE number, the ratio cut; the
    # contrast cut is derived from it. This matters because the reviewer and the
    # batch runner must sit at exactly the same point — a GUI slider that moved
    # only the ratio cut while the batch moved both produced different masks for
    # the same FOV (3/8 agreement). With one degree of freedom they cannot drift.
    #
    # The multiplier is the slope through the three presets that were tuned on
    # real data (ratio 2 -> contrast ~3, 3 -> ~5, 5 -> ~8).
    "CONTRAST_PER_RATIO": 1.6,   # kept with the 26 Oct 2026 operating point

    # No per-tissue scale on the cut: brain and both eyes run at RATIO_K as it
    # is (26 Oct 2026). tissue_ratio_k() still honours a TISSUE_SENSITIVITY_SCALE
    # when a preset carries one, which only "thesis_aug" does.

    # Reject horizontal scan-line artifacts, which are the dominant baseline
    # false positive. Measured over detected objects: wild-type artifacts have
    # median eccentricity 0.979 with 56% above 0.97, whereas real plaques sit at
    # 0.822 with only 4% above. Set deliberately permissive (0.98) so that an
    # irregular real plaque is kept even at the cost of some artifacts —
    # a false positive is removable in the reviewer, a false negative is not.
    "MAX_ECCENTRICITY": 0.98,
    "ECCENTRICITY_MIN_AREA_PX": 20,   # too small to have a meaningful shape

    # Legacy ratio-only cut (segment_by_ratio(mad_k=...)), kept so the earliest
    # single-evidence behaviour stays reproducible; its test reads this value.
    "MAD_K": 12.0,

    # Minimum connected-object area (kept). Far below the 20x bound in
    # LEGACY_20X (15 um2): at 40x a plaque core spans ~1573 px and small true
    # cores would otherwise be discarded.
    "MIN_OBJECT_UM2": 3.0,

    # Saturated pixels carry no ratio information (both channels clip to 65535),
    # but a saturated core inside tissue is ThS-positive by construction.
    "SATURATION_COUNTS": 65535,

    # Positivity gate: minimum pedestal-corrected 520 signal, in raw counts, for
    # a pixel to be eligible at all. Zero means "must be strictly above the
    # detector pedestal" — a pixel that collected no photons is not a plaque.
    #
    # This closes the threshold-underflow failure mode (found 2026-07-15 in the
    # retired Phansalkar detector) in the ratio detector. Both z-scores
    # are standardised by their field's own MAD; on a frame with true empty
    # background that MAD is near zero, so smoothing bleed off a bright
    # neighbour scores as z=38+ and pure background enters the mask. Measured at
    # the k=1.0 default before the gate: 2662 pedestal-valued pixels segmented.
    # The real cohort is unaffected (darkest pixel is +1763 counts).
    "MIN_SIGNAL_COUNTS": 0.0,

    # WT is amyloid-free, so the calibration target is zero detections. Kept
    # explicit so a future decision to tolerate a small false-positive rate is
    # a recorded parameter change rather than a silent edit.
    "WT_TARGET_OBJECTS": 0,

    # --- Tissue mask (the burden DENOMINATOR) ------------------------------
    # Tissue is everything meaningfully above the detector noise floor in the
    # 580 channel, not "the bright part of the image". Histogram-shape methods
    # (Li, Otsu, Triangle) are pulled upward by bright plaques, so a plaque-rich
    # FAD field reports LESS tissue than a clean WT field and its burden is
    # inflated by a shrinking denominator. Measured on brain FOVs:
    #     Li        WT 44.1% vs FAD 27.5% of frame (1.60x, FAD min 0.8%)
    #     otsu+fill WT 40.1% vs FAD 24.3%          (1.65x, FAD min 0.4%)
    #     noise floor WT 47.8% vs FAD 46.7%        (1.02x, FAD min 24.7%)
    # Only the noise-floor rule gives a denominator independent of genotype.
    #
    # That noise-floor rule assumes the frame CONTAINS empty background to
    # estimate from. When a section fills the frame edge to edge there is none,
    # and the darkest quartile is simply the dimmer half of real tissue: the cut
    # then lands near the image median and discards half the section. Measured
    # on the Jul 2026 delivery, where every FOV is full tissue, the mask kept
    # only 24.7-69.7% of the frame — a 2.8x denominator swing across fields that
    # are all 100% tissue.
    #
    # Whether background exists is decided physically, not by histogram shape:
    # empty detector background sits AT the DC pedestal. Measured separation is
    # absolute — the phantom (which has a real dark ground by construction) has
    # 42% of pixels at the pedestal, while all 78 cohort frames have 0.0000%
    # within 1000 counts of it, their darkest pixel being +1763. So a frame with
    # no pixels near the pedestal is all tissue, and the mask is the full frame.
    "TISSUE_BACKGROUND_TOLERANCE_COUNTS": 500.0,  # "at the pedestal" band
    "TISSUE_BACKGROUND_MIN_FRAC": 0.005,          # below this, no background exists
    "TISSUE_FLOOR_SIGMA": 3.0,        # cut = median(background) + k*sigma
    "TISSUE_BACKGROUND_PCTILE": 25.0, # darkest quartile defines background
    "TISSUE_SMOOTH_SIGMA_PX": 2.0,
    "TISSUE_CLOSING_RADIUS_PX": 5,    # bridge gaps inside a section
    "TISSUE_MIN_OBJECT_PX": 2000,     # drop debris specks

    # Detector form, FROZEN 2026-10-26 (option "normdiff+radial"
    # of tools/sensitivity_sweep.py). Compared there against the alternatives.
    #
    # RATIO_FORM: "ratio" scores G520 / G580. "normalised_difference" scores
    # (G520 - G580) / (G520 + G580): a monotonic function of
    # the ratio, bounded in [-1, 1], so the median is the same pixel but the MAD,
    # and therefore a z-cut, moves slightly.
    "RATIO_FORM": "normalised_difference",
    # FIELD_NORMALISATION: "global" standardises each field by one median/MAD.
    # "radial" computes them in RADIAL_RINGS equal-pixel rings about the frame
    # centre and interpolates in radius, so the effective cut varies smoothly
    # with distance from the centre (a field correction).
    "FIELD_NORMALISATION": "radial",
    "RADIAL_RINGS": 8,
    # SATURATION_CHANNELS: "either" counts a tissue pixel clipped in either
    # channel as positive; "520" only when the ThS channel clips
    # (clipping at 580 alone is the autofluorescence pattern). The chosen
    # detector since 14 Nov 2026 uses "520" (preset chosen_2026-11-14); this
    # shared default stays "either" so frozen_2026-10-26 and thesis_aug keep
    # their meaning.
    "SATURATION_CHANNELS": "either",
    # CUT_MODE: how the two cut tests are expressed (added 21 Oct 2026: a cut
    # defined directly as a percentage). "robust_z" is the published detector:
    # ratio_z > k and contrast_z > CONTRAST_PER_RATIO * k. "percent_above_median"
    # passes a pixel when its ratio AND its local contrast are both at least
    # PERCENT_ABOVE_MEDIAN % above the field's tissue median of each.
    "CUT_MODE": "robust_z",
    # Used only in percent mode. Not calibrated, so deliberately no number here:
    # the caller passes the percent, or this must be set before use.
    "PERCENT_ABOVE_MEDIAN": None,
}

# ---------------------------------------------------------------------------
# Detector presets
# ---------------------------------------------------------------------------
# Each preset DEFINES a detector absolutely (form, normalisation, cut, tissue
# scale), so its meaning cannot change when RATIO_SEG's defaults do. A preset
# is applied on top of RATIO_SEG by ratio_segmentation.detector_config(); the
# keys not listed here (pedestal, smoothing, background, minimum object,
# ...) are shared and unchanged since August. The saturation rule is
# listed in every preset since 14 Nov 2026.
#
#   frozen_2026-10-26  the detector frozen on 26 Oct 2026, the primary analysis from
#                      26 Oct to 14 Nov 2026; identical to RATIO_SEG and to the
#                      sweep's "normdiff+radial" option at +1.5 sigma.
#   chosen_2026-11-14  the thesis's primary analysis since 14 Nov 2026:
#                      frozen_2026-10-26 with saturation counted only where
#                      the 520 nm (ThS) channel clips. Decided 13 Nov 2026:
#                      almost all saturation in the cohort is at 580 nm (520
#                      clips in only six transgenic brain fields), so "either
#                      channel" in practice means "580", and 580 clipping is
#                      not evidence of Thioflavin-S. Everything else as frozen.
#                      Sweep option "normdiff+radial+sat520".
#   frozen_2026-10-26 is kept unchanged: the record, the 26 Oct controls and
#                      every correction saved on it point to it. It now names
#                      its saturation rule explicitly, so its meaning (and its
#                      config hash) cannot move if RATIO_SEG's default does.
#   thesis_aug         the August 2026 detector (520/580 ratio, one median/MAD
#                      per field, cut 1.0, brain at 0.75 x the cut), chosen for
#                      hand review. Reproduces the archived August run and is the
#                      detector every saved manual correction was made on.
DETECTOR_PRESETS = {
    "frozen_2026-10-26": {
        "RATIO_FORM": "normalised_difference",
        "FIELD_NORMALISATION": "radial",
        "RADIAL_RINGS": 8,
        "RATIO_K": 1.5,
        "TISSUE_SENSITIVITY_SCALE": {"Brain": 1.0, "L-Eye": 1.0, "R-Eye": 1.0},
        "SATURATION_CHANNELS": "either",
        "SWEEP_VARIANT": "normdiff+radial",
    },
    "chosen_2026-11-14": {
        "RATIO_FORM": "normalised_difference",
        "FIELD_NORMALISATION": "radial",
        "RADIAL_RINGS": 8,
        "RATIO_K": 1.5,
        "TISSUE_SENSITIVITY_SCALE": {"Brain": 1.0, "L-Eye": 1.0, "R-Eye": 1.0},
        "SATURATION_CHANNELS": "520",   # decided 13 Nov 2026 (see above)
        "SWEEP_VARIANT": "normdiff+radial+sat520",
    },
    "thesis_aug": {
        "RATIO_FORM": "ratio",
        "FIELD_NORMALISATION": "global",
        "RADIAL_RINGS": 8,
        "RATIO_K": 1.0,
        "TISSUE_SENSITIVITY_SCALE": {"Brain": 0.75, "L-Eye": 1.0, "R-Eye": 1.0},
        "SWEEP_VARIANT": "thesis_aug",
    },
}
# The batch runner's default, the Review page's detector and the Cohort page's
# opening point all come from this one name. Switched from "frozen_2026-10-26"
# to the 520-only saturation rule on 14 Nov 2026 (decision of 13 Nov).
DEFAULT_DETECTOR_PRESET = "chosen_2026-11-14"
# Every correction record saved before the freeze was made on this detector;
# correction_service replays a record without a "detector" field on it.
PRE_FREEZE_DETECTOR_PRESET = "thesis_aug"

# ---------------------------------------------------------------------------
# Acquisition-quality exclusions
# ---------------------------------------------------------------------------
# FOVs withheld from analysis on IMAGE QUALITY grounds, decided at review time
# by the operator looking at the acquisition — not on the basis of the number
# they produced. That distinction is the whole point of recording them here:
# an exclusion list assembled after seeing results is a way of choosing an
# answer, so the reason must be about the image and must be fixed before the
# statistics are run.
#
# These are excluded rather than reviewed-and-kept because a poor acquisition
# yields a low burden that is indistinguishable from genuine low pathology,
# which would bias the group mean downward without being visible in the data.
#
# Keyed by ThS filename. Every entry needs a reason a reader can check.
EXCLUDED_FOVS = {
    # "<520 file name>.tif": "<reason about the image, recorded before the statistics are run>",
}

# The lab's own animal record: the source of truth for sex, age and fixative,
# none of which appear in the microscope's shortcode filenames. Resolved
# relative to the repo root so it does not depend on the working directory.
MOUSE_INVENTORY_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "mice_inventory.csv"
)

# Pixel scale for the 40x cohort. Used as the fallback when a .json sidecar is
# absent; applying the 20x DEFAULT_SCALE_UM_PX instead would inflate every area
# by 26x, so rows using this fallback are flagged in the CSV.
#
# CONFIRMED 2026-08-11 (independent calibration measurement), no longer provisional:
#   - all 154 sidecars in the delivery agree exactly: fov_volts 1.0,
#     fov_um 100.0, pixels 1024, objective "40x Neofluar" — no mixed settings.
#   - his calibration: 1.7333 px/um at 3 V and 512 px  ->  295.4 um field.
#     Scan amplitude is linear in drive voltage, so 1 V -> 98.5 um, against the
#     sidecar's stated 100.0 um. Agreement 1.5% in length, 3.2% in area.
#
# Residual uncertainty is therefore ~3% on absolute areas (possibly overstated),
# and zero on any FOV-to-FOV or genotype comparison, which shares the scale.
COHORT_40X_SCALE_UM_PX = 100.0 / 1024.0  # ~0.0977 µm/px

# Image Processing Parameters
IMAGING = {
    # Baseline calibration settings
    "CALIBRATION": {
        "TARGET_BURDEN": 0.00001, # 0.001%
        "METHOD": "bisection", # Optimized from linear sweep
        "MAX_ITERATIONS": 20
    },

    "THICKNESS_STEP_UM": 10,

    # Phansalkar local adaptive threshold — optimized for Multiphoton noise
    # Original Phansalkar 2011: k=0.25, window=15, p=2, q=10
    "PHANSALKAR": {
        "WINDOW_SIZE": 15,
        "K": 0.25,
        "R": 0.5,
        "P": 2,
        "Q": 10,
    },
    
    "NIBLACK": {
        "WINDOW_SIZE": 15,
        "K": 2.0,
    },

    "SAUVOLA": {
        "WINDOW_SIZE": 15,
    },

    # Spectral Unmixing Phasor references (if phasorpy is used)
    # Calibrated from pure ThS vs pure autofluorescence
    "PHASOR_REFS": {
        "g_ref": [0.85, 0.15],
        "s_ref": [0.15, 0.85],
    },

    # Shape bounds — tightened to aggressively reject non-plaque artifacts
    # Plaques are typically solid and circular
    "SHAPE_BOUNDS": {
        "MIN_SOLIDITY": 0.75,
        "MAX_ECCENTRICITY": 0.95,
        "MIN_CIRCULARITY": 0.15,
    },
    
    # Zero-centering strategy
    "ZERO_CENTERING": {
        "PERCENTILE": 10, # Estimate noise floor from 10th percentile
    }
}

# ---------------------------------------------------------------------------
# Legacy 20x values: NOT used by the thesis detector
# ---------------------------------------------------------------------------
# Kept only for the retired 20x Phansalkar path (src/core/morphology.filter_plaques
# and older diagnostics) and the
# reviewer's view-only train-model feature, so those keep their behaviour. The
# 40x cohort uses COHORT_40X_SCALE_UM_PX and RATIO_SEG["MIN_OBJECT_UM2"]; a 40x
# field must never fall back to the 20x scale (a 26x area error).
LEGACY_20X = {
    "DEFAULT_SCALE_UM_PX": 510.0 / 1024.0,  # 20x Nikon, 510 um field, ~0.498 um/px
    # Minimum plaque area in um2: 15 um2 ~ a 4.4 um disc at 20x
    "MIN_SIZE_UM2": 15.0,
    # Plaque size bins for the 20x path
    "SIZE_BINS": [
        ("Small", 15.0, 50.0),
        ("Medium", 50.0, 150.0),
        ("Large", 150.0, 400.0),
        ("ExtraLarge", 400.0, float('inf'))
    ],
}

# Published object sizes the thesis compares its detected objects with (descriptive only; no detection
# setting uses them). Added 17 Nov 2026 with the supervisor's reading of the size distribution.
SIZE_REFERENCES = {
    # Liu et al. 2017, J Alzheimers Dis 56:743 (doi 10.3233/JAD-161027): 95% of autofluorescent particles in
    # plaque-free regions of Thioflavin-S-stained mouse brain were smaller than 35 um2, so particles above
    # 35 um2 were kept as plaques in their automated (thresholding) analysis.
    "LIU2017_PARTICLE_FLOOR_UM2": 35.0,
    # Lee et al. 2020, Front Neurosci 14:758 (doi 10.3389/fnins.2020.00758): extracellular Abeta deposits in
    # human post-mortem retina (antibody, confocal) had diameters below 5 um.
    "LEE2020_RETINAL_DEPOSIT_MAX_DIAM_UM": 5.0,
}

# Exploratory pre-smoothing ablation (tools/smoothing_ablation.py, 3 Dec 2026; the daily supervisor's
# question of 2 Dec). Separate from RATIO_SEG and DETECTOR_PRESETS on purpose: nothing here changes the
# chosen detector, its config hash (b483bab9fda2) or any thesis number. Every variant is the chosen preset
# with one change, made on a copy of its config inside the tool.
SMOOTHING_ABLATION = {
    "OUTPUT_SUBDIR": "smoothing_ablation_2026-12-03",
    # Part B refuses to run until exactly one file matches this and it is committed.
    "PREREGISTRATION_GLOB": "deliverables/*_feedback_2026-12-03_smoothing/PREREGISTRATION.md",
    # Pre-smoothing sigma (px) of the single-change variants; V0 keeps the preset's own value (1.5).
    "VARIANT_SIGMAS_PX": {"V1": 0.0, "V2": 0.5, "V3": 1.0},

    # --- Part A: synthetic images (geometry of tools/phantom_size_sweep: 512 px frame, 10 discs) ---
    "N_SEEDS": 20,                       # noise realisations per size and condition (evaluation)
    "SEED_BASE": 1000,                   # evaluation seeds: SEED_BASE .. SEED_BASE + N_SEEDS - 1
    "CALIBRATION_SEED_BASE": 5000,       # V4c rim calibration uses separate seeds, never the evaluation ones
    "N_CALIBRATION_SEEDS": 20,
    "SELECTION_RADII_PX": [10, 13, 16, 22, 32],   # 3.0 .. 30.7 um2, the range of the selection rule
    "SUBMIN_RADII_PX": [6, 8, 9],        # 1.1, 2.0, 2.5 um2: below the 3 um2 minimum object
    # Plaque intensity of the primary synthetic condition and of the dim-plaque condition: quantiles, over
    # chosen-detector objects in 5xFAD fields, of each object's median over its own field's background median
    # (per channel), applied to the synthetic background level.
    "PLAQUE_LEVEL_QUANTILE": 0.5,
    "PLAQUE_LEVEL_QUANTILE_DIM": 0.25,
    # Edge-blur width (Gaussian sigma, px) of the primary condition and of the sensitivity conditions, as
    # [profile half-length L in px, quantile over plaques] of the per-plaque median erf width (fit below).
    # The fitted width depends on L (plaques have a halo), so both windows are used. A hard-edged condition
    # (width 0, realistic noise and texture) bridges to Table S6.
    "EDGE_PRIMARY": [8.0, 0.5],
    "EDGE_SENSITIVITY": [[8.0, 0.25], [12.0, 0.5]],
    # Tissue texture (structure that is not noise). Estimated from the vertical autocovariance at lags >= 1
    # of the relative background signal x / G(x) - 1, G a Gaussian at the detector's local-background
    # scale: rows are acquired at different times, so noise adds nothing at those lags. Model: Gaussian
    # random field with covariance s^2 exp(-k^2 / (4 l^2)); 520/580 correlation from the lag-1 covariances.
    "TEXTURE_MAX_LAG": 8,

    # --- Noise calibration on the real fields ---
    "NOISE_LOCAL_MEAN_SIGMA_PX": 2.0,    # local mean that a pixel's second difference is binned by
    "NOISE_BIN_LO": 50.0,                # log-spaced bins of local mean, offset-corrected counts
    "NOISE_BIN_HI": 40000.0,
    "NOISE_N_BINS": 24,
    "NOISE_MIN_PX_PER_BIN": 50,
    "NOISE_BG_EXCLUSION_PX": 10,         # background = tissue more than this far from a detected object
    "NOISE_PLAQUE_EROSION_PX": 3,        # plaque = detected object eroded by this, away from its edge
    "NOISE_SATURATION_GUARD_PX": 3,      # pixels this close to a saturated pixel are not used
    "NOISE_ACF_MAX_LAG": 3,              # along-line noise correlation measured to this lag
    "NOISE_POOLED_FRAME_AVERAGING": [1, 8],   # sidecar values pooled into one model if their fits agree
    # Pooling check: median variance/mean over bins may differ by at most this fraction between those
    # settings (the gain/offset pair trades off in a small group, so the ratio is the stabler comparison).
    "NOISE_POOL_MAX_REL_DIFF": 0.10,

    # --- Edge-blur estimate from 5xFAD brain plaques (raw 520 nm, no smoothing) ---
    "EDGE_TISSUE": "Brain",
    "EDGE_MIN_AREA_UM2": 20.0,
    "EDGE_MAX_ECCENTRICITY": 0.9,
    "EDGE_ISOLATION_PX": 12,             # no other detected object within this distance
    "EDGE_BORDER_MARGIN_PX": 12,
    "EDGE_PROFILE_HALF_PX": [8.0, 12.0], # profile from -L to +L px along the outward normal, both windows
    "EDGE_PROFILE_STEP_PX": 0.5,
    "EDGE_BOUNDARY_STRIDE": 3,           # every third boundary pixel
    "EDGE_NORMAL_SMOOTH_PX": 2.0,        # smoothing of the signed distance whose gradient gives the normal
    "EDGE_MIN_R2": 0.8,
    "EDGE_MIN_PROFILES": 10,             # accepted profiles needed for a plaque to count

    # --- V4 family: existence from V0, area from a mask that is not spread ---
    "V4B_LEVEL_FRACTION": 0.5,           # half maximum
    "V4B_RING_INNER_PX": 2,              # local background ring, distance from the V0 object
    "V4B_RING_OUTER_PX": 6,
    # V4c rim r* = median, over every disc V0 finds in the calibration images (primary condition, the
    # selection sizes, CALIBRATION seeds), of the V0 object's equivalent radius minus the true radius:
    # the outward spread of the V0 boundary. No grid search, no tuning on real data.
    "V4C_RIM_STAT": "median",

    # --- Part B: change in object area by V0 object size (um2); lower edges ---
    "SIZE_CLASS_EDGES_UM2": [3.0, 5.0, 10.0, 20.0, 50.0],
}

# Ring statistics of both scores (tools/radial_profile_scores.py, 8 Dec 2026): does the reason for the
# distance-dependent median/MAD (FIELD_NORMALISATION "radial") hold for the normalised score as well as
# for the 520/580 ratio? Read-only: changes no detector, config hash or existing output file.
RADIAL_PROFILE_SCORES = {
    "OUTPUT_SUBDIR": "sensitivity_sweep",
    "OUTPUT_FILE": "radial_profile_scores.csv",          # new file; radial_profile.csv is left alone
    "REFERENCE_FILE": "radial_profile.csv",              # plain-ratio rows must reproduce it
    # score label -> detector preset whose evidence map ("ratio") is profiled. Ring count, pedestal and
    # smoothing must agree between the presets (checked by the tool).
    "SCORES": {"ratio": "thesis_aug", "normdiff": DEFAULT_DETECTOR_PRESET},
    "MAD_TO_SD": 1.4826,                                 # robust SD = 1.4826 x MAD, as in ratio_segmentation
    "N_JOBS": 8,
}

# Statistical Modeling Defaults
STATISTICS = {
    "LME_FORMULA": "Plaque_Burden_Pct ~ Genotype + Tissue + Fixative",
    "LME_GROUPS": "Mouse_ID",
}

# Plaque Reviewer (interactive correction GUI) parameters.
# Kept here so the reviewer inherits centralized parameter control
# rather than hardcoding bounds in the frontend.
REVIEWER = {
    # Interactive SENSITIVITY bounds, mapped to the ratio cut (RATIO_SEG).
    # Lower = more detections. Values outside are refused, not silently clamped.
    #
    # The floor is 0.2 rather than 1.0 because the working range moved down: the
    # operator reviews at 1.0-1.5, and needs room to go below that on a field
    # where the detector is still missing plaques. Step is 0.1 so the low end,
    # where the curve is steepest, is actually controllable — at the old 0.5 step
    # there were only two usable positions below 2.0.
    "K_MIN": 0.2,
    "K_MAX": 8.0,
    "K_STEP": 0.1,

    # Where the Cohort page opens: the sweep option and the cut for brain and
    # for both eyes, applied as-is. Derived from the default preset
    # (DEFAULT_DETECTOR_PRESET), never typed a second time, so the Cohort page, the Review
    # page and the batch runner cannot disagree. The cut must be on the
    # sensitivity sweep's grid and the option one of its VARIANTS.
    "COHORT_DEFAULT_VARIANT": DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["SWEEP_VARIANT"],
    "COHORT_DEFAULT_CUTS": {"Brain": DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["RATIO_K"],
                            "Eye": DETECTOR_PRESETS[DEFAULT_DETECTOR_PRESET]["RATIO_K"]},

    # Brush radius bounds in image pixels.
    "BRUSH_MIN_PX": 1,
    "BRUSH_MAX_PX": 50,
    "BRUSH_DEFAULT_PX": 8,

    # Canvas zoom limits.
    "ZOOM_MIN": 0.5,
    "ZOOM_MAX": 8.0,

    # Adaptive learning gates.
    # A region is only used as a training example if the operator explicitly
    # adjudicated it, or explicitly attested the whole FOV. Regions that were
    # merely never touched are NOT evidence of correctness.
    "LEARNING_MIN_REGIONS": 50,
    "LEARNING_N_ESTIMATORS": 100,
    "LEARNING_CV_FOLDS": 5,
    # Cross-validation must group by mouse: regions nested within FOV within
    # mouse are not independent, and ungrouped K-fold leaks mouse identity
    # across folds, inflating accuracy (the same pseudo-replication that the
    # mixed-effects models avoid).
    "LEARNING_CV_GROUP_KEY": "MouseID",

    # Replay-cost limits for ONE new save (checked on save only; records already
    # on disk replay unchanged). Every threshold_adjust re-runs the detector and
    # every lasso vertex is tested against every pixel in the lasso's box, so
    # these bound how long a field takes to reopen. Largest seen in the saved
    # records when the limits were set: 1 threshold_adjust per save, 2,217
    # vertices in one lasso, 67 operations in one save.
    "MAX_THRESHOLD_OPS_PER_SAVE": 20,
    "MAX_POLYGON_VERTICES_PER_OP": 10_000,
    "MAX_POLYGON_VERTICES_PER_SAVE": 40_000,

    # Smoothing check (Review page, off by default, display only). An object of
    # the detector's mask is "smoothing-dependent" when the same detector run
    # with the pre-smoothing Gaussian at COMPARISON_SIGMA_PX (everything else
    # identical) leaves no pixel of it in its final mask. A descriptive
    # robustness property of an object, not a verdict on whether it is a
    # plaque: small real deposits can depend on the smoothing too. Nothing here
    # changes a mask, a metric, an export, a correction or the training data,
    # and none of it enters the detector configuration (config_hash).
    "SMOOTHING_CHECK": {
        "COMPARISON_SIGMA_PX": 0.0,
        # Results kept in memory, one per (field, detector, cut): least
        # recently used dropped first.
        "CACHE_ENTRIES": 32,
        # Display: tint of smoothing-dependent pixels in the mask layer, and the
        # dashed ring drawn around each such object (shape as well as colour,
        # so the mark does not rely on telling red from another hue).
        "COLOUR": "#ffc400",
        "RING_DASH_PX": [4, 3],
        "RING_PAD_PX": 4,
        "LABEL_DEPENDENT": "Smoothing-dependent",
        "LABEL_ROBUST": "Robust",
        "HELP": ("A smoothing-dependent object is found only because the detector smooths "
                 "the image first (the same detector without that smoothing does not find "
                 "it), which describes how robust its detection is and does not mean it "
                 "is not a plaque."),
    },
}
