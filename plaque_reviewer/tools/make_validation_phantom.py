#!/usr/bin/env python3
"""Generate known-answer validation phantoms for the Plaque Reviewer.

Purpose (requested 2026-07-20): confirm that the numbers
the GUI displays are real, by feeding it an image whose correct answer is known
in advance rather than an acquisition whose truth nobody knows.

Each phantom is a synthetic ThS + Autofluorescence pair containing:
  * a circular "tissue" region of exactly known pixel area (the burden
    denominator), and
  * N circular "plaques" of exactly known radius and total pixel area
    (the burden numerator).

Because both areas are constructed pixel-by-pixel, the true plaque count,
plaque area, tissue area, and burden percentage are known to the last digit and
written to ``ground_truth.json`` beside the images. Anyone can then open the
phantom in the reviewer and check the four metric cards against that file.

The images are written WITHOUT the half-scale DC pedestal seen in the 20x
archive, and with autofluorescence dimmer than ThS inside plaques, so that the
phantom exercises the segmentation under conditions where the correct answer is
recoverable. This is deliberate: the phantom validates the reviewer's
measurement and reporting, and is not a model of the acquisition defects.

Two geometries are generated, because the burden error depends on which one the
routine is given. The default disc has tissue that does not fill the frame, so
closing dilates the tissue outline and the objects alike and the errors cancel in
the ratio. ``--frame-filling`` puts tissue over the whole frame, which is the
geometry of every analysed field in the cohort; there the object-area error is
not cancelled by anything and passes into burden.

Usage:
    python -m plaque_reviewer.tools.make_validation_phantom
    python -m plaque_reviewer.tools.make_validation_phantom --frame-filling
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
from skimage import draw, io

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.app import settings

SIZE = 512
TISSUE_RADIUS = 220
# Sized for the 40x cohort scale (0.0977 um/px): radius 22 px ~= 4.3 um across,
# area ~1520 px. At 20x these discs would be sub-resolution; the phantom must
# match the optics the pipeline actually runs on, or the minimum-object filter
# (3 um2 = 314 px at 40x) discards every plaque and the phantom silently
# validates nothing.
PLAQUE_RADIUS = 22

# Plaque centres, kept well separated so each is one connected component and
# entirely inside the tissue disc.
PLAQUE_CENTRES = [
    (170, 170), (170, 256), (170, 342),
    (256, 170), (256, 256), (256, 342),
    (342, 170), (342, 256), (342, 342),
    (256, 400),
]

# Intensities in raw uint16 counts. No DC pedestal.
#
# Chosen so the pipeline's own steps are exercised on recoverable data:
#   * AF is UNIFORM across the tissue, so it defines tissue extent cleanly and
#     the plaques are not carved out of the structure mask.
#   * ThS background exceeds weight*AF, so the tissue background survives
#     unmixing as a small positive pedestal rather than clipping to exactly 0.
#
# That second point matters. If the background clips to 0, the zero-centering
# step (which subtracts the 10th percentile of NON-ZERO pixels) ends up
# subtracting plaque intensity itself, annihilating the very signal being
# measured. That failure mode was reproduced with an earlier version of this
# phantom and is a real property of the current pipeline, not of the phantom.
# Real acquisitions sit on a half-scale detector pedestal (~32768 counts), and
# the pipeline subtracts it before anything else. A phantom without that offset
# is annihilated by pedestal subtraction, so it must carry one to exercise the
# same code path as real data.
PEDESTAL = 32768

# Non-uniform tissue: a perfectly flat background has zero robust spread, which
# makes every per-field z-score degenerate. Real tissue has texture, and the
# detector standardises against it, so the phantom needs some too.
TISSUE_AF = 3000       # mean autofluorescence defining tissue extent
TISSUE_AF_TEXTURE = 300
PLAQUE_AF = 3600       # plaques are somewhat bright in AF, as in real data
TISSUE_THS = 700       # ThS background within tissue
TISSUE_THS_TEXTURE = 70
PLAQUE_THS = 9000      # strongly 520-dominant: high ratio AND high contrast


def _disc(shape, centre, radius):
    m = np.zeros(shape, dtype=bool)
    rr, cc = draw.disk(centre, radius, shape=shape)
    m[rr, cc] = True
    return m


def build(frame_filling=False):
    """Build the phantom pair.

    ``frame_filling`` puts tissue over the whole frame instead of a disc. That is
    the geometry of every analysed field in the cohort, and it matters: with a
    disc, morphological closing dilates the tissue outline and the objects alike
    and the two errors cancel in the burden ratio. A frame has no outline to
    dilate, so the object-area error passes straight into burden. Running both
    variants is what puts a number on that.
    """
    shape = (SIZE, SIZE)
    if frame_filling:
        tissue = np.ones(shape, dtype=bool)
    else:
        tissue = _disc(shape, (SIZE // 2, SIZE // 2), TISSUE_RADIUS)

    plaques = np.zeros(shape, dtype=bool)
    for centre in PLAQUE_CENTRES:
        plaques |= _disc(shape, centre, PLAQUE_RADIUS)

    assert (plaques & ~tissue).sum() == 0, "a plaque fell outside the tissue region"

    rng = np.random.default_rng(0)

    af = np.zeros(shape, dtype=np.float64)
    af[tissue] = TISSUE_AF + rng.normal(0, TISSUE_AF_TEXTURE, shape)[tissue]
    af[plaques] = PLAQUE_AF

    ths = np.zeros(shape, dtype=np.float64)
    ths[tissue] = TISSUE_THS + rng.normal(0, TISSUE_THS_TEXTURE, shape)[tissue]
    ths[plaques] = PLAQUE_THS

    # Everything sits on the detector pedestal, exactly as a real frame does.
    af = np.clip(af, 0, None) + PEDESTAL
    ths = np.clip(ths, 0, None) + PEDESTAL

    return ths.astype(np.uint16), af.astype(np.uint16), tissue, plaques


def main():
    frame_filling = "--frame-filling" in sys.argv
    settings.ensure_output_dirs()
    out = settings.PHANTOM_DIR
    os.makedirs(out, exist_ok=True)

    ths, af, tissue, plaques = build(frame_filling=frame_filling)

    # Filenames follow the project convention so the standard parser reads them:
    # Cohort_Date_MouseID_Sex_Age_Tissue_Slide_FOV_Channel.tif
    mouse = "PHANTOMFF" if frame_filling else "PHANTOM1"
    stem = f"cohort_PHANTOM_{mouse}_M_8mo_Brain_S1_FOV1"
    ths_path = os.path.join(out, f"{stem}_ThS.tif")
    af_path = os.path.join(out, f"{stem}_Autofluorescence.tif")

    io.imsave(ths_path, ths, check_contrast=False)
    io.imsave(af_path, af, check_contrast=False)

    # Ground truth. Burden is a pure pixel ratio, so it is scale-independent;
    # the areas in um2 depend on the pixel scale the reviewer resolves.
    tissue_px = int(tissue.sum())
    plaque_px = int(plaques.sum())
    truth = {
        "description": "Synthetic known-answer phantom for validating reviewer statistics.",
        "generated_by": "plaque_reviewer/tools/make_validation_phantom.py",
        "image_size_px": [SIZE, SIZE],
        "plaque_count": len(PLAQUE_CENTRES),
        "plaque_radius_px": PLAQUE_RADIUS,
        "plaque_area_px": plaque_px,
        "tissue_radius_px": TISSUE_RADIUS,
        "tissue_area_px": tissue_px,
        "expected_burden_pct": plaque_px / tissue_px * 100.0,
        "note": (
            "Burden is plaque_area_px / tissue_area_px * 100 and is independent "
            "of pixel scale. Areas in um2 shown by the GUI equal these pixel "
            "counts multiplied by (um/px)^2 for whatever scale the reviewer resolves."
        ),
        "files": {"ThS": os.path.basename(ths_path), "Autofluorescence": os.path.basename(af_path)},
    }
    truth["geometry"] = "tissue fills the frame" if frame_filling else "tissue disc inside the frame"
    truth_path = os.path.join(
        out, "ground_truth_frame_filling.json" if frame_filling else "ground_truth.json")
    with open(truth_path, "w") as fp:
        json.dump(truth, fp, indent=2)

    print("Wrote phantom:")
    print(" ", ths_path)
    print(" ", af_path)
    print(" ", truth_path)
    print()
    print("GROUND TRUTH")
    print(f"  plaque count      : {truth['plaque_count']}")
    print(f"  plaque area (px)  : {plaque_px}")
    print(f"  tissue area (px)  : {tissue_px}")
    print(f"  expected burden   : {truth['expected_burden_pct']:.4f}%")


if __name__ == "__main__":
    main()
