"""Channel views for one field: why a pixel was, or was not, called.

Shows the two channels and what a field (radial) correction would act on. For
the open field:

* the 580 nm channel, stretched exactly like the 520 view;
* the ratio z-map the detector cuts on (whichever ``RATIO_FORM`` and
  ``FIELD_NORMALISATION`` the config has active), from ``evidence_maps``;
* the centre-to-edge profile in 8 equal-pixel rings (520, 580, ratio, ratio
  MAD), computed by the sweep script's own ``_radial_profile`` so the numbers
  equal ``radial_profile.csv`` for the same field.

Display only: nothing here feeds a mask, a metric or a save.
"""

from __future__ import annotations

from typing import Any, Dict

from plaque_reviewer.app.services import image_service as ims
from plaque_reviewer.app.services.pipeline_service import FovContext
from plaque_reviewer.src.core.ratio_segmentation import detector_config
from plaque_reviewer.src.core.ratio_segmentation import (
    evidence_maps, mask_from_evidence, tissue_ratio_k,
)

# Fixed colour range for the z-map, so two fields can be compared by eye.
Z_LIMIT = 6.0

RATIO_FORM_LABEL = {
    "ratio": "520/580 ratio",
    "normalised_difference": "normalised ratio (520−580)/(520+580)",
}
NORMALISATION_LABEL = {
    "global": "one median/MAD per field",
    "radial": "median/MAD by distance from the centre",
}


def channels(ctx: FovContext) -> Dict[str, Any]:
    from plaque_reviewer.tools.sensitivity_sweep import _radial_profile

    # The default (chosen) detector, as the batch runner uses it. RATIO_SEG alone
    # would count saturation in either channel (an earlier rule, not the chosen one).
    cfg = detector_config()
    maps = evidence_maps(ctx.ths_img, ctx.auto_img, cfg)
    if maps is None:
        raise ValueError("empty tissue mask")
    # The profile's 'detected' column uses the chosen operating point, as
    # radial_profile.csv does.
    mask, tissue, _diag = mask_from_evidence(maps, ctx.scale, ratio_k=float(cfg["RATIO_K"]),
                                             config=cfg)
    profile = _radial_profile(ctx.ths_img, ctx.auto_img, mask, tissue)

    form = cfg.get("RATIO_FORM", "ratio")
    norm = cfg.get("FIELD_NORMALISATION", "global")
    return {
        "c580_png_b64": ims.raw_png(ctx.auto_img),
        "ratio_png_b64": ims.diverging_png(maps["ratio_z"], tissue, Z_LIMIT),
        "z_limit": Z_LIMIT,
        "ratio_cut": tissue_ratio_k(ctx.tissue, float(cfg["RATIO_K"]), cfg),
        "ratio_form": form,
        "ratio_label": RATIO_FORM_LABEL.get(form, form),
        "normalisation_label": NORMALISATION_LABEL.get(norm, norm),
        "profile": profile,
    }
