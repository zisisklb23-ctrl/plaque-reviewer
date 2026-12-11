"""Image encoding for canvas transport.

Converts numpy arrays into base64 PNGs. Display stretching is cosmetic only and
never feeds back into the quantitative path — metrics are always computed from
the mask and the unmixed signal, never from these rendered bytes.
"""

from __future__ import annotations

import base64
import io as _io
from typing import Tuple

import numpy as np
from PIL import Image
from skimage import color, exposure
from skimage.util import img_as_float, img_as_ubyte


def _to_b64_png(arr: np.ndarray) -> str:
    """Encode a uint8 array (H×W or H×W×3/4) as a base64 PNG string."""
    img = Image.fromarray(arr)
    buf = _io.BytesIO()
    img.save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def stretch_for_display(raw: np.ndarray, percentiles: Tuple[float, float] = (5.0, 99.5)) -> np.ndarray:
    """Contrast-stretch a raw channel for human viewing.

    Uses the same (5, 99.5) percentile window as the batch pipeline's QC
    overlays, so a FOV looks identical in the reviewer and in ``output/overlays``.
    """
    p_lo, p_hi = np.percentile(raw, percentiles)
    if p_hi <= p_lo:
        return img_as_ubyte(np.zeros_like(raw, dtype=float))
    clipped = exposure.rescale_intensity(raw, in_range=(p_lo, p_hi))
    return img_as_ubyte(clipped)


def raw_png(raw: np.ndarray) -> str:
    """Base64 PNG of the raw ThS channel, contrast-stretched for display."""
    return _to_b64_png(stretch_for_display(raw))


# Diverging ramp for z-maps: blue (below the field's median) through a neutral
# grey (the median) to red (above it). Two hues and a grey midpoint, equal steps
# per arm; never a rainbow. Stops at -1, -2/3, -1/3, 0, +1/3, +2/3, +1.
_DIVERGING = np.array([
    [0x18, 0x4f, 0x95], [0x39, 0x87, 0xe5], [0x9e, 0xc5, 0xf4],
    [0xf0, 0xef, 0xec],
    [0xf3, 0xb4, 0xb3], [0xe3, 0x49, 0x48], [0x9c, 0x22, 0x24],
], dtype=float)
_OUTSIDE_TISSUE = np.array([0x1d, 0x1d, 0x1f], dtype=np.uint8)


def diverging_png(z: np.ndarray, within: np.ndarray, limit: float) -> str:
    """Base64 PNG of a z-score map, clipped to ±``limit``; outside ``within`` is near-black."""
    t = (np.clip(np.nan_to_num(z), -limit, limit) / limit + 1.0) / 2.0 * (len(_DIVERGING) - 1)
    lo = np.floor(t).astype(int).clip(0, len(_DIVERGING) - 2)
    frac = (t - lo)[..., None]
    rgb = (_DIVERGING[lo] * (1 - frac) + _DIVERGING[lo + 1] * frac).round().astype(np.uint8)
    rgb[~within.astype(bool)] = _OUTSIDE_TISSUE
    return _to_b64_png(rgb)


def mask_png(mask: np.ndarray) -> str:
    """Base64 RGBA PNG of a binary mask.

    Plaque pixels are opaque red; background is fully transparent so the mask
    can be stacked over the image canvas at arbitrary opacity.
    """
    h, w = mask.shape
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[mask.astype(bool)] = [255, 0, 0, 255]
    return _to_b64_png(rgba)


def overlay_png(raw: np.ndarray, mask: np.ndarray) -> str:
    """Base64 PNG of the red-on-grey QC overlay.

    Reproduces the batch pipeline's QC rendering so a reviewed overlay is
    directly comparable with ``output/{mouse}/overlays/``.
    """
    stretched = stretch_for_display(raw)
    rgb = color.gray2rgb(img_as_float(stretched))
    rgb[mask.astype(bool)] = [1.0, 0.0, 0.0]
    return _to_b64_png(img_as_ubyte(rgb))


def mask_to_packed_bytes(mask: np.ndarray) -> str:
    """Pack a binary mask bit-wise and base64 it, for compact client transport."""
    packed = np.packbits(mask.astype(bool).ravel())
    return base64.b64encode(packed.tobytes()).decode("ascii")


def packed_bytes_to_mask(payload: str, shape: Tuple[int, int]) -> np.ndarray:
    """Inverse of :func:`mask_to_packed_bytes`."""
    raw = base64.b64decode(payload)
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))
    return bits[: shape[0] * shape[1]].reshape(shape).astype(bool)
