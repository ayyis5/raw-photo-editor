"""Masked saturation, vibrance and final sRGB encoding."""

import numpy as np
from numpy import ndarray

from masks import blend, hue_range, luminance, smoothstep


def color(
    rgb: ndarray,
    h: ndarray,
    s: ndarray,
    skin: ndarray,
    saturation: float,
    vibrance: float,
    hue_mask: tuple | None,
) -> ndarray:
    """Change chroma at constant Y, limiting expansion before crossing zero."""
    if saturation == 0 and vibrance == 0:
        return rgb
    y = luminance(rgb)
    weight = (1 - 0.8 * skin) * smoothstep(0.001, 0.04, s)
    if hue_mask is not None:
        weight *= hue_range(h, *hue_mask)
    amount = saturation + vibrance * (1 - smoothstep(0.05, 0.9, s))
    minimum = np.minimum(np.minimum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])
    headroom = minimum / np.maximum(y - minimum, 1e-6)
    amount = np.clip(amount, -1, headroom)
    return blend(rgb, rgb + (rgb - y[..., None]) * amount[..., None], weight)


def srgb8(rgb: ndarray) -> ndarray:
    """IEC 61966-2-1 opto-electronic transfer function, rounded to uint8."""
    x = np.clip(rgb, 0, 1)
    encoded = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.rint(encoded * 255).astype(np.uint8)
