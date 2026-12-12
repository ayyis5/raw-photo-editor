"""Luminance-only tonal adjustments and a hue-preserving gamut shoulder."""

import numpy as np
from numpy import ndarray

from masks import blend, luminance, peak_rgb, smoothstep


def exposure(rgb: ndarray) -> float:
    """Choose a global midtone scale limited to half a stop either way."""
    y = luminance(rgb)
    valid = y[(y > 0.015) & (y < 0.9)]
    if valid.size < 64:
        return 1.0
    return float(np.clip(0.18 / np.median(valid), 2**-0.5, 2**0.5))


def tone(
    rgb: ndarray, scale: float, highlights: float, shadows: float, protection: ndarray
) -> ndarray:
    """Scale all channels together, using complementary luminance masks."""
    y = luminance(rgb)
    dark = 1 - smoothstep(0.015, 0.20, y)
    light = smoothstep(0.44, 0.94, y)
    middle = 1 - dark - light
    gain = (scale - 1) * middle + shadows * dark - highlights * light * np.maximum(y - 0.4, 0)
    return blend(rgb, rgb * (1 + gain[..., None]), 1 - 0.65 * protection)


def rolloff(rgb: ndarray) -> ndarray:
    """Soft toe near black and asymptotic shoulder above 90% peak RGB."""
    peak = peak_rgb(rgb)
    excess = np.maximum(peak - 0.9, 0)
    shoulder = 0.9 + 0.1 * excess / (0.1 + excess)
    factor = np.where(peak > 0.9, shoulder / np.maximum(peak, 0.9), 1.0)
    factor += 0.18 * (1 - smoothstep(0.0, 0.015, peak))
    return rgb * factor[..., None]
