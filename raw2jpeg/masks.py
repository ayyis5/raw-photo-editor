"""Vectorized masks for linear RGB arrays. Hue is in degrees."""

import cv2
import numpy as np
from numpy import ndarray


def luminance(rgb: ndarray) -> ndarray:
    """Rec. 709 luminance in linear sRGB."""
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def peak_rgb(rgb: ndarray) -> ndarray:
    """Channel maximum without a strided reduction over millions of triples."""
    return np.maximum(np.maximum(rgb[..., 0], rgb[..., 1]), rgb[..., 2])


def smoothstep(lo: float, hi: float, x: ndarray) -> ndarray:
    t = np.clip((x - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def blend(rgb: ndarray, adjusted: ndarray, mask: ndarray, strength: float = 1) -> ndarray:
    """Interpolate using an H x W mask, leaving zero-weight pixels untouched."""
    return rgb + (adjusted - rgb) * (mask * strength)[..., None]


def hue_range(h: ndarray, start: float, end: float) -> ndarray:
    """Circular interval with 8-degree feather outside each edge."""
    if abs(end - start) == 360:
        return np.ones_like(h)
    width = (end - start) % 360
    distance = np.abs((h - start - width / 2 + 180) % 360 - 180)
    return 1 - smoothstep(width / 2, width / 2 + 8, distance)


def chroma_masks(rgb: ndarray) -> tuple[ndarray, ndarray, ndarray]:
    """HSV of linear RGB, with a conservative warm skin-like color mask."""
    h, s, v = cv2.split(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV))
    skin = (
        hue_range(h, 6, 40)
        * smoothstep(0.12, 0.3, s)
        * (1 - smoothstep(0.78, 0.95, s))
        * smoothstep(0.025, 0.1, v)
    )
    return h, s, skin


def clipping(rgb: ndarray) -> tuple[ndarray, ndarray]:
    """Flag near-black pixels and any channel at the decode ceiling."""
    peak = peak_rgb(rgb)
    return peak <= 0.002, peak >= 0.999
