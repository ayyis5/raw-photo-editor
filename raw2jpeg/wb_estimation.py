"""Estimate residual WB on a bounded sample of camera-balanced linear sRGB."""

from dataclasses import dataclass

import cv2
import numpy as np
from numpy import ndarray

from masks import blend, chroma_masks, luminance, peak_rgb, smoothstep


@dataclass(frozen=True)
class Estimate:
    # Log red/blue gain ratio and log green gain relative to geometric R/B.
    temperature: float = 0.0
    tint: float = 0.0
    confidence: float = 0.0
    fallback: bool = True


def sample(rgb: ndarray) -> ndarray:
    """Sample before averaging so clipped highlights cannot contaminate WB."""
    stride = max(1, int(np.ceil(np.sqrt(rgb.size / (3 * 250_000)))))
    return np.ascontiguousarray(rgb[::stride, ::stride])


def estimate(rgb: ndarray, protect_skin: bool = True) -> Estimate:
    """Combine log-chromaticities with support and agreement weights."""
    rgb = sample(rgb)
    y = luminance(rgb)
    hue, sat, skin = chroma_masks(rgb)
    # Detect broad fields even when highly saturated pixels would otherwise
    # leave a small but persuasive set of near-neutrals.
    colored = (sat > 0.4) & (y > 0.018)
    if colored.mean() > 0.7:
        angles = np.deg2rad(hue[colored])
        if np.hypot(np.cos(angles).mean(), np.sin(angles).mean()) > 0.92:
            return Estimate()
    valid = (y > 0.018) & (peak_rgb(rgb) < 0.98) & (sat < 0.58)
    if protect_skin:
        # Extend protection across noisy gaps in the sampled skin mask.
        skin = np.maximum(skin, cv2.GaussianBlur(skin, (5, 5), 1.0))
        valid &= (skin < 0.85) | (sat < 0.35)
    pixels = rgb[valid]
    n = len(pixels)
    if n < 64 or n < 0.04 * y.size:
        return Estimate()
    chroma = pixels / pixels.mean(1, keepdims=True)
    neutral = np.max(np.abs(chroma - 1), axis=1) < 0.21
    light = y[valid]
    bright = light >= np.percentile(light, 97)
    counts = np.array([n, neutral.sum(), bright.sum()], np.float32)

    # Contiguous reductions use NumPy pairwise summation even in float32.
    def totals(values: ndarray) -> ndarray:
        return np.ascontiguousarray(values.T).sum(axis=1)

    means = np.stack((totals(pixels), totals(pixels[neutral]), totals(pixels[bright])))
    log_rgb = np.log(np.maximum(means / np.maximum(counts[:, None], 1), 1e-6))
    axes = log_rgb @ np.array([[-1, 0.5], [0, -1], [1, 0.5]], np.float32)
    support = np.minimum(1, counts / np.maximum(32, y.size * np.array([0.5, 0.1, 0.02])))
    weights = support * [1, 2, 1]
    # Pairwise consensus lets two compatible estimators reject an outlier.
    dist2 = np.sum((axes[:, None] - axes[None, :]) ** 2, axis=2)
    consensus = np.exp(-dist2 / (0.16**2)) @ weights / weights.sum()
    tw, tint = np.average(axes, axis=0, weights=weights * consensus)
    confidence = float(np.average(consensus, weights=weights) * weights.sum() / 4)
    # Agreement alone is not evidence of a neutral reference in a uniform field.
    if neutral.mean() < 0.015 or np.linalg.norm([tw, tint]) > 0.55:
        confidence *= 0.2
    if confidence < 0.52:
        return Estimate(confidence=confidence)
    return Estimate(float(tw), float(tint), min(confidence, 1.0), False)


def _temperature_scale() -> tuple[ndarray, ndarray]:
    """Planckian locus approximation (CIE xy) projected onto linear sRGB R/B."""
    kelvin = np.arange(2000, 25001, 10, dtype=np.float32)
    t = 1000 / kelvin
    x = np.where(
        kelvin <= 4000,
        -0.2661239 * t**3 - 0.2343589 * t**2 + 0.8776956 * t + 0.179910,
        -3.0258469 * t**3 + 2.1070379 * t**2 + 0.2226347 * t + 0.240390,
    )
    y = np.select(
        [kelvin <= 2222, kelvin <= 4000],
        [
            -1.1063814 * x**3 - 1.3481102 * x**2 + 2.18555832 * x - 0.20219683,
            -0.9549476 * x**3 - 1.37418593 * x**2 + 2.09137015 * x - 0.16748867,
        ],
        3.081758 * x**3 - 5.8733867 * x**2 + 3.75112997 * x - 0.37001483,
    )
    z = 1 - x - y
    r = 3.2406 * x - 1.5372 * y - 0.4986 * z
    b = 0.0557 * x - 0.204 * y + 1.057 * z
    return kelvin, np.log(b / r)


_K, _AXIS = _temperature_scale()


def gains(
    wb: Estimate, shot: tuple, daylight: tuple, mode: str, strength: float, max_shift: float
) -> tuple[ndarray, float, float]:
    """Bound correction relative to an approximate as-shot temperature."""
    if mode == "camera" or wb.fallback or not strength or not max_shift:
        return np.ones(3, np.float32), 0.0, 0.0
    amount = strength * (wb.confidence if mode == "hybrid" else 1.0)
    anchor = np.interp(6504, _K, _AXIS)
    if len(shot) >= 3 and len(daylight) >= 3 and min(*shot[:3], *daylight[:3]) > 0:
        anchor += np.log(shot[0] * daylight[2] / (shot[2] * daylight[0]))
    base = np.interp(anchor, _AXIS, _K)
    origin = np.interp(base, _K, _AXIS)
    target = np.interp(origin + amount * wb.temperature, _AXIS, _K)
    shift = float(np.clip(target - base, -max_shift, max_shift))
    temp = np.interp(base + shift, _K, _AXIS) - origin
    limit = 0.16 * min(1.0, max_shift / 1500)
    tint = float(np.clip(amount * wb.tint, -limit, limit))
    factors = np.exp(np.array([temp / 2, tint, -temp / 2], np.float32))
    factors /= factors @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    return factors, shift, tint


def apply_wb(rgb: ndarray, factors: ndarray) -> ndarray:
    """Fade corrections at the noise floor and into clipped whites."""
    weight = smoothstep(0.0, 0.012, luminance(rgb)) * (1 - smoothstep(0.96, 1.0, peak_rgb(rgb)))
    return blend(rgb, rgb * factors, weight)
