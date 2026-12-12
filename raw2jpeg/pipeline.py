"""Bound intermediate storage to rectangular tiles, even on full-size RAWs."""

from argparse import Namespace
from collections.abc import Iterator
from itertools import product

import cv2
import numpy as np
from numpy import ndarray

from color import color, srgb8
from decode import Frame
from masks import chroma_masks, clipping
from tone import exposure, rolloff, tone
from wb_estimation import Estimate, apply_wb, gains, sample


def tiles(height: int, width: int) -> Iterator[tuple[slice, slice]]:
    """All local operations are pointwise; no boundaries need interpolation."""
    for y, x in product(range(0, height, 512), range(0, width, 768)):
        yield slice(y, y + 512), slice(x, x + 768)


def lens_tile(image: ndarray, tile: tuple[slice, slice], opts: Namespace) -> ndarray:
    """Radial inverse mapping and flat-field gain, radius 1 at the corners."""
    if not (opts.distortion_correction or opts.vignette_correction):
        return image[tile]
    h, w = image.shape[:2]
    cx, cy = (w - 1) / 2, (h - 1) / 2
    y, x = np.ogrid[tile[0].start : min(tile[0].stop, h), tile[1].start : min(tile[1].stop, w)]
    dx, dy = x.astype(np.float32) - cx, y.astype(np.float32) - cy
    r2 = (dx**2 + dy**2) / (cx**2 + cy**2)
    profile = opts.lens_profile
    if opts.distortion_correction:
        k1, k2 = profile["distortion"]
        radial = 1 + r2 * (k1 + k2 * r2)
        result = cv2.remap(
            image,
            cx + dx * radial,
            cy + dy * radial,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        r2 *= radial**2
    else:
        result = image[tile]
    if opts.vignette_correction:
        a, b = profile["vignette"]
        result = result * np.maximum(0, 1 + r2 * (a + b * r2))[..., None]
    return result


def render(frame: Frame, wb: Estimate, opts: Namespace) -> tuple[ndarray, ndarray | None, dict]:
    """Return RGB JPEG pixels, optional overlay and per-image measurements."""
    rgb = frame.rgb
    h, w = rgb.shape[:2]
    factors, shift, tint = gains(
        wb, frame.as_shot, frame.daylight, opts.wb_mode, opts.wb_strength, opts.max_wb_shift
    )
    scale = exposure(apply_wb(sample(rgb), factors)) if opts.exposure_auto else 1.0
    # Keep geometry source immutable until the last remap. Otherwise reuse RGB.
    linear = np.empty_like(rgb) if opts.distortion_correction else rgb
    debug = np.empty(rgb.shape, np.uint8) if opts.show_clipping else None
    lows = highs = 0
    for tile in tiles(h, w):
        src = lens_tile(rgb, tile, opts)
        low, high = clipping(src)
        lows += np.count_nonzero(low)
        highs += np.count_nonzero(high)
        balanced = apply_wb(src, factors)
        hue, sat, skin = chroma_masks(balanced)
        if not opts.protect_skin:
            skin.fill(0)
        adjusted = tone(balanced, scale, opts.highlights, opts.shadows, skin)
        adjusted = color(adjusted, hue, sat, skin, opts.saturation, opts.vibrance, opts.hue_mask)
        linear[tile] = rolloff(adjusted)
        if debug is not None:
            overlay = srgb8(linear[tile])
            overlay[low] = (0, 80, 255)
            overlay[high] = (255, 30, 0)
            debug[tile] = overlay
    if opts.resize and opts.resize < max(h, w):
        ratio = opts.resize / max(h, w)
        linear = cv2.resize(
            linear,
            (max(1, round(w * ratio)), max(1, round(h * ratio))),
            interpolation=cv2.INTER_AREA,
        )
    result = np.empty(linear.shape, np.uint8)
    for tile in tiles(*linear.shape[:2]):
        result[tile] = srgb8(linear[tile])
    return (
        result,
        debug,
        {
            "wb_shift_k": round(shift, 2),
            "tint": round(tint, 5),
            "confidence": round(wb.confidence, 4),
            "fallback": wb.fallback,
            "highlights_pct": round(highs * 100 / (w * h), 5),
            "shadows_pct": round(lows * 100 / (w * h), 5),
        },
    )
