"""Neutrality, fallback, mask support, safety limits and transfer function."""

import numpy as np
import pytest

from color import color, srgb8
from masks import blend, chroma_masks, hue_range
from tone import rolloff
from wb_estimation import Estimate, apply_wb, estimate, gains


@pytest.mark.parametrize(
    "patch", [(0.3, 0.3, 0.3), (0.33, 0.3, 0.27), (0.3, 0.34, 0.3), (0.36, 0.3, 0.24)]
)
def test_neutral_and_casts(patch: tuple) -> None:
    pixels = np.full((128, 128, 3), patch, np.float32)
    wb = estimate(pixels)
    assert not wb.fallback
    factors, _, _ = gains(wb, (), (), "hybrid", 1, 1500)
    corrected = apply_wb(pixels, factors)
    assert np.max(np.ptp(corrected, axis=-1)) < 0.00001
    if len(set(patch)) == 1:
        np.testing.assert_array_equal(pixels, corrected)


def test_field_and_unusable_samples() -> None:
    for patch in ((0.08, 0.55, 0.07), (0.001, 0.001, 0.001), (1.0, 1.0, 0.8), (0.25, 0.5, 0.25)):
        pixels = np.full((128, 128, 3), patch, np.float32)
        wb = estimate(pixels)
        assert wb.fallback
        factors, shift, tint = gains(wb, (), (), "auto", 1, 1500)
        np.testing.assert_array_equal(factors, np.ones(3))
        assert shift == tint == 0


def test_safety_clamp_and_camera() -> None:
    wb = Estimate(0.4, 0.3, 0.95, False)
    _, shift, tint = gains(wb, (2, 1, 1.8), (2, 1, 1.5), "auto", 1, 200)
    assert abs(shift) == 200
    assert 0 < tint < 0.16
    assert gains(wb, (), (), "camera", 1, 1500)[1:] == (0.0, 0.0)
    assert gains(wb, (), (), "auto", 0, 1500)[1:] == (0.0, 0.0)


def test_zero_mask_and_wrapped_hue() -> None:
    rng = np.random.default_rng(5)
    rgb = rng.random((100, 200, 3), dtype=np.float32)
    h, s, skin = chroma_masks(rgb)
    selection = hue_range(h, 340, 20)
    assert selection.min() == 0 and selection.max() == 1
    result = color(rgb, h, s, skin, 0.25, 0.12, (340, 20))
    outside = selection == 0
    np.testing.assert_array_equal(result[outside], rgb[outside])
    assert np.any(result != rgb)
    np.testing.assert_array_equal(blend(rgb, rgb * 2, selection)[outside], rgb[outside])


def test_transfer_and_rolloff() -> None:
    a = np.array([0, 0.0031308, 0.18, 1], np.float32)
    np.testing.assert_array_equal(srgb8(a), [0, 10, 118, 255])
    peaks = np.array([0, 0.001, 0.01, 0.8, 0.95, 1, 1.2, 2], np.float32)
    rgb = np.stack((peaks, peaks / 2, peaks / 3), axis=-1)[None]
    out = rolloff(rgb)
    assert out.max() < 1 and out.min() == 0
    assert (np.diff(out[0, :, 0]) > 0).all()
    np.testing.assert_allclose(out[..., 1] * 2, out[..., 0])


def test_dominant_hue_with_small_neutral_reference() -> None:
    pixels = np.full((80, 100, 3), (0.04, 0.61, 0.14), np.float32)
    pixels[:15] = 0.45
    assert estimate(pixels).fallback


def test_conflicting_estimators_revert_to_camera() -> None:
    # Gray-world sees green, the neutral subset is gray, and the brightest
    # non-clipped samples are blue. There is no consistent illuminant.
    rgb = np.full((100, 100, 3), (0.19, 0.4, 0.18), np.float32)
    rgb[:20] = 0.3
    rgb[:6] = (0.45, 0.45, 0.95)
    assert estimate(rgb).fallback
