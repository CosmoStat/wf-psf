"""Unit tests for wf_psf.data.inverse_variance.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import logging

import numpy as np
import pytest

from wf_psf.data.constants import NORM_FACTOR_SENTINEL
from wf_psf.data.inverse_variance import (
    IcovStatus,
    background_variance_ratio,
    check_inverse_variance_units,
    resolve_inverse_variance,
    valid_norm_factor,
)

N_PIX = 16


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _noise_dataset(
    rng, n=4, sigma_norm=0.01, norm=(100.0, 200.0, 400.0, 800.0), n_pix=N_PIX
):
    """Pure-noise normalised stamps with raw icovs consistent with them."""
    norm_factor = np.asarray(norm[:n], dtype=float)
    sources = rng.normal(0.0, sigma_norm, size=(n, n_pix, n_pix))
    # raw = sources * N  =>  sigma_raw = sigma_norm * N
    icovs_raw = 1.0 / (sigma_norm * norm_factor[:, None, None]) ** 2
    icovs_raw = np.broadcast_to(icovs_raw, sources.shape).astype(np.float32)
    masks = np.zeros(sources.shape, dtype=np.int8)
    return sources, masks, icovs_raw, norm_factor


def test_raw_icovs_are_scaled_by_norm_factor_squared(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    res = resolve_inverse_variance(sources, masks, icovs_raw, norm_factor)
    expected = icovs_raw.astype(float) * norm_factor[:, None, None] ** 2
    np.testing.assert_allclose(res.icovs, expected, rtol=1e-6)
    assert np.all(res.status == IcovStatus.OK)
    assert res.usable.all()
    assert np.all(res.n_inconsistent == 0)


def test_normalised_icovs_pass_through(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    res = resolve_inverse_variance(
        sources, masks, icovs_raw, norm_factor, icov_units="normalised"
    )
    np.testing.assert_allclose(res.icovs, icovs_raw.astype(float))


def test_raw_icovs_without_norm_factor_raise(rng):
    sources, masks, icovs_raw, _ = _noise_dataset(rng)
    with pytest.raises(ValueError, match="requires norm_factor"):
        resolve_inverse_variance(sources, masks, icovs_raw)


def test_scalar_icov_per_sample_is_broadcast(rng):
    sources, masks, _, norm_factor = _noise_dataset(rng)
    scalar = np.array([1.0, 2.0, 3.0, 4.0])
    res = resolve_inverse_variance(sources, masks, scalar, norm_factor)
    np.testing.assert_allclose(res.icovs[:, 0, 0], scalar * norm_factor**2)
    assert res.icovs.shape == sources.shape


def test_nan_icov_marks_sample_unavailable(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    icovs_raw = icovs_raw.copy()
    icovs_raw[1] = np.nan
    res = resolve_inverse_variance(sources, masks, icovs_raw, norm_factor)
    assert res.status[1] == IcovStatus.UNAVAILABLE
    assert np.all(np.isnan(res.icovs[1]))
    assert not res.usable[1].any()
    np.testing.assert_array_equal(res.available, [True, False, True, True])


def test_missing_icovs_without_fallback_are_unavailable(rng):
    sources, masks, _, norm_factor = _noise_dataset(rng)
    res = resolve_inverse_variance(sources, masks, None, norm_factor)
    assert np.all(res.status == IcovStatus.UNAVAILABLE)
    assert np.all(np.isnan(res.icovs))


def test_zero_icov_pixels_are_excluded_and_flagged(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    icovs_raw = icovs_raw.copy()
    icovs_raw[0, 3, 4] = 0.0  # no information, mask says valid -> inconsistent
    icovs_raw[0, 5, 5] = np.nan  # isolated non-finite pixel
    masks = masks.copy()
    masks[0, 7, 7] = 1  # masked pixel with a valid icov -> just excluded
    res = resolve_inverse_variance(sources, masks, icovs_raw, norm_factor)
    assert res.status[0] == IcovStatus.OK
    for pix in [(3, 4), (5, 5), (7, 7)]:
        assert not res.usable[(0, *pix)]
        assert res.icovs[(0, *pix)] == 0.0
    assert res.n_inconsistent[0] == 2
    merged = res.merged_masks(masks)
    assert merged[0, 3, 4] and merged[0, 5, 5] and merged[0, 7, 7]
    assert merged[0].sum() == 3


def test_merged_masks_keep_dataset_mask_for_unavailable_samples(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    icovs_raw = icovs_raw.copy()
    icovs_raw[2] = np.nan
    masks = masks.copy()
    masks[2, 0, 0] = 1
    res = resolve_inverse_variance(sources, masks, icovs_raw, norm_factor)
    merged = res.merged_masks(masks)
    np.testing.assert_array_equal(merged[2], masks[2].astype(bool))


@pytest.mark.parametrize("bad_value", [NORM_FACTOR_SENTINEL, 0.0, -1.0, np.nan])
def test_invalid_norm_factor(rng, bad_value):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    norm_factor = norm_factor.copy()
    norm_factor[3] = bad_value
    res = resolve_inverse_variance(
        sources, masks, icovs_raw, norm_factor, fallback="mad"
    )
    assert res.status[3] == IcovStatus.INVALID_NORM_FACTOR
    assert np.all(np.isnan(res.icovs[3]))
    assert not valid_norm_factor(norm_factor)[3]
    # The MAD fallback does not rescue a sample with an invalid norm factor.
    assert np.all(res.status[:3] == IcovStatus.OK)


def test_mad_fallback(rng):
    sigma = 0.02
    # 64x64 stamps: ~2800 background pixels, so the MAD sigma is good to ~2 %
    sources, masks, _, norm_factor = _noise_dataset(rng, sigma_norm=sigma, n_pix=64)
    res = resolve_inverse_variance(sources, masks, None, norm_factor, fallback="mad")
    assert np.all(res.status == IcovStatus.MAD_FALLBACK)
    # One uniform value per sample, close to 1 / sigma^2
    per_sample = res.icovs[:, 0, 0]
    np.testing.assert_allclose(
        res.icovs, np.broadcast_to(per_sample[:, None, None], res.icovs.shape)
    )
    np.testing.assert_allclose(per_sample, 1.0 / sigma**2, rtol=0.15)


def test_mad_fallback_respects_masks(rng):
    sources, masks, _, norm_factor = _noise_dataset(rng)
    masks = masks.copy()
    masks[0, :2, :] = 1
    res = resolve_inverse_variance(sources, masks, None, norm_factor, fallback="mad")
    assert not res.usable[0, :2, :].any()
    assert np.all(res.icovs[0, :2, :] == 0.0)


def test_shape_errors(rng):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng)
    with pytest.raises(ValueError, match="masks"):
        resolve_inverse_variance(sources, masks[:, :-1], icovs_raw, norm_factor)
    with pytest.raises(ValueError, match="norm_factor"):
        resolve_inverse_variance(sources, masks, icovs_raw, norm_factor[:-1])
    with pytest.raises(ValueError, match="broadcast"):
        resolve_inverse_variance(sources, masks, icovs_raw[:, :-1], norm_factor)
    with pytest.raises(ValueError, match="icov_units"):
        resolve_inverse_variance(sources, masks, icovs_raw, norm_factor, "e-")
    with pytest.raises(ValueError, match="fallback"):
        resolve_inverse_variance(
            sources, masks, icovs_raw, norm_factor, fallback="median"
        )


def test_unit_check_passes_with_consistent_units(rng, caplog):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng, n=4)
    res = resolve_inverse_variance(sources, masks, icovs_raw, norm_factor)
    ratio = background_variance_ratio(sources, res)
    np.testing.assert_allclose(ratio, 1.0, rtol=0.5)
    with caplog.at_level(logging.WARNING):
        median = check_inverse_variance_units(sources, res)
    assert 0.5 < median < 2.0
    assert "unit check failed" not in caplog.text


def test_unit_check_flags_missing_conversion(rng, caplog):
    sources, masks, icovs_raw, norm_factor = _noise_dataset(rng, n=4)
    # Forgetting the raw -> normalised conversion is off by norm_factor**2
    res = resolve_inverse_variance(
        sources, masks, icovs_raw, norm_factor, icov_units="normalised"
    )
    with caplog.at_level(logging.WARNING):
        median = check_inverse_variance_units(sources, res)
    assert median < 1e-3
    assert "unit check failed" in caplog.text


def test_unit_check_without_noise_model(rng, caplog):
    sources, masks, _, norm_factor = _noise_dataset(rng)
    res = resolve_inverse_variance(sources, masks, None, norm_factor)
    assert np.all(np.isnan(background_variance_ratio(sources, res)))
    with caplog.at_level(logging.WARNING):
        assert np.isnan(check_inverse_variance_units(sources, res))
    assert "no sample with a noise model" in caplog.text
