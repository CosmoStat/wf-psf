"""Unit tests for the matched goodness-of-fit quality metric.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from pathlib import Path

import numpy as np
import pytest

from wf_psf.inference.star_matching import MatchingResult
from wf_psf.quality_control.context import QualityControlContext
from wf_psf.quality_control.metrics.matched_goodness_of_fit import (
    DEFAULT_RESOURCE,
    MatchedGoodnessOfFitMetric,
)
from wf_psf.quality_control.metrics.registry import build_metrics_registry
from wf_psf.quality_control.pipeline import QualityControlPipeline
from wf_psf.tests.test_quality_control.test_utils import PSFDataset

CONFIG = (
    Path(__file__).parents[1]
    / "data"
    / "valid"
    / "quality_control_matched_goodness_of_fit.yaml"
)


def _matching_result(reduced=(1.1, 2.5, 4.0, np.nan), n_valid=(1024, 900, 1000, 0)):
    """A MatchingResult with the given reduced chi-square and usable pixels."""
    n = len(reduced)
    n_valid = np.asarray(n_valid)
    dof = np.where(n_valid > 3, n_valid - 3, np.nan)  # as the matcher returns it
    reduced = np.asarray(reduced, dtype=float)
    chi2 = reduced * dof
    return MatchingResult(
        stamps=np.zeros((n, 32, 32)),
        flux=np.ones(n),
        zeta=np.zeros((n, 2)),
        zeta_init=np.zeros((n, 2)),
        chi2=chi2,
        n_valid=n_valid,
        dof=dof,
        reduced_chi2=reduced,
        p_value=np.full(n, 0.5),
        sigma=np.full((n, 3), 0.01),
        n_iter=np.full(n, 3),
        converged=np.ones(n, dtype=bool),
        fitted=n_valid > 0,
        noise_model=n_valid > 0,
        method="fast",
    )


def _context(result, n=None, key=DEFAULT_RESOURCE):
    dataset = PSFDataset(n_src=len(result) if n is None else n)
    return QualityControlContext(dataset, {key: result})


def test_metric_is_registered():
    assert build_metrics_registry().get("matched_goodness_of_fit") is (
        MatchedGoodnessOfFitMetric
    )


def test_compute_exposes_the_matching_statistics():
    result = _matching_result()
    out = MatchedGoodnessOfFitMetric({}).compute(_context(result))
    assert set(out) == MatchedGoodnessOfFitMetric.diagnostics
    np.testing.assert_array_equal(out["reduced_chi2"], result.reduced_chi2)
    np.testing.assert_array_equal(out["chi2"], result.chi2)
    np.testing.assert_array_equal(out["dof"], [1021, 897, 997, np.nan])
    np.testing.assert_array_equal(out["n_valid"], [1024, 900, 1000, 0])
    assert all(v.dtype == float for v in out.values())


def test_dof_is_nan_where_the_chi2_is_undefined():
    """A result holding n_valid - 3 <= 0 (e.g. saved by an earlier version) gives NaN.

    Otherwise a policy such as ``dof < 2000`` would retain a star without a
    noise model.
    """
    result = _matching_result(reduced=(1.1, np.nan, np.nan), n_valid=(1024, 3, 0))
    result.chi2 = np.array([1.1 * 1021, 0.5, np.nan])  # 3 pixels: finite chi2
    result.dof = result.n_valid - 3  # integers: 1021, 0, -3
    dataset = PSFDataset(n_src=3)
    dataset.icovs = np.ones((3, 32, 32))
    out = MatchedGoodnessOfFitMetric({}).compute(
        QualityControlContext(dataset, {DEFAULT_RESOURCE: result})
    )
    np.testing.assert_array_equal(out["dof"], [1021, np.nan, np.nan])
    assert np.isnan(out["relative_model_error"][1:]).all()


def test_model_flux_masked_fraction():
    """Fraction of the matched model's flux on masked pixels, NaN for an empty model."""
    result = _matching_result()
    stamps = np.zeros((4, 32, 32))
    stamps[:3, 15:17, 15:17] = 1.0  # 4 core pixels of equal flux
    stamps[:3, 0, 0] = 4.0  # as much flux again in a corner
    result.stamps = 2.5 * stamps  # the flux scale cancels
    dataset = PSFDataset(n_src=4)
    dataset.masks[1, 15, 15] = True  # 1/8 of the flux
    dataset.masks[2, 15:17, 15:17] = True  # the whole core: 1/2
    ctx = QualityControlContext(dataset, {DEFAULT_RESOURCE: result})
    out = MatchedGoodnessOfFitMetric({}).compute(ctx)["model_flux_masked_fraction"]
    np.testing.assert_allclose(out[:3], [0.0, 0.125, 0.5])
    assert np.isnan(out[3])  # model stamp sums to zero


def test_snr_and_relative_model_error():
    """Optimal S/N over usable pixels; excess chi-square relative to it."""
    reduced = (1.1, 2.5, 0.9, np.nan)
    result = _matching_result(reduced=reduced)
    stamps = np.zeros((4, 32, 32))
    stamps[:, 15:17, 15:17] = 3.0  # 4 core pixels
    result.stamps = stamps
    dataset = PSFDataset(n_src=4)
    dataset.icovs = np.full((4, 32, 32), 4.0)
    dataset.icovs[1, 15, 15] = np.nan  # not usable
    dataset.masks[1, 15, 16] = True  # masked
    ctx = QualityControlContext(dataset, {DEFAULT_RESOURCE: result})
    out = MatchedGoodnessOfFitMetric({}).compute(ctx)
    # sqrt(n_core * icov * 3**2): 4 usable core pixels, 2 for star 1
    expected_snr = np.sqrt(np.array([4, 2, 4]) * 4.0 * 9.0)
    np.testing.assert_allclose(out["snr"][:3], expected_snr)
    excess = (np.array(reduced[:3]) - 1.0) * result.dof[:3]
    np.testing.assert_allclose(
        out["relative_model_error"][:3],
        [np.sqrt(excess[0]) / expected_snr[0], np.sqrt(excess[1]) / expected_snr[1], 0],
    )  # chi2 < dof: no excess
    # No noise model: both undefined.
    assert np.isnan(out["snr"][3]) and np.isnan(out["relative_model_error"][3])


def test_snr_is_undefined_without_inverse_variance():
    out = MatchedGoodnessOfFitMetric({}).compute(_context(_matching_result()))
    assert np.isnan(out["snr"]).all()
    assert np.isnan(out["relative_model_error"]).all()


def test_custom_resource_variant():
    result = _matching_result()
    ctx = _context(result, key="star_matching.exact")
    out = MatchedGoodnessOfFitMetric({"resource": "star_matching.exact"}).compute(ctx)
    np.testing.assert_array_equal(out["p_value"], result.p_value)


def test_wrong_resource_type_raises():
    ctx = QualityControlContext(PSFDataset(n_src=4), {DEFAULT_RESOURCE: np.zeros(4)})
    with pytest.raises(TypeError, match="MatchingResult"):
        MatchedGoodnessOfFitMetric({}).compute(ctx)


def test_misaligned_result_raises():
    with pytest.raises(ValueError, match="aligned"):
        MatchedGoodnessOfFitMetric({}).compute(_context(_matching_result(), n=5))


def test_pipeline_rejects_poor_fits_and_missing_noise_models():
    pipeline = QualityControlPipeline(CONFIG)
    result = pipeline.run(
        PSFDataset(n_src=4), provided_resources={DEFAULT_RESOURCE: _matching_result()}
    )
    # reduced chi2 1.1 and 2.5 kept; 4.0 rejected; NaN (no noise model) rejected
    np.testing.assert_array_equal(result.valid_mask, [True, True, False, False])
    np.testing.assert_array_equal(
        result.metrics["matched_goodness_of_fit"]["reduced_chi2"][:3], [1.1, 2.5, 4.0]
    )


def test_pipeline_requires_the_matching_result():
    """No resource preparer for star_matching yet: the caller must provide it."""
    with pytest.raises(KeyError, match="No resource preparer"):
        QualityControlPipeline(CONFIG).run(PSFDataset(n_src=4))
