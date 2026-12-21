"""Unit tests for wf_psf.inference.variable_projection (toy model, no TensorFlow).

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import numpy as np
import pytest
from scipy import optimize, stats

from wf_psf.inference.star_matching import CHI2_FLOAT32_FLOOR
from wf_psf.inference.variable_projection import (
    fisher_errors,
    levenberg_marquardt,
    profile_flux,
    unit_flux_chi2,
)
from wf_psf.tests.test_inference.toy_renderer import ToyRenderer, toy_problem


def test_profile_flux_is_exact_without_noise():
    rng = np.random.default_rng(0)
    p = rng.random((3, 8, 8))
    a = np.array([0.5, 1.0, 2.0])
    w = rng.random((3, 8, 8)) + 0.1
    flux, chi2 = profile_flux(a[:, None, None] * p, w, p)
    np.testing.assert_allclose(flux, a)
    np.testing.assert_allclose(chi2, 0.0, atol=1e-20)


def test_lm_recovers_noiseless_offsets():
    rng = np.random.default_rng(1)
    toy, _, w, zeta_true, flux_true = toy_problem(rng, n=5)
    d = flux_true[:, None, None] * toy.render(zeta_true)
    res = levenberg_marquardt(
        d, w, np.zeros((5, 2)), toy.render, toy.jacobian, tol_chi2=1e-8
    )
    assert res.converged.all()
    np.testing.assert_allclose(res.zeta, zeta_true, atol=1e-6)
    np.testing.assert_allclose(res.flux, flux_true, rtol=1e-6)


def test_lm_matches_scipy_least_squares():
    rng = np.random.default_rng(2)
    toy, d, w, _, _ = toy_problem(rng, n=3)
    res = levenberg_marquardt(
        d, w, np.zeros((3, 2)), toy.render, toy.jacobian, tol_chi2=1e-6
    )
    sigma = fisher_errors(w, res.flux, res.psf, res.jacobian)
    for i in range(3):
        sw = np.sqrt(w[i])

        def residual(theta, i=i, sw=sw):
            p = toy.render(theta[None, 1:])[0]
            return (sw * (d[i] - theta[0] * p)).ravel()

        ref = optimize.least_squares(residual, x0=[1.0, 0.0, 0.0], xtol=1e-12)
        assert abs(ref.x[0] - res.flux[i]) < 0.05 * sigma[i, 0]
        np.testing.assert_array_less(
            np.abs(ref.x[1:] - res.zeta[i]), 0.05 * sigma[i, 1:]
        )
        assert np.sum(ref.fun**2) == pytest.approx(res.chi2[i], rel=1e-6)


def test_fisher_errors_and_chi2_are_calibrated():
    """Pulls ~ N(0, 1) and chi2 ~ chi2(n - 3) over many noisy toy stars."""
    rng = np.random.default_rng(3)
    n = 300
    toy, d, w, zeta_true, flux_true = toy_problem(rng, n=n, sigma_noise=5e-4, dim=24)
    res = levenberg_marquardt(
        d, w, np.zeros((n, 2)), toy.render, toy.jacobian, tol_chi2=1e-4
    )
    sigma = fisher_errors(w, res.flux, res.psf, res.jacobian)
    pulls = np.column_stack([res.flux - flux_true, res.zeta - zeta_true]) / sigma
    assert np.all(np.abs(pulls.mean(axis=0)) < 4 / np.sqrt(n))
    assert np.all(np.abs(pulls.std(axis=0) - 1) < 0.15)
    dof = d[0].size - 3
    p_values = stats.chi2.sf(res.chi2, dof)
    assert stats.kstest(p_values, "uniform").pvalue > 1e-3
    assert abs(np.mean(res.chi2 / dof) - 1) < 4 * np.sqrt(2 / dof / n)


def test_fisher_errors_singular_gives_nan():
    w = np.zeros((1, 4, 4))
    sigma = fisher_errors(w, np.ones(1), np.ones((1, 4, 4)), np.ones((1, 2, 4, 4)))
    assert np.all(np.isnan(sigma))


def test_jacobian_is_evaluated_at_the_returned_parameters():
    """A star stopped by max_iter right after an accepted step gets a fresh Jacobian."""
    rng = np.random.default_rng(7)
    toy, d, w, _, _ = toy_problem(rng, n=3)
    zeta0 = np.full((3, 2), 0.04)
    fresh = levenberg_marquardt(d, w, zeta0, toy.render, toy.jacobian, max_iter=1)
    assert np.any(fresh.zeta != zeta0)
    np.testing.assert_allclose(fresh.jacobian, toy.jacobian(fresh.zeta))
    stale = levenberg_marquardt(
        d, w, zeta0, toy.render, toy.jacobian, max_iter=1, update_jacobian=False
    )
    np.testing.assert_allclose(stale.jacobian, toy.jacobian(zeta0))


def test_zero_iterations_only_evaluates_the_start():
    rng = np.random.default_rng(8)
    toy, d, w, _, _ = toy_problem(rng, n=2)
    zeta0 = np.array([[0.01, 0.0], [0.0, -0.02]])
    res = levenberg_marquardt(d, w, zeta0, toy.render, toy.jacobian, max_iter=0)
    np.testing.assert_array_equal(res.zeta, zeta0)
    np.testing.assert_allclose(res.psf, toy.render(zeta0))
    np.testing.assert_allclose(res.jacobian, toy.jacobian(zeta0))
    assert not res.converged.any() and not res.n_iter.any()


def test_lm_converges_with_float32_renders_and_poor_fit():
    """A large chi2 computed from float32 renders meets the floored stopping rule.

    The model (sigma 1.6 px) does not match the data (sigma 1.8 px), as for a
    poorly modelled star: chi2 ~ 1e4, whose float32 noise exceeds 1e-3.
    """
    rng = np.random.default_rng(6)
    n, noise = 4, 1e-4
    toy32 = ToyRenderer(n, fd_step=1e-3)
    truth = ToyRenderer(n, sigma=1.8)
    zeta_true = rng.uniform(-0.03, 0.03, size=(n, 2))
    d = truth.render(zeta_true) + rng.normal(0.0, noise, size=(n, 32, 32))
    w = np.full(d.shape, 1.0 / noise**2)

    def render32(zeta, idx=None):
        return toy32.render(zeta).astype(np.float32).astype(np.float64)

    def jacobian32(zeta, idx=None):
        out = np.empty((len(zeta), 2, 32, 32))
        for k in range(2):
            e = np.zeros_like(zeta)
            e[:, k] = 1e-3
            out[:, k] = (render32(zeta + e) - render32(zeta - e)) / 2e-3
        return out

    res = levenberg_marquardt(
        d, w, np.zeros((n, 2)), render32, jacobian32, rtol_chi2=CHI2_FLOAT32_FLOOR
    )
    assert np.all(res.chi2 > 1e4)
    assert res.converged.all()
    assert CHI2_FLOAT32_FLOOR == pytest.approx(2 * np.finfo(np.float32).eps)


def test_unit_flux_chi2():
    rng = np.random.default_rng(11)
    d, w, p = rng.random((3, 2, 4, 4))
    flux, chi2 = unit_flux_chi2(d, w, p)
    np.testing.assert_array_equal(flux, np.ones(2))
    np.testing.assert_allclose(chi2, np.sum(w * (d - p) ** 2, axis=(1, 2)))


def test_lm_with_fixed_flux_recovers_offsets():
    """With the flux held at 1, LM fits the offsets of unit-flux stars."""
    rng = np.random.default_rng(12)
    toy = ToyRenderer(5)
    zeta_true = rng.uniform(-0.05, 0.05, size=(5, 2))
    d = toy.render(zeta_true)
    w = np.full(d.shape, 1e8)
    res = levenberg_marquardt(
        d, w, np.zeros((5, 2)), toy.render, toy.jacobian, tol_chi2=1e-10,
        fit_flux=False,
    )  # fmt: skip
    assert res.converged.all()
    np.testing.assert_allclose(res.zeta, zeta_true, atol=1e-6)
    np.testing.assert_array_equal(res.flux, np.ones(5))
    np.testing.assert_allclose(res.chi2, unit_flux_chi2(d, w, res.psf)[1])


def test_lm_with_fixed_flux_never_increases_the_chi2():
    """Steps are accepted only if they lower the unit-flux chi-square."""
    toy, d, w, zeta_true, _ = toy_problem(np.random.default_rng(13))
    zeta0 = zeta_true + 0.03
    start = unit_flux_chi2(d, w, toy.render(zeta0))[1]
    res = levenberg_marquardt(
        d, w, zeta0, toy.render, toy.jacobian, max_iter=3, fit_flux=False
    )
    assert np.all(res.chi2 <= start)
