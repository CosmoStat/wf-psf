"""Unit tests for wf_psf.inference.star_matching.

The first part tests the configuration and the fast-mode surrogate on a toy
model (a translated Gaussian); the solver itself is tested in
``variable_projection_test.py``. The second part matches stars rendered by a
small ``physical_poly`` model.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import copy
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import tensorflow as tf

from wf_psf.inference.star_matching import (
    TIP_TILT_INDICES,
    FourierShiftRenderer,
    MatchingConfig,
    MatchingResult,
    RenormalisedRenderer,
    StarMatcher,
    ZernikeOffsetRenderer,
    _chi2_statistics,
    _model_has_tip_tilt,
    estimate_shift_matrix,
    generate_matched_psf_models,
)
from wf_psf.inference.variable_projection import fisher_errors, levenberg_marquardt
from wf_psf.tests.test_inference.toy_renderer import TOY_M, ToyRenderer, toy_problem
from wf_psf.utils.read_config import RecursiveNamespace


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_matching_config_defaults_and_mapping():
    cfg = MatchingConfig()
    assert cfg.method == "exact" and cfg.anchors == 2 and cfg.polish_max_iter == 3
    assert cfg.polish_tol_chi2 == pytest.approx(1e-3)
    assert cfg.jacobian == "finite_difference"
    assert MatchingConfig.from_mapping(None) == cfg
    assert MatchingConfig.from_mapping(cfg) is cfg
    cfg2 = MatchingConfig.from_mapping({"method": "exact", "batch_size": 4})
    assert cfg2.method == "exact" and cfg2.batch_size == 4
    cfg3 = MatchingConfig.from_mapping(RecursiveNamespace(method="exact", anchors=1))
    assert cfg3.anchors == 1
    cfg4 = MatchingConfig(shift_matrix=[[0, 6.8], [6.8, 0]])
    assert np.allclose(cfg4.shift_matrix, TOY_M)


@pytest.mark.parametrize(
    "values, match",
    [
        ({"method": "adam"}, "method"),
        ({"init": "random"}, "init"),
        ({"jacobian": "autodiff"}, "jacobian"),
        ({"anchors": 0}, "anchors"),
        ({"polish_max_iter": -1}, "polish_max_iter"),
        ({"tol_chi2": 0.0}, "tol_chi2"),
        ({"shift_matrix": [1.0, 2.0]}, "shift_matrix"),
        ({"unknown_key": 1}, "Unknown matching configuration keys"),
    ],
)
def test_matching_config_validation(values, match):
    with pytest.raises(ValueError, match=match):
        MatchingConfig.from_mapping(values)


# --------------------------------------------------------------------------- #
# Fast-mode surrogate
# --------------------------------------------------------------------------- #
def test_fourier_shift_renderer_reproduces_translation():
    toy = ToyRenderer(2)
    zeta0 = np.array([[0.01, -0.02], [0.0, 0.03]])
    fast = FourierShiftRenderer(
        toy.render_oversampled(zeta0), zeta0, TOY_M, toy.output_Q
    )
    idx = np.arange(2)
    np.testing.assert_allclose(fast.render(zeta0, idx), toy.render(zeta0), atol=1e-12)
    zeta = zeta0 + np.array([[0.03, 0.01], [-0.02, 0.04]])  # shifts of ~0.1-0.3 px
    np.testing.assert_allclose(fast.render(zeta, idx), toy.render(zeta), atol=1e-6)
    np.testing.assert_allclose(
        fast.jacobian(zeta, idx), toy.jacobian(zeta), rtol=1e-3, atol=1e-6
    )


def test_estimate_shift_matrix_recovers_toy_matrix():
    toy = ToyRenderer(3)
    zeta0 = np.array([[0.0, 0.0], [0.02, -0.01], [-0.03, 0.02]])
    # The toy Jacobian uses a small step (1e-4 um): the central-difference bias
    # is O(step^2 / sigma_psf^2).
    m = estimate_shift_matrix(toy, toy.render_oversampled(zeta0), zeta0)
    np.testing.assert_allclose(m, TOY_M, atol=1e-3)


def test_lm_on_fourier_surrogate_reaches_exact_optimum():
    rng = np.random.default_rng(4)
    toy, d, w, _, _ = toy_problem(rng, n=4)
    zeta0 = np.zeros((4, 2))
    fast = FourierShiftRenderer(
        toy.render_oversampled(zeta0), zeta0, TOY_M, toy.output_Q
    )
    res_fast = levenberg_marquardt(
        d, w, zeta0, fast.render, fast.jacobian, tol_chi2=1e-6
    )
    res_exact = levenberg_marquardt(
        d, w, zeta0, toy.render, toy.jacobian, tol_chi2=1e-6
    )
    sigma = fisher_errors(w, res_exact.flux, res_exact.psf, res_exact.jacobian)
    np.testing.assert_array_less(
        np.abs(res_fast.zeta - res_exact.zeta), 0.05 * sigma[:, 1:]
    )


def test_model_has_tip_tilt_rule():
    class Stub:
        def __init__(self, data):
            self.data = data

    on = RecursiveNamespace(correct_centroids=True)
    off = RecursiveNamespace(correct_centroids=False)
    assert _model_has_tip_tilt(Stub({"positions": 1, "sources": 1}), on)
    assert not _model_has_tip_tilt(Stub({"positions": 1}), on)
    assert not _model_has_tip_tilt(Stub({"positions": 1, "sources": 1}), off)
    assert not _model_has_tip_tilt(object(), on)


def test_matching_result_star_centres():
    """First moment of each matched stamp as (x, y) = (column, row); the flux
    cancels; NaN for a stamp without net flux."""
    yy, xx = np.mgrid[:32, :32].astype(float)
    star = np.exp(-((xx - 16.4) ** 2 + (yy - 15.3) ** 2) / (2 * 1.5**2))
    stamps = np.stack(
        [star, -2.0 * star, np.zeros_like(star), np.full_like(star, np.nan)]
    )
    n = len(stamps)
    nan = np.full(n, np.nan)
    result = MatchingResult(
        stamps=stamps,
        flux=nan,
        zeta=np.zeros((n, 2)),
        zeta_init=np.zeros((n, 2)),
        chi2=nan,
        n_valid=np.zeros(n, dtype=int),
        dof=nan,
        reduced_chi2=nan,
        p_value=nan,
        sigma=np.zeros((n, 3)),
        n_iter=np.zeros(n, dtype=int),
        converged=np.ones(n, dtype=bool),
        fitted=np.ones(n, dtype=bool),
        noise_model=np.ones(n, dtype=bool),
        method="exact",
    )

    centroids = result.star_centres()

    assert centroids.shape == (n, 2)
    np.testing.assert_allclose(centroids[:2], [[16.4, 15.3]] * 2, atol=1e-9)
    assert np.isnan(centroids[2:]).all()


def test_chi2_statistics_are_nan_without_degrees_of_freedom():
    """dof, reduced chi2 and p-value are NaN without a chi2 or with n_valid <= 3."""
    chi2 = np.array([1030.0, 0.5, np.nan])
    dof, reduced, p_value = _chi2_statistics(chi2, np.array([1024, 3, 0]))
    np.testing.assert_array_equal(dof, [1021, np.nan, np.nan])
    assert reduced[0] == pytest.approx(1030.0 / 1021) and 0 < p_value[0] < 1
    assert np.isnan(reduced[1:]).all() and np.isnan(p_value[1:]).all()


def test_matcher_rejects_models_without_hooks():
    with pytest.raises(TypeError, match="required for matching"):
        StarMatcher(object(), model_params=RecursiveNamespace())


# --------------------------------------------------------------------------- #
# Integration with a small physical_poly model
# --------------------------------------------------------------------------- #
POSITIONS = np.array([[150.0, 250.0], [500.0, 520.0], [820.0, 330.0]], np.float32)
ZETA_TRUE = np.array([[0.02, -0.03], [-0.04, 0.01], [0.0, 0.05]])
FLUX_TRUE = np.array([0.98, 1.02, 1.0])
SIGMA_NOISE = 2e-4


@pytest.fixture(scope="module")
def small_model():
    from wf_psf.psf_models import psf_models
    from wf_psf.tests.conftest import training_config

    params = copy.deepcopy(training_config.model_params)
    params.model_name = "physical_poly"
    params.n_bins_lambda = 4
    params.use_prior = True
    params.correct_centroids = False
    params.add_ccd_misalignments = False
    params.reference_shifts = ["-1/3", "-1/3"]
    params.LP_filter_length = 2
    params.interpolation_type = None  # exact position lookup
    params.interpolation_args = None
    data = {"positions": POSITIONS, "zernike_prior": np.zeros((3, 3), np.float32)}
    model = psf_models.get_psf_model(params, training_config.training_hparams, data)
    return model, params


@pytest.fixture(scope="module")
def synthetic_stars(small_model):
    model, params = small_model
    wl = np.linspace(550.0, 900.0, 20)
    seds = np.stack([np.column_stack([wl, np.ones_like(wl)])] * 3)
    renderer = StarMatcher(model, params)._renderer(POSITIONS, seds)
    clean = FLUX_TRUE[:, None, None] * renderer.render(ZETA_TRUE, np.arange(3))
    rng = np.random.default_rng(5)
    sources = clean + rng.normal(0.0, SIGMA_NOISE, clean.shape)
    icovs = np.full(clean.shape, 1.0 / SIGMA_NOISE**2)
    return sources, icovs, seds


@pytest.fixture(scope="module")
def exact_and_fast(small_model, synthetic_stars):
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    out = {}
    for method in ("exact", "fast"):
        matcher = StarMatcher(model, params, {"method": method, "batch_size": 2})
        out[method] = matcher.match(
            sources, POSITIONS, seds, icovs=icovs, zeta_init=np.zeros((3, 2))
        )
    return out


@pytest.mark.parametrize("method", ["exact", "fast"])
def test_matcher_recovers_synthetic_stars(exact_and_fast, method):
    res = exact_and_fast[method]
    assert res.converged.all() and res.fitted.all() and res.noise_model.all()
    np.testing.assert_array_less(np.abs(res.zeta - ZETA_TRUE), 5 * res.sigma[:, 1:])
    np.testing.assert_array_less(np.abs(res.flux - FLUX_TRUE), 5 * res.sigma[:, 0])
    assert np.all(np.abs(res.reduced_chi2 - 1) < 0.25)
    assert np.all(res.dof == 32 * 32 - 3)
    assert np.all((res.p_value > 0) & (res.p_value < 1))


def test_fast_mode_agrees_with_exact_mode(exact_and_fast):
    """Fast mode reaches the exact optimum: parameters, errors, chi2 and stamps.

    Measured on these stars: flux within 0.001 sigma, tip/tilt within
    0.02 sigma, Fisher errors within 1e-5 (relative), stamps within 0.012 of
    the pixel noise.
    """
    exact, fast = exact_and_fast["exact"], exact_and_fast["fast"]
    np.testing.assert_array_less(
        np.abs(fast.flux - exact.flux), 0.1 * exact.sigma[:, 0]
    )
    np.testing.assert_array_less(
        np.abs(fast.zeta - exact.zeta), 0.1 * exact.sigma[:, 1:]
    )
    np.testing.assert_allclose(fast.sigma, exact.sigma, rtol=1e-3)
    np.testing.assert_allclose(fast.chi2, exact.chi2, atol=0.05)
    # The matched stamps, which go into the validation products, differ by
    # less than a tenth of the pixel noise.
    assert np.abs(fast.stamps - exact.stamps).max() < 0.1 * SIGMA_NOISE
    assert fast.shift_matrix is not None and exact.shift_matrix is None
    # Tip/tilt index 1 moves columns, index 2 moves rows (positive scale).
    assert fast.shift_matrix[1, 0] > 1 and fast.shift_matrix[0, 1] > 1
    assert np.all(np.abs(np.diag(fast.shift_matrix)) < 0.1 * fast.shift_matrix[1, 0])


# --------------------------------------------------------------------------- #
# Analytic Jacobian (hand-written JVP, `jacobian: analytic`)
# --------------------------------------------------------------------------- #
ANALYTIC = {"jacobian": "analytic"}


def _fd_errors(renderer, zeta, analytic, steps):
    """Max |J_fd - J_analytic| / max |J_analytic| for each finite-difference step."""
    idx, scale, errors = np.arange(len(zeta)), np.abs(analytic).max(), []
    for step in steps:
        renderer.fd_step = step
        fd = renderer.finite_difference_jacobian(zeta, idx)
        errors.append(np.abs(fd - analytic).max() / scale)
    return errors


def test_analytic_jacobian_matches_finite_differences(small_model, synthetic_stars):
    model, params = small_model
    renderer = StarMatcher(model, params, ANALYTIC)._renderer(
        POSITIONS, synthetic_stars[2]
    )
    idx = np.arange(3)
    out = renderer._run(renderer._jvp_fn, ZETA_TRUE, idx)
    psf = renderer.render(ZETA_TRUE, idx)
    # Same forward model as the PSF layer, to float32 precision.
    assert np.abs(out[:, 0] - psf).max() < 1e-6 * psf.max()
    analytic = renderer.jacobian(ZETA_TRUE, idx)
    np.testing.assert_array_equal(analytic, out[:, 1:])
    coarse, fine = _fd_errors(renderer, ZETA_TRUE, analytic, (1e-2, 1e-3))
    assert fine < 1e-3
    assert coarse > 30 * fine  # central differences converge to it as step**2


def test_analytic_jacobian_matches_autodiff(small_model, synthetic_stars):
    """The hand-written JVP equals TensorFlow's derivative of the model's PSF layer.

    A reference independent of the finite differences: forward-mode automatic
    differentiation of ``tf_batch_poly_PSF`` itself, the layer that renders the
    stamps, with no step to choose. The agreement is limited by float32
    round-off only (measured: below 1e-7 of the peak derivative, against 5e-5
    for central differences at the production step).
    """
    model, params = small_model
    renderer = StarMatcher(model, params, ANALYTIC)._renderer(
        POSITIONS, synthetic_stars[2]
    )
    analytic = renderer.jacobian(ZETA_TRUE, np.arange(3))
    zmaps = tf.stack([model.zernike_maps[k] for k in TIP_TILT_INDICES])
    zeta = tf.constant(ZETA_TRUE, tf.float32)
    columns = []
    for k in range(2):
        # The stars are rendered independently, so one tangent along zeta_k
        # for every star gives each star's own derivative.
        tangent = np.zeros(ZETA_TRUE.shape, np.float32)
        tangent[:, k] = 1.0
        with tf.autodiff.ForwardAccumulator(zeta, tf.constant(tangent)) as acc:
            opd = renderer._opd0 + tf.einsum("bk,kij->bij", zeta, zmaps)
            psf = model.tf_batch_poly_PSF([opd, renderer._packed])
        columns.append(acc.jvp(psf).numpy())
    autodiff = np.stack(columns, axis=1).astype(np.float64)
    scale = np.abs(analytic).max(axis=(1, 2, 3), keepdims=True)
    assert np.all(np.abs(autodiff - analytic) / scale < 1e-5)


def test_analytic_jacobian_with_different_wavelength_bins(small_model, synthetic_stars):
    """Stars that do not share the wavelength bins are differentiated one by one."""
    model, params = small_model
    shared = StarMatcher(model, params, ANALYTIC)._renderer(
        POSITIONS, synthetic_stars[2]
    )
    packed = shared._packed.numpy()
    packed[1, :, 1] *= 1.03  # other wavelengths for the second star
    renderer = ZernikeOffsetRenderer(
        model,
        tf.constant(POSITIONS),
        tf.constant(packed),
        jvp_fn=shared._jvp_fn,
        render_fn=shared._render_fn,
        oversampled_fn=shared._oversampled_fn,
    )
    assert shared._shared_bins and not renderer._shared_bins
    analytic = renderer.jacobian(ZETA_TRUE, np.arange(3))
    (error,) = _fd_errors(renderer, ZETA_TRUE, analytic, (1e-3,))
    assert error < 1e-3
    assert (
        np.abs(analytic[1] - shared.jacobian(ZETA_TRUE, np.arange(3))[1]).max() > 1e-3
    )


def test_exact_mode_with_either_jacobian(small_model, synthetic_stars, exact_and_fast):
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    config = {"method": "exact", "batch_size": 2, **ANALYTIC}
    analytic = StarMatcher(model, params, config).match(
        sources, POSITIONS, seds, icovs=icovs, zeta_init=np.zeros((3, 2))
    )
    fd = exact_and_fast["exact"]  # default: finite differences
    assert analytic.converged.all()
    np.testing.assert_array_less(
        np.abs(fd.zeta - analytic.zeta), 0.01 * analytic.sigma[:, 1:]
    )
    np.testing.assert_allclose(fd.chi2, analytic.chi2, rtol=1e-6)
    np.testing.assert_allclose(fd.sigma, analytic.sigma, rtol=1e-3)


def test_analytic_jacobian_falls_back_for_other_psf_layers(small_model, caplog):
    model, params = small_model
    stub = SimpleNamespace(
        predict_opd=model.predict_opd,
        zernike_maps=model.zernike_maps,
        tf_batch_poly_PSF=lambda inputs: inputs[0],
        obscurations=model.obscurations,
        output_Q=model.output_Q,
        output_dim=model.output_dim,
    )
    with caplog.at_level(logging.WARNING):
        matcher = StarMatcher(stub, params, ANALYTIC)
    assert matcher._jvp_fn is None
    assert "Using finite differences" in caplog.text


def test_stars_without_noise_model(small_model, synthetic_stars):
    """No icov: MAD-weighted fit, no statistics. Zero icov: no information, not fitted."""
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    icovs = icovs.copy()
    icovs[1] = np.nan  # unavailable
    icovs[2] = 0.0  # no information on any pixel
    res = StarMatcher(model, params, {"method": "exact"}).match(
        sources, POSITIONS, seds, icovs=icovs, zeta_init=np.zeros((3, 2))
    )
    np.testing.assert_array_equal(res.fitted, [True, True, False])
    np.testing.assert_array_equal(res.noise_model, [True, False, False])
    assert np.isfinite(res.chi2[0]) and np.isnan(res.chi2[1:]).all()
    assert np.isnan(res.reduced_chi2[1:]).all() and np.isnan(res.flux[2])
    assert np.isnan(res.dof[1:]).all() and np.isnan(res.p_value[1:]).all()
    np.testing.assert_array_equal(res.n_valid, [32 * 32, 0, 0])
    assert np.all(np.isfinite(res.stamps))
    assert np.abs(res.zeta[1] - ZETA_TRUE[1]).max() < 0.005
    np.testing.assert_array_equal(res.zeta[2], [0.0, 0.0])


def test_generate_matched_psf_models_converts_raw_icovs(
    small_model, synthetic_stars, exact_and_fast
):
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    norm_factor = np.array([1.0e4, 5.0e4, 2.0e5])
    dataset = {
        "positions": POSITIONS,
        "seds": seds,
        "images": sources,
        "masks": np.zeros(sources.shape, np.int8),
        "icovs": icovs / norm_factor[:, None, None] ** 2,  # raw units
        "norm_factor": norm_factor,
    }
    res = generate_matched_psf_models(
        dataset,
        psf_model=model,
        model_params=params,
        matching_config={"method": "exact"},
        zeta_init=np.zeros((3, 2)),
    )
    np.testing.assert_allclose(res.chi2, exact_and_fast["exact"].chi2, rtol=1e-6)
    np.testing.assert_allclose(res.zeta, exact_and_fast["exact"].zeta, atol=1e-9)


def test_matcher_checks_stamp_size(small_model, synthetic_stars):
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    with pytest.raises(ValueError, match="output_dim"):
        StarMatcher(model, params).match(sources[:, :-1, :-1], POSITIONS, seds)


def test_auto_init_uses_moments_without_model_tip_tilt(small_model, synthetic_stars):
    model, params = small_model
    sources, _, _ = synthetic_stars
    zeta0 = StarMatcher(model, params).initial_offsets(
        sources, np.zeros(sources.shape, bool)
    )
    # No tip/tilt in the model (correct_centroids is False): start from moments.
    # They are biased by the (random) aberrations, so only check the scale.
    assert zeta0.shape == (3, 2)
    assert np.all(np.isfinite(zeta0)) and np.abs(zeta0).max() < 0.3
    assert np.any(zeta0 != 0)


def test_inference_config_path_uses_its_matching_block(monkeypatch, small_model):
    import wf_psf.inference.star_matching as sm

    model, params = small_model
    captured = {}

    def fake_loader(path, view):
        captured["path"] = path
        return model, params, None, RecursiveNamespace(method="exact", batch_size=3)

    def fake_match(self, *args, **kwargs):
        captured["config"] = self.config
        return "result"

    monkeypatch.setattr(sm, "_load_model_from_inference_config", fake_loader)
    monkeypatch.setattr(sm.StarMatcher, "match", fake_match)
    dataset = {
        "positions": POSITIONS,
        "seds": np.zeros((3, 5, 2)),
        "sources": np.zeros((3, 32, 32)),
    }
    out = generate_matched_psf_models(dataset, inference_config_path="inf.yaml")
    assert out == "result" and captured["path"] == "inf.yaml"
    assert captured["config"].method == "exact" and captured["config"].batch_size == 3
    with pytest.raises(ValueError, match="psf_model or inference_config_path"):
        generate_matched_psf_models(dataset)


# --------------------------------------------------------------------------- #
# Fit weights and flux of a training loss
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "values, match",
    [({"weights": "loss"}, "weights"), ({"flux": "free"}, "flux")],
)
def test_matching_config_rejects_unknown_weights_and_flux(values, match):
    with pytest.raises(ValueError, match=match):
        MatchingConfig(**values)


def test_matching_config_maximum_likelihood_flag():
    assert MatchingConfig().maximum_likelihood
    assert not MatchingConfig(weights="uniform").maximum_likelihood
    assert not MatchingConfig(flux="renormalised").maximum_likelihood


def test_renormalised_renderer_sums_to_one_and_has_the_right_jacobian():
    rng = np.random.default_rng(21)
    toy = ToyRenderer(3)
    pixels = rng.random((3, 32, 32)) > 0.3
    model = RenormalisedRenderer(toy, pixels)
    zeta, idx = rng.uniform(-0.03, 0.03, size=(3, 2)), np.arange(3)
    p = model.render(zeta, idx)
    np.testing.assert_allclose(np.sum(np.where(pixels, p, 0), axis=(1, 2)), 1.0)
    h = 1e-5
    numeric = np.stack(
        [
            (model.render(zeta + h * e, idx) - model.render(zeta - h * e, idx))
            / (2 * h)
            for e in np.eye(2)[:, None, :]
        ],
        axis=1,
    )
    analytic = model.jacobian(zeta, idx)
    assert np.abs(analytic - numeric).max() < 1e-4 * np.abs(numeric).max()


@pytest.mark.parametrize("flux", ["fitted", "fixed", "renormalised"])
def test_matcher_with_uniform_weights(small_model, synthetic_stars, flux):
    """The training-loss fits find the offsets; the statistics stay inverse-variance."""
    model, params = small_model
    sources, icovs, seds = synthetic_stars
    masks = np.zeros(sources.shape, dtype=bool)
    masks[:, :4, :] = True  # some masked pixels for the renormalisation
    # Data normalised as the loss assumes: unit flux, or unit sum over the
    # unmasked pixels.
    scale = FLUX_TRUE.copy()
    if flux == "renormalised":
        clean = (
            StarMatcher(model, params)
            ._renderer(POSITIONS, seds)
            .render(ZETA_TRUE, np.arange(3))
        )
        scale *= np.sum(np.where(masks, 0.0, clean), axis=(1, 2))
    if flux != "fitted":
        sources = sources / scale[:, None, None]
        icovs = icovs * scale[:, None, None] ** 2
    ml = StarMatcher(model, params, {"batch_size": 2}).match(
        sources, POSITIONS, seds, icovs=icovs, masks=masks,
        zeta_init=np.zeros((3, 2)),
    )  # fmt: skip
    res = StarMatcher(
        model, params, {"batch_size": 2, "weights": "uniform", "flux": flux}
    ).match(
        sources, POSITIONS, seds, icovs=icovs, masks=masks,
        zeta_init=np.zeros((3, 2)),
    )  # fmt: skip
    assert res.converged.all()
    np.testing.assert_allclose(res.zeta, ZETA_TRUE, atol=1e-3)
    # Statistics of the inverse-variance fit at the fitted tip/tilt.
    expected_flux = FLUX_TRUE if flux == "fitted" else FLUX_TRUE / scale
    np.testing.assert_allclose(res.flux, expected_flux, rtol=5e-3)
    assert np.all(res.chi2 >= ml.chi2 * (1 - 1e-6))
    np.testing.assert_allclose(res.chi2, ml.chi2, rtol=0.05)
    np.testing.assert_allclose(
        res.chi2, np.sum(icovs * (~masks) * (sources - res.stamps) ** 2, axis=(1, 2)),
        rtol=1e-6,
    )  # fmt: skip
    assert np.isnan(res.sigma).all()
