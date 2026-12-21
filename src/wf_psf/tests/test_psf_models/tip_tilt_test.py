"""Tests of the per-star tip/tilt of the physical model.

Covers the least-squares Zernike projection over the obscured pupil, the
masked tip/tilt of the parametric field, and the ``physical_poly`` methods that
read, set and transfer each star's tip/tilt.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import copy

import numpy as np
import pytest
import tensorflow as tf

from wf_psf.inference.star_matching import StarMatcher
from wf_psf.psf_models import psf_models
from wf_psf.psf_models.tf_modules.tf_layers import TFPolynomialZernikeField
from wf_psf.psf_models.zernike_projection import (
    TIP_TILT_INDICES,
    ObscuredZernikeProjector,
)
from wf_psf.utils.utils import decompose_tf_obscured_opd_basis

POSITIONS = np.array([[150.0, 250.0], [500.0, 520.0], [820.0, 330.0]], np.float32)
PUPIL = 128


@pytest.fixture(scope="module")
def pupil_basis():
    maps = psf_models.generate_zernike_maps_3d(15, PUPIL).numpy()
    obscurations = psf_models.tf_obscurations(PUPIL, N_filter=2).numpy()
    return maps, obscurations


# --------------------------------------------------------------------------- #
# Projection
# --------------------------------------------------------------------------- #
def test_projection_recovers_known_coefficients(pupil_basis):
    maps, obscurations = pupil_basis
    rng = np.random.default_rng(0)
    coeffs = rng.normal(0.0, 0.05, 15)
    wavefront = np.tensordot(coeffs, maps, axes=1)
    projector = ObscuredZernikeProjector(maps, obscurations)
    np.testing.assert_allclose(projector.coefficients(wavefront), coeffs, atol=1e-10)
    # Values where the pupil is dark do not matter.
    dark = np.real(obscurations) == 0.0
    noisy = wavefront + dark * rng.normal(0.0, 1.0, wavefront.shape)
    np.testing.assert_allclose(projector.coefficients(noisy), coeffs, atol=1e-10)


def test_projection_is_the_fixed_point_of_the_iterative_algorithm(pupil_basis):
    """The iterative algorithm, fed the pupil-masked wavefront, converges to it."""
    maps, obscurations = pupil_basis
    rng = np.random.default_rng(1)
    pupil = np.real(obscurations)
    wavefront = np.tensordot([0.0, 0.05, -0.03], maps[:3], axes=1) + rng.normal(
        0.0, 0.05, maps.shape[1:]
    )
    projector = ObscuredZernikeProjector(maps[:3], obscurations)
    iterative = decompose_tf_obscured_opd_basis(
        tf.constant(pupil * wavefront, tf.float32), tf.constant(obscurations),
        tf.constant(maps[:3], tf.float32), n_zernike=3, iters=40,
    )  # fmt: skip
    np.testing.assert_allclose(projector.coefficients(wavefront), iterative, atol=1e-5)


def test_projection_batches_and_subtracts(pupil_basis):
    maps, obscurations = pupil_basis
    rng = np.random.default_rng(2)
    coeffs = rng.normal(0.0, 0.05, (2, 4, 15))
    wavefronts = np.tensordot(coeffs, maps, axes=1)
    projector = ObscuredZernikeProjector(maps, obscurations)
    fitted = projector.coefficients(wavefronts)
    assert fitted.shape == (2, 4, 15)
    cleaned = projector.subtract(wavefronts, fitted, TIP_TILT_INDICES)
    left = projector.coefficients(cleaned)
    np.testing.assert_allclose(left[..., list(TIP_TILT_INDICES)], 0.0, atol=1e-10)
    np.testing.assert_allclose(left[..., 3:], coeffs[..., 3:], atol=1e-10)


def test_projection_checks_shapes(pupil_basis):
    maps, obscurations = pupil_basis
    with pytest.raises(ValueError, match="do not match"):
        ObscuredZernikeProjector(maps[:, :-1], obscurations)


# --------------------------------------------------------------------------- #
# Masked Zernikes of the parametric field
# --------------------------------------------------------------------------- #
def test_masked_zernikes_are_never_produced_nor_fitted():
    layer = TFPolynomialZernikeField(
        x_lims=[0, 1e3], y_lims=[0, 1e3], random_seed=3, n_zernikes=6, d_max=2,
        masked_zernikes=TIP_TILT_INDICES,
    )  # fmt: skip
    pos = tf.constant(POSITIONS)
    np.testing.assert_array_equal(layer.get_coeff_matrix().numpy()[1:3], 0.0)
    # Rows 1 and 2 are not frozen: an optimiser could make them non-zero.
    layer.coeff_mat.assign_add(tf.ones_like(layer.coeff_mat))
    with tf.GradientTape() as tape:
        out = layer(pos)
        total = tf.reduce_sum(out)
    grad = tape.gradient(total, layer.coeff_mat).numpy()
    np.testing.assert_array_equal(out.numpy()[:, 1:3], 0.0)
    np.testing.assert_array_equal(grad[1:3], 0.0)
    assert np.all(grad[[0, 3, 4, 5]] != 0.0)
    layer.assign_coeff_matrix(np.ones((6, 6), np.float32))
    np.testing.assert_array_equal(layer.get_coeff_matrix().numpy()[1:3], 0.0)


def test_masked_zernikes_are_checked():
    with pytest.raises(ValueError, match="masked_zernikes"):
        TFPolynomialZernikeField(
            x_lims=[0, 1], y_lims=[0, 1], n_zernikes=3, masked_zernikes=(3,)
        )


# --------------------------------------------------------------------------- #
# physical_poly per-star tip/tilt
# --------------------------------------------------------------------------- #
def _build(fit_tip_tilt=True, prior=True):
    from wf_psf.tests.conftest import training_config

    params = copy.deepcopy(training_config.model_params)
    params.model_name = "physical_poly"
    params.n_bins_lambda = 4
    params.use_prior = prior
    params.correct_centroids = False
    params.add_ccd_misalignments = False
    params.LP_filter_length = 2
    params.interpolation_type = None
    params.interpolation_args = None
    params.param_hparams.fit_tip_tilt = fit_tip_tilt
    data = {"positions": POSITIONS, "zernike_prior": np.zeros((3, 3), np.float32)}
    model = psf_models.get_psf_model(params, training_config.training_hparams, data)
    return model, params


@pytest.fixture
def model_with_dd_tip_tilt():
    """A model whose non-parametric features hold some tip/tilt (about 0.1 px)."""
    model, params = _build()
    rng = np.random.default_rng(4)
    layer = model.tf_np_poly_opd
    s_mat = layer.S_mat.numpy()
    tt = rng.normal(0.0, 0.01, (s_mat.shape[0], 2))
    maps = model.zernike_maps.numpy()[1:3]
    layer.assign_S_mat(s_mat + np.tensordot(tt, maps, axes=1).astype(np.float32))
    wl = np.linspace(550.0, 900.0, 20)
    seds = np.stack([np.column_stack([wl, np.ones_like(wl)])] * 3)
    return model, params, seds


def _renders(model, params, seds):
    """Unit-flux stamps through the matcher's renderer, the training call and predict."""
    renderer = StarMatcher(model, params)._renderer(POSITIONS, seds)
    packed = renderer._packed
    pos = tf.constant(POSITIONS)
    return (
        renderer.render(np.zeros((3, 2)), np.arange(3)),
        model([pos, packed], training=True).numpy(),
        model.predict([pos, packed], batch_size=3, verbose=0),
    )


def test_tip_tilt_prior_requires_per_star_terms():
    model, _ = _build(prior=False)
    with pytest.raises(ValueError, match="no per-star tip/tilt"):
        _ = model.tip_tilt_prior


def test_fit_tip_tilt_false_masks_the_parametric_tip_tilt():
    model, _ = _build(fit_tip_tilt=False)
    assert not model.fit_tip_tilt
    zks = model.tf_poly_Z_field(tf.constant(POSITIONS)).numpy()
    np.testing.assert_array_equal(zks[:, 1:3], 0.0)
    assert np.any(zks[:, 3:] != 0.0)


def test_set_tip_tilt_prior_acts_like_a_matching_offset(model_with_dd_tip_tilt):
    model, params, seds = model_with_dd_tip_tilt
    offset = np.array([[0.02, -0.01], [0.0, 0.03], [-0.02, 0.0]])
    expected = (
        StarMatcher(model, params)
        ._renderer(POSITIONS, seds)
        .render(offset, np.arange(3))
    )
    _ = _renders(model, params, seds)  # compile predict with the old values
    model.set_tip_tilt_prior(model.tip_tilt_prior + offset)
    np.testing.assert_allclose(model.tip_tilt_prior, offset, atol=1e-7)
    for stamps in _renders(model, params, seds):
        np.testing.assert_allclose(stamps, expected, atol=1e-6 * expected.max())


def test_set_tip_tilt_prior_checks_the_shape(model_with_dd_tip_tilt):
    model, _, _ = model_with_dd_tip_tilt
    with pytest.raises(ValueError, match="shape"):
        model.set_tip_tilt_prior(np.zeros((2, 2)))


def test_transfer_moves_the_tip_tilt_and_keeps_the_psfs(model_with_dd_tip_tilt):
    model, params, seds = model_with_dd_tip_tilt
    before = _renders(model, params, seds)
    prior = model.tip_tilt_prior
    features, stars = model.nonparam_tip_tilt()
    assert np.abs(stars).max() > 5e-3  # the fixture's tip/tilt is there

    # The per-star tip/tilt from the features equals that of each star's OPD.
    projector = ObscuredZernikeProjector(
        model.zernike_maps[:3].numpy(), model.obscurations.numpy()
    )
    direct = projector.coefficients(
        model.tf_np_poly_opd(tf.constant(POSITIONS)).numpy()
    )[:, 1:3]
    np.testing.assert_allclose(stars, direct, atol=1e-6)

    moved = model.transfer_nonparam_tip_tilt()
    np.testing.assert_allclose(moved, stars, atol=1e-7)
    np.testing.assert_allclose(model.tip_tilt_prior, prior + moved, atol=1e-7)
    features_left, stars_left = model.nonparam_tip_tilt()
    assert np.abs(features_left).max() < 1e-6
    assert np.abs(stars_left).max() < 1e-6
    for old, new in zip(before, _renders(model, params, seds)):
        np.testing.assert_allclose(new, old, atol=1e-5 * old.max())
