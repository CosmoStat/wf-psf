"""Tests of the refinement of the stars' tip/tilt between training cycles.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import copy
import logging
from unittest.mock import MagicMock, call

import numpy as np
import pytest

from wf_psf.inference.star_matching import MatchingConfig, StarMatcher
from wf_psf.training import train
from wf_psf.training.centroid_refinement import (
    LOSS_FLUX,
    CentroidRefinement,
    CentroidRefinementConfig,
    check_refinement_support,
    refine_centroids,
)
from wf_psf.training.validation_metrics import ValidationMetricsConfig
from wf_psf.utils.read_config import RecursiveNamespace

POSITIONS = np.array([[150.0, 250.0], [500.0, 520.0], [820.0, 330.0]], np.float32)
ZETA_TRUE = np.array([[0.02, -0.03], [-0.04, 0.01], [0.0, 0.05]])
FLUX_TRUE = np.array([0.98, 1.02, 1.0])
SIGMA_NOISE = 2e-4
IS_TRAINING = np.array([True, True, False])
LOGGER = "wf_psf.training.centroid_refinement"


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_defaults():
    config = CentroidRefinementConfig.from_section(None)
    assert not config.enabled
    assert (config.weights, config.icov_units) == ("loss", "raw")
    assert config.matching.compute_errors is False
    assert config.matching.method == MatchingConfig().method


def test_config_from_a_namespace_with_a_matching_section():
    namespace = RecursiveNamespace(
        enabled=True,
        weights="inverse_variance",
        matching={"method": "fast", "batch_size": 4},
    )
    config = CentroidRefinementConfig.from_section(namespace)
    assert config.enabled and config.weights == "inverse_variance"
    assert (config.matching.method, config.matching.batch_size) == ("fast", 4)
    assert config.matching.compute_errors is False


@pytest.mark.parametrize(
    "section, message",
    [
        ({"enable": True}, "Unknown key.*'centroid_refinement'"),
        ({"matching": {"metod": "fast"}}, "Unknown key.*centroid_refinement.matching"),
        ({"matching": {"weights": "uniform"}}, "cannot set"),
        ({"matching": {"flux": "fixed"}}, "cannot set"),
        ({"matching": {"init": "zero"}}, "cannot set"),
        ({"weights": "uniform"}, "Unknown centroid refinement weights"),
        ({"icov_units": "normalized"}, "icov_units"),
    ],
)
def test_config_rejects_bad_values(section, message):
    with pytest.raises(ValueError, match=message):
        CentroidRefinementConfig.from_section(section)


@pytest.mark.parametrize("loss, flux", [*LOSS_FLUX.items(), (None, "fixed")])
def test_matching_follows_the_training_loss(loss, flux):
    matching = CentroidRefinementConfig().matching_config(loss)
    assert (matching.weights, matching.flux, matching.init) == ("uniform", flux, "zero")
    assert not matching.maximum_likelihood


def test_matching_with_inverse_variance_weights_ignores_the_loss():
    config = CentroidRefinementConfig(weights="inverse_variance")
    matching = config.matching_config("mask_mse_renormalised")
    assert (matching.weights, matching.flux) == ("inverse_variance", "fitted")
    assert matching.maximum_likelihood


def test_matching_rejects_an_unknown_loss():
    with pytest.raises(ValueError, match="No centroid refinement"):
        CentroidRefinementConfig().matching_config("huber")


# --------------------------------------------------------------------------- #
# A small physical_poly model with stars offset from it
# --------------------------------------------------------------------------- #
def _model(fit_tip_tilt=False):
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
    params.param_hparams.fit_tip_tilt = fit_tip_tilt
    data = {"positions": POSITIONS, "zernike_prior": np.zeros((3, 3), np.float32)}
    model = psf_models.get_psf_model(params, training_config.training_hparams, data)
    return model, params


def _add_stars(model, params, flux):
    """Give the features some tip/tilt, then store stars offset by ``ZETA_TRUE``.

    The stars follow the flux convention ``flux`` of a training loss; the top
    four rows of every stamp are masked.
    """
    rng = np.random.default_rng(7)
    layer = model.tf_np_poly_opd
    s_mat = layer.S_mat.numpy()
    tip_tilt = rng.normal(0.0, 0.01, (s_mat.shape[0], 2))
    maps = model.zernike_maps.numpy()[1:3]
    layer.assign_S_mat(s_mat + np.tensordot(tip_tilt, maps, axes=1).astype(np.float32))

    wl = np.linspace(550.0, 900.0, 20)
    seds = np.stack([np.column_stack([wl, np.ones_like(wl)])] * 3)
    renderer = StarMatcher(model, params)._renderer(POSITIONS, seds)
    clean = renderer.render(ZETA_TRUE, np.arange(3))
    masks = np.zeros(clean.shape, np.float32)
    masks[:, :4] = 1.0
    scale = {
        "fixed": np.ones(3),
        "fitted": FLUX_TRUE,
        "renormalised": 1.0 / np.sum(np.where(masks == 0, clean, 0.0), axis=(1, 2)),
    }[flux]
    model.data.update(
        sources=scale[:, None, None] * clean
        + rng.normal(0.0, SIGMA_NOISE, clean.shape),
        masks=masks,
        seds=seds,
        icovs=np.full(clean.shape, SIGMA_NOISE**-2),
    )


def _training_loss(model, params, flux):
    """Per-star masked squared error of the model, with the loss's flux."""
    data = model.data
    valid = data["masks"] == 0
    p = StarMatcher(model, params)._renderer(POSITIONS, data["seds"])
    p = p.render(np.zeros((3, 2)), np.arange(3))
    if flux == "renormalised":
        p = p / np.sum(np.where(valid, p, 0.0), axis=(1, 2))[:, None, None]
    elif flux == "fitted":
        a = np.sum(valid * p * data["sources"], axis=(1, 2))
        p = (a / np.sum(valid * p * p, axis=(1, 2)))[:, None, None] * p
    return np.sum(valid * (data["sources"] - p) ** 2, axis=(1, 2))


def _config():
    return CentroidRefinementConfig(
        enabled=True,
        icov_units="normalised",
        matching=MatchingConfig(compute_errors=False, batch_size=2),
    )


def test_check_refinement_support_rejects_other_models():
    with pytest.raises(TypeError, match="per-star tip/tilt"):
        check_refinement_support(object())


@pytest.mark.parametrize("fit_tip_tilt", [True, False])
def test_check_refinement_support_warns_on_a_fitted_parametric_tip_tilt(
    caplog, fit_tip_tilt
):
    model, _ = _model(fit_tip_tilt=fit_tip_tilt)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        check_refinement_support(model)
    assert ("fit_tip_tilt" in caplog.text) == fit_tip_tilt


@pytest.mark.parametrize(
    "loss", ["mask_mse", "mask_mse_fitted_flux", "mask_mse_renormalised"]
)
def test_refine_centroids_recovers_the_offsets(loss):
    model, params = _model()
    _add_stars(model, params, LOSS_FLUX[loss])
    _, dd_tip_tilt = model.nonparam_tip_tilt()
    assert np.abs(dd_tip_tilt).max() > 5e-3
    loss_before = _training_loss(model, params, LOSS_FLUX[loss])

    result = refine_centroids(model, _config(), loss, cycle=1, is_training=IS_TRAINING)

    assert result.updated.all() and result.converged.all()
    np.testing.assert_allclose(result.tip_tilt_before, 0.0, atol=1e-7)
    np.testing.assert_allclose(result.tip_tilt_transferred, dd_tip_tilt, atol=1e-7)
    np.testing.assert_allclose(
        result.tip_tilt_after, dd_tip_tilt + ZETA_TRUE, atol=2e-3
    )
    np.testing.assert_allclose(model.tip_tilt_prior, result.tip_tilt_after, atol=1e-7)
    assert np.abs(model.nonparam_tip_tilt()[1]).max() < 1e-6
    # The next cycle's objective does not increase for any star.
    loss_after = _training_loss(model, params, LOSS_FLUX[loss])
    assert np.all(loss_after <= loss_before * (1.0 + 1e-6))
    np.testing.assert_array_equal(result.is_training, IS_TRAINING)
    assert set(result.summary()) == {"training", "validation"}


def test_refine_centroids_keeps_a_star_without_a_fit(caplog):
    model, params = _model()
    _add_stars(model, params, "renormalised")
    model.data["masks"][2] = 1.0  # no usable pixel
    _, dd_tip_tilt = model.nonparam_tip_tilt()
    with caplog.at_level(logging.INFO, logger=LOGGER):
        result = refine_centroids(model, _config(), "mask_mse_renormalised", cycle=2)
    assert result.updated.tolist() == [True, True, False]
    np.testing.assert_allclose(result.tip_tilt_after[2], dd_tip_tilt[2], atol=1e-7)
    assert "no matched tip/tilt for 1 star(s)" in caplog.text
    assert "after cycle 2: 3 star(s), 2 updated" in caplog.text
    # Without a split, every star counts as a training star.
    assert set(result.summary()) == {"training"}


def test_refine_centroids_checks_the_rows():
    model, params = _model()
    _add_stars(model, params, "fixed")
    model.data["positions"] = POSITIONS[::-1].copy()
    with pytest.raises(ValueError, match="not aligned"):
        refine_centroids(model, _config(), "mask_mse", cycle=1)


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
def _result(n=5):
    rng = np.random.default_rng(0)
    return CentroidRefinement(
        cycle=1,
        positions=rng.uniform(0, 1e3, (n, 2)),
        is_training=np.array([True, True, True, False, False]),
        tip_tilt_before=rng.normal(size=(n, 2)),
        tip_tilt_transferred=rng.normal(size=(n, 2)),
        tip_tilt_after=rng.normal(size=(n, 2)),
        updated=np.array([True, True, True, True, False]),
        centroid=rng.normal(16.0, 0.5, (n, 2)),
        flux=np.ones(n),
        chi2=rng.uniform(900, 1100, n),
        dof=np.full(n, 1000),
        reduced_chi2=np.array([1.0, 2.0, np.nan, 4.0, 6.0]),
        relative_model_error=np.array([0.1, 0.3, 0.2, np.nan, 0.5]),
        converged=np.ones(n, bool),
        n_iter=np.full(n, 3),
        elapsed=1.5,
    )


def test_summary_gives_median_and_std_per_split():
    summary = _result().summary()
    assert summary["training"] == {
        "n": 3,
        "reduced_chi2_median": 1.5,
        "reduced_chi2_std": 0.5,
        "relative_model_error_median": pytest.approx(0.2),
        "relative_model_error_std": pytest.approx(np.std([0.1, 0.3, 0.2])),
    }
    assert summary["validation"]["n"] == 2
    assert summary["validation"]["reduced_chi2_median"] == 5.0
    assert summary["validation"]["relative_model_error_median"] == 0.5


def test_result_round_trips_through_npz(tmp_path):
    result = _result()
    path = tmp_path / "refinement.npz"
    result.save(path)
    with np.load(path) as saved:
        assert set(saved.files) == set(result.to_dict())
        for key, value in result.to_dict().items():
            np.testing.assert_array_equal(saved[key], value)


def test_log_reports_only_the_summary(caplog):
    with caplog.at_level(logging.INFO, logger=LOGGER):
        _result().log()
    assert "5 star(s), 4 updated" in caplog.text
    assert "no matched tip/tilt for 1 star(s)" in caplog.text
    assert "training stars (3): reduced chi2 median 1.500, std 0.500" in caplog.text
    assert "validation stars (2)" in caplog.text


# --------------------------------------------------------------------------- #
# Training loop
# --------------------------------------------------------------------------- #
def _run_train(mocker, tmp_path, total_cycles, enabled):
    """Run train() with mocks; return the refinement mocks and the call order."""
    handler = MagicMock()
    handler.total_cycles = total_cycles
    handler.model_name = "physical_poly"
    handler.id_name = "_test"
    handler.training_hparams.loss = "mask_mse_renormalised"
    handler.multi_cycle_params.save_all_cycles = True
    handler.centroid_refinement = CentroidRefinementConfig(enabled=enabled)
    handler.validation_metrics = ValidationMetricsConfig()
    handler.model_params.param_hparams = RecursiveNamespace()
    handler.model_params.nonparam_hparams = RecursiveNamespace()
    mocker.patch.object(train, "TrainingParamsHandler", return_value=handler)
    mocker.patch.object(train, "get_optimizer", return_value=None)

    order = []
    psf_model = MagicMock(spec=["save_weights"])
    psf_model.save_weights.side_effect = lambda path: order.append(
        ("save", int(path.rsplit("cycle", 1)[1]))
    )
    mocker.patch.object(
        train.train_utils,
        "general_train_cycle",
        return_value=(psf_model, None, None),
    )
    support = mocker.patch.object(train, "check_refinement_support")
    refined = MagicMock()
    refine = mocker.patch.object(
        train,
        "refine_centroids",
        side_effect=lambda *a, **k: order.append(("refine", k["cycle"])) or refined,
    )
    adapter = MagicMock(is_training=np.array([True, False]))
    train.train(
        training_params=None,
        training_adapter=adapter,
        psf_model=psf_model,
        checkpoint_dir=str(tmp_path),
        optimizer_dir=str(tmp_path),
        psf_model_dir=str(tmp_path),
    )
    return support, refine, refined, order, (psf_model, handler, adapter)


def test_train_refines_after_every_cycle_but_the_last(mocker, tmp_path):
    support, refine, refined, order, (model, handler, adapter) = _run_train(
        mocker, tmp_path, total_cycles=3, enabled=True
    )
    support.assert_called_once_with(model)
    # Before each cycle's weights are saved.
    assert order == [
        ("refine", 1),
        ("save", 1),
        ("refine", 2),
        ("save", 2),
        ("save", 3),
    ]
    for cycle, args in zip((1, 2), refine.call_args_list):
        assert args == call(
            model,
            handler.centroid_refinement,
            loss_type="mask_mse_renormalised",
            cycle=cycle,
            is_training=adapter.is_training,
        )
    assert refined.save.call_args_list == [
        call(f"{tmp_path}/centroid_refinement_physical_poly_test_cycle{c}.npz")
        for c in (1, 2)
    ]


@pytest.mark.parametrize("total_cycles, enabled", [(1, True), (3, False)])
def test_train_without_refinement(mocker, tmp_path, total_cycles, enabled):
    support, refine, _, order, _ = _run_train(mocker, tmp_path, total_cycles, enabled)
    refine.assert_not_called()
    assert support.called == enabled
    assert [o for o in order if o[0] == "save"] == [
        ("save", c) for c in range(1, total_cycles + 1)
    ]
