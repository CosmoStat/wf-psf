"""Tests of the per-epoch goodness of fit of the validation stars."""

import copy
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from wf_psf.data.schemas import DatasetMode
from wf_psf.data.tensorflow_converter import TensorFlowDatasetConverter
from wf_psf.inference.star_matching import StarMatcher
from wf_psf.training.train import TrainingParamsHandler
from wf_psf.training.validation_metrics import (
    VALIDATION_METRICS,
    ValidationGoodnessOfFit,
    ValidationMetricsConfig,
    build_validation_callback,
    reduced_chi2_and_relative_error,
)
from wf_psf.utils.read_config import RecursiveNamespace

POSITIONS = np.array(
    [[150.0, 250.0], [500.0, 520.0], [820.0, 330.0], [300.0, 700.0]], np.float32
)
SIGMA_NOISE = 2e-4
LOGGER = "wf_psf.training.validation_metrics"


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_statistics_of_a_known_residual():
    """d = a p + e with e orthogonal to p: flux a, chi2 = <e, e>_w."""
    rng = np.random.default_rng(1)
    p = rng.uniform(0.0, 1.0, (2, 8, 8))
    w = rng.uniform(1.0, 2.0, (2, 8, 8))
    e = rng.normal(0.0, 1.0, (2, 8, 8))
    e -= (np.sum(w * e * p, axis=(1, 2)) / np.sum(w * p * p, axis=(1, 2)))[
        :, None, None
    ] * p
    a = np.array([2.0, 0.5])
    reduced, error = reduced_chi2_and_relative_error(
        a[:, None, None] * p + 10 * e, w, p
    )
    chi2 = 100 * np.sum(w * e * e, axis=(1, 2))
    np.testing.assert_allclose(reduced, chi2 / 63)
    snr = a * np.sqrt(np.sum(w * p * p, axis=(1, 2)))
    np.testing.assert_allclose(error, np.sqrt(chi2 - 63) / snr)


def test_statistics_ignore_unusable_pixels():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.1, 1.0, (3, 6, 6))
    d = p + rng.normal(0.0, 0.01, p.shape)
    w = np.full(p.shape, 1e4)
    w[0, :2] = 0.0
    corrupted = d.copy()
    corrupted[0, :2] = 1e3  # only on pixels without weight
    w[2] = 0.0
    w[2, 0, 0] = 1e4  # one usable pixel: no degree of freedom left
    reduced, error = reduced_chi2_and_relative_error(corrupted, w, p)
    expected, _ = reduced_chi2_and_relative_error(d, w, p)
    np.testing.assert_allclose(reduced[:2], expected[:2])
    assert np.isnan(reduced[2]) and np.isnan(error[2])


def test_reduced_chi2_of_pure_noise_is_one():
    rng = np.random.default_rng(3)
    p = rng.uniform(0.0, 1.0, (200, 16, 16))
    d = 3.0 * p + rng.normal(0.0, 0.1, p.shape)
    reduced, error = reduced_chi2_and_relative_error(d, np.full(p.shape, 100.0), p)
    assert abs(np.median(reduced) - 1.0) < 0.02
    assert np.median(error) < 0.01


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_defaults_and_bad_values():
    config = ValidationMetricsConfig.from_section(None)
    assert (config.enabled, config.icov_units, config.batch_size) == (
        False,
        "raw",
        32,
    )
    config = ValidationMetricsConfig.from_section(
        RecursiveNamespace(enabled=True, icov_units="normalised", batch_size=8)
    )
    assert config == ValidationMetricsConfig(True, "normalised", 8)
    for section, message in [
        ({"enable": True}, "Unknown key.*validation_metrics"),
        ({"icov_units": "normalized"}, "icov_units"),
        ({"batch_size": 0}, "batch_size"),
    ]:
        with pytest.raises(ValueError, match=message):
            ValidationMetricsConfig.from_section(section)


@pytest.mark.parametrize(
    "monitor, block, enabled",
    [
        ("loss", None, False),
        ("val_loss", {"enabled": True}, True),
        ("val_relative_model_error", None, True),
        ("val_reduced_chi2", {"enabled": False, "batch_size": 4}, True),
    ],
)
def test_the_monitor_enables_the_validation_metrics(monitor, block, enabled):
    hparams = {"monitor": monitor}
    if block is not None:
        hparams["validation_metrics"] = block
    handler = TrainingParamsHandler(
        RecursiveNamespace(
            id_name="_t",
            model_params={"model_name": "physical_poly"},
            training_hparams=hparams,
        )
    )
    assert handler.monitor == monitor
    assert handler.validation_metrics.enabled == enabled
    if block is not None and "batch_size" in block:
        assert handler.validation_metrics.batch_size == 4


# --------------------------------------------------------------------------- #
# Callback on a small physical_poly model
# --------------------------------------------------------------------------- #
def _model_and_stars():
    """Return a small model, its packed inputs and stars rendered by it."""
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
    params.interpolation_type = None
    params.interpolation_args = None
    params.param_hparams.fit_tip_tilt = False
    n = len(POSITIONS)
    data = {"positions": POSITIONS, "zernike_prior": np.zeros((n, 3), np.float32)}
    model = psf_models.get_psf_model(params, training_config.training_hparams, data)
    model.set_tip_tilt_prior(
        np.array([[0.02, -0.03], [0.0, 0.01], [0.03, 0.0], [0, 0]])
    )

    wl = np.linspace(550.0, 900.0, 20)
    seds = np.stack([np.column_stack([wl, np.ones_like(wl)])] * n)
    packed = TensorFlowDatasetConverter().convert_dataset(
        {"positions": POSITIONS, "seds": seds},
        StarMatcher(model, params).simPSF,
        params.n_bins_lambda,
        mode=DatasetMode.INFERENCE,
    )["seds"]
    clean = np.asarray(model.predict([POSITIONS, packed], verbose=0), np.float64)
    rng = np.random.default_rng(4)
    masks = np.zeros(clean.shape, np.float32)
    masks[:, :3] = 1.0
    sources = 1.01 * clean + rng.normal(0.0, SIGMA_NOISE, clean.shape)
    model.data.update(
        sources=sources,
        masks=masks,
        seds=seds,
        icovs=np.full(clean.shape, SIGMA_NOISE**-2),
    )
    return model, packed


def test_callback_adds_the_medians_to_the_logs():
    model, packed = _model_and_stars()
    data = model.data
    weights = np.where(data["masks"] == 0, data["icovs"], 0.0)
    callback = ValidationGoodnessOfFit(
        [POSITIONS, packed], data["sources"], weights, batch_size=2
    )
    callback.set_model(model)
    logs = {"loss": 1.0}
    callback.on_epoch_end(0, logs)
    assert set(logs) == {"loss", *VALIDATION_METRICS}
    # The stars are the model plus noise: chi2 / nu ~ 1 within 3 sigma.
    assert abs(logs["val_reduced_chi2"] - 1.0) < 3 * np.sqrt(2 / 900)
    assert logs["val_relative_model_error"] < 1e-2

    # A tip/tilt error raises both.
    model.set_tip_tilt_prior(model.tip_tilt_prior + 0.05)
    callback.on_epoch_end(1, logs)
    assert logs["val_reduced_chi2"] > 2.0
    assert logs["val_relative_model_error"] > 0.05


def _adapter(packed, rows):
    return SimpleNamespace(
        validation_indices=np.asarray(rows),
        validation_inputs=[POSITIONS[rows], np.asarray(packed)[rows]],
    )


def test_build_the_callback_from_the_training_data():
    model, packed = _model_and_stars()
    rows = [3, 1]
    config = ValidationMetricsConfig(enabled=True, icov_units="normalised")
    callback = build_validation_callback(model, _adapter(packed, rows), config)
    np.testing.assert_array_equal(callback.sources, model.data["sources"][rows])
    expected = np.where(model.data["masks"][rows] == 0, SIGMA_NOISE**-2, 0.0)
    np.testing.assert_allclose(callback.weights, expected)
    np.testing.assert_array_equal(callback.inputs[0], POSITIONS[rows])


def test_build_the_callback_leaves_out_stars_without_inverse_variance(caplog):
    model, packed = _model_and_stars()
    model.data["icovs"][3] = np.nan  # no noise model for this star
    config = ValidationMetricsConfig(enabled=True, icov_units="normalised")
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        callback = build_validation_callback(model, _adapter(packed, [3, 1]), config)
    assert "1 of 2 validation star(s)" in caplog.text
    np.testing.assert_array_equal(callback.sources, model.data["sources"][[1]])
    np.testing.assert_array_equal(callback.inputs[0], POSITIONS[[1]])
    np.testing.assert_array_equal(callback.inputs[1], np.asarray(packed)[[1]])

    model.data["icovs"][1] = np.nan
    with pytest.raises(ValueError, match="No validation star"):
        build_validation_callback(model, _adapter(packed, [3, 1]), config)


def test_build_the_callback_rejects_bad_inputs():
    model, packed = _model_and_stars()
    config = ValidationMetricsConfig(enabled=True, icov_units="normalised")
    with pytest.raises(ValueError, match="not aligned"):
        adapter = _adapter(packed, [3, 1])
        adapter.validation_indices = np.array([1, 3])
        build_validation_callback(model, adapter, config)
    with pytest.raises(ValueError, match="validation rows"):
        build_validation_callback(
            model, SimpleNamespace(validation_indices=None), config
        )
    with pytest.raises(ValueError, match="model's dataset"):
        build_validation_callback(MagicMock(data=None), _adapter(packed, [0]), config)
    model.data.pop("icovs")
    with pytest.raises(ValueError, match="inverse variances"):
        build_validation_callback(model, _adapter(packed, [0]), config)
