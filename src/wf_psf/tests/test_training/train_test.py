"""UNIT TESTS FOR PACKAGE MODULE: Train.

This module contains unit tests for the wf_psf.train module.

:Author: Jennifer Pollack <jennifer.pollack@cea.fr>

"""

import pytest
from wf_psf.training import train
from wf_psf.psf_models import psf_models
import numpy as np
import os
from re import search


cwd = os.getcwd()

validation_dir = "src/wf_psf/tests/data/validation/phase_retrieval"


@pytest.fixture(scope="module")
def tmp_checkpoint_dir(tmp_path_factory):
    tmp_chkp_dir = tmp_path_factory.mktemp("checkpoint")
    return str(tmp_chkp_dir)


@pytest.fixture(scope="module")
def tmp_optimizer_dir(tmp_path_factory):
    tmp_optim_hist_dir = tmp_path_factory.mktemp("optim-hist")
    return str(tmp_optim_hist_dir)


@pytest.fixture(scope="module")
def tmp_psf_model_dir(tmp_path_factory):
    tmp_psf_model_dir = tmp_path_factory.mktemp("psf_model_dir")
    return str(tmp_psf_model_dir)


@pytest.fixture(scope="module")
def checkpoint_dir():
    return os.path.join(
        cwd,
        validation_dir,
        "checkpoint",
    )


@pytest.fixture(scope="module")
def optimizer_dir():
    return os.path.join(
        cwd,
        validation_dir,
        "optim-hist",
    )


@pytest.fixture(scope="module")
def psf_model_dir():
    return os.path.join(
        cwd,
        validation_dir,
        "psf_model",
    )


@pytest.mark.skipif("GITHUB_ENV" in os.environ, reason="Skipping GPU tests in CI")
def test_train(
    training_params,
    data_conf,
    checkpoint_dir,
    optimizer_dir,
    psf_model_dir,
    tmp_checkpoint_dir,
    tmp_optimizer_dir,
    tmp_psf_model_dir,
    psf_model,
):
    train.train(
        training_params,
        data_conf,
        tmp_checkpoint_dir,
        tmp_optimizer_dir,
        tmp_psf_model_dir,
    )

    weights_type_dict = {
        checkpoint_dir: "checkpoint_callback_",
        psf_model_dir: "psf_model_",
    }

    # Evaluate the weights for each checkpoint callback and the final psf models wrt baseline
    weights_basename = (
        training_params.model_params.model_name + training_params.id_name + "_cycle"
    )

    tmp_psf_model = psf_models.get_psf_model(
        training_params.model_params, training_params.training_hparams
    )

    for weights_dir, tmp_weights_dir in zip(
        [checkpoint_dir, psf_model_dir], [tmp_checkpoint_dir, tmp_psf_model_dir]
    ):
        first_cycle = 1

        if search("psf_model", weights_dir):
            if not training_params.training_hparams.multi_cycle_params.save_all_cycles:
                first_cycle = (
                    training_params.training_hparams.multi_cycle_params.total_cycles
                )

        for cycle in range(
            first_cycle,
            training_params.training_hparams.multi_cycle_params.total_cycles,
        ):
            basename_cycle = (
                weights_dir
                + "/"
                + weights_type_dict[weights_dir]
                + weights_basename
                + str(cycle)
            )

            tmp_basename_cycle = (
                tmp_weights_dir
                + "/"
                + weights_type_dict[weights_dir]
                + weights_basename
                + str(cycle)
            )

            psf_model.load_weights(basename_cycle)
            saved_model_weights = psf_model.get_weights()

            tmp_psf_model.load_weights(tmp_basename_cycle)
            tmp_saved_model_weights = tmp_psf_model.get_weights()

            diff = abs(
                np.array(saved_model_weights) - np.array(tmp_saved_model_weights)
            )
            for arr in diff:
                assert np.mean(arr) < 1.0e-9


@pytest.mark.parametrize(
    "loss_type, loss_cls, metric_cls",
    [
        (
            "mask_mse",
            train.train_utils.MaskedMeanSquaredError,
            train.train_utils.MaskedMeanSquaredErrorMetric,
        ),
        (
            "mask_mse_fitted_flux",
            train.train_utils.MaskedMeanSquaredErrorFittedFlux,
            train.train_utils.MaskedMeanSquaredErrorFittedFluxMetric,
        ),
        (
            "mask_mse_renormalised",
            train.train_utils.MaskedMeanSquaredErrorRenormalised,
            train.train_utils.MaskedMeanSquaredErrorRenormalisedMetric,
        ),
    ],
)
def test_get_loss_and_metrics_masked_losses(loss_type, loss_cls, metric_cls):
    """Each masked loss type returns its own loss and metric classes."""
    from types import SimpleNamespace

    handler = SimpleNamespace(training_hparams=SimpleNamespace(loss=loss_type))

    loss, param_metrics, non_param_metrics = train.get_loss_and_metrics(handler)

    assert type(loss) is loss_cls
    assert [type(m) for m in param_metrics] == [metric_cls]
    assert [type(m) for m in non_param_metrics] == [metric_cls]
    assert param_metrics[0] is not non_param_metrics[0]
    assert loss.name.startswith("masked_")


def test_get_loss_and_metrics_unknown_loss_raises():
    """An unknown loss type is rejected."""
    from types import SimpleNamespace

    handler = SimpleNamespace(training_hparams=SimpleNamespace(loss="huber"))
    with pytest.raises(ValueError, match="Unknown loss type"):
        train.get_loss_and_metrics(handler)


@pytest.mark.parametrize(
    "param_switch, nonparam_switch",
    [(True, True), (True, False), (False, True), (False, False)],
)
def test_optim_history_flags_reads_the_config(param_switch, nonparam_switch):
    """The history switches come from the training configuration."""
    from wf_psf.utils.read_config import RecursiveNamespace

    model_params = RecursiveNamespace(
        param_hparams=RecursiveNamespace(save_optim_history_param=param_switch),
        nonparam_hparams=RecursiveNamespace(
            save_optim_history_nonparam=nonparam_switch
        ),
    )

    assert train.optim_history_flags(model_params) == (param_switch, nonparam_switch)


def test_optim_history_flags_missing_switches_are_false():
    """A configuration without the switches saves no history."""
    from wf_psf.utils.read_config import RecursiveNamespace

    assert train.optim_history_flags(RecursiveNamespace()) == (False, False)
    assert train.optim_history_flags(
        RecursiveNamespace(
            param_hparams=RecursiveNamespace(), nonparam_hparams=RecursiveNamespace()
        )
    ) == (False, False)


@pytest.mark.parametrize(
    "cycle_def, expected_keys",
    [
        ("complete", {"param_cycle1", "nonparam_cycle1"}),
        ("parametric", {"param_cycle1"}),
        ("non-parametric", {"nonparam_cycle1"}),
    ],
)
def test_train_saves_optim_history_for_model_without_history_attributes(
    mocker, tmp_path, cycle_def, expected_keys
):
    """train() saves the history even when the model has no history attributes.

    ``TFPhysicalPolychromaticField`` exposes the switches as
    ``save_param_history`` / ``save_nonparam_history``, not as the
    ``save_optim_history_*`` attributes that train() used to look for, so
    its history file was always empty. The PSF model here is a mock with
    only ``save_weights``. A part that the cycle definition skips returns
    no history and must not be saved.
    """
    from unittest.mock import MagicMock
    from wf_psf.training.centroid_refinement import CentroidRefinementConfig
    from wf_psf.training.validation_metrics import ValidationMetricsConfig
    from wf_psf.utils.read_config import RecursiveNamespace

    handler = MagicMock()
    handler.total_cycles = 1
    handler.model_name = "physical_poly"
    handler.id_name = "_test"
    handler.training_hparams.loss = "mse"
    handler.multi_cycle_params.save_all_cycles = True
    handler.centroid_refinement = CentroidRefinementConfig()
    handler.validation_metrics = ValidationMetricsConfig()
    handler.model_params.param_hparams = RecursiveNamespace(
        save_optim_history_param=True
    )
    handler.model_params.nonparam_hparams = RecursiveNamespace(
        save_optim_history_nonparam=True
    )
    mocker.patch.object(train, "TrainingParamsHandler", return_value=handler)
    mocker.patch.object(train, "get_optimizer", return_value=None)

    psf_model = MagicMock(spec=["save_weights"])
    hist_param = MagicMock(history={"loss": [2.0, 1.0]})
    hist_non_param = MagicMock(history={"loss": [0.5, 0.4]})
    if cycle_def == "parametric":
        hist_non_param = None
    elif cycle_def == "non-parametric":
        hist_param = None
    mocker.patch.object(
        train.train_utils,
        "general_train_cycle",
        return_value=(psf_model, hist_param, hist_non_param),
    )

    train.train(
        training_params=None,
        training_adapter=MagicMock(),
        psf_model=psf_model,
        checkpoint_dir=str(tmp_path),
        optimizer_dir=str(tmp_path),
        psf_model_dir=str(tmp_path),
    )

    saved = np.load(
        tmp_path / "optim_hist_physical_poly_test.npy", allow_pickle=True
    ).item()
    assert set(saved) == expected_keys
    if "param_cycle1" in expected_keys:
        assert saved["param_cycle1"] == {"loss": [2.0, 1.0]}
    if "nonparam_cycle1" in expected_keys:
        assert saved["nonparam_cycle1"] == {"loss": [0.5, 0.4]}
