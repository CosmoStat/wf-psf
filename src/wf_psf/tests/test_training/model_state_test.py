"""Tests of the saved model state, the checkpoint callback and the loading."""

import copy
import glob
import logging
import os

import numpy as np
import pytest
import tensorflow as tf

from wf_psf.training.model_state import (
    END_OF_CYCLE,
    BestModelCheckpoint,
    ModelState,
    SavedModelSelection,
    load_saved_model,
    save_model,
    saved_model_paths,
)
from wf_psf.utils.read_config import RecursiveNamespace

POSITIONS = np.array([[150.0, 250.0], [500.0, 520.0], [820.0, 330.0]], np.float32)
LOGGER = "wf_psf.training.model_state"


def _model():
    """Return a small ``physical_poly`` model with a per-star tip/tilt."""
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
    data = {"positions": POSITIONS, "zernike_prior": np.zeros((3, 3), np.float32)}
    return psf_models.get_psf_model(params, training_config.training_hparams, data)


def _dense_model():
    model = tf.keras.Sequential([tf.keras.layers.Dense(1, input_shape=(2,))])
    model.compile(optimizer="sgd", loss="mse")
    return model


# --------------------------------------------------------------------------- #
# File names
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kind, weights_name",
    [
        ("psf_model", "psf_model_physical_poly_run_cycle2"),
        ("checkpoint", "checkpoint_callback_physical_poly_run_cycle2"),
    ],
)
def test_file_names(tmp_path, kind, weights_name):
    weights, state = saved_model_paths(
        tmp_path / kind, kind, "physical_poly", "_run", 2
    )
    assert weights == str(tmp_path / kind / weights_name)
    assert state == str(tmp_path / kind / "model_state_physical_poly_run_cycle2.npz")


def test_unknown_kind_of_saved_model():
    with pytest.raises(ValueError, match="model_save_path"):
        saved_model_paths("run", "checkpoints", "physical_poly", "_run", 2)


@pytest.mark.parametrize("kind", ["psf_model", "checkpoint"])
def test_weights_glob_does_not_match_the_model_state_file(tmp_path, kind):
    """The pattern of the metrics and inference loaders finds only weights."""
    weights, state = saved_model_paths(tmp_path, kind, "physical_poly", "_run", 3)
    weights = os.path.basename(weights)
    for name in (
        weights + ".index",
        weights + ".data-00000-of-00001",
        os.path.basename(state),
        "centroid_refinement_physical_poly_run_cycle3.npz",
    ):
        (tmp_path / name).touch()
    pattern = os.path.join(tmp_path, f"{kind}*_physical_poly*_run_cycle3*")
    assert sorted(os.path.basename(p) for p in glob.glob(pattern)) == sorted(
        [weights + ".index", weights + ".data-00000-of-00001"]
    )


# --------------------------------------------------------------------------- #
# Model state
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("tip_tilt", [None, np.array([[0.1, -0.2], [0.3, 0.4]])])
def test_model_state_round_trip(tmp_path, tip_tilt):
    state = ModelState(
        cycle=2,
        part="non-parametric",
        epoch=17,
        monitor="val_relative_model_error",
        value=0.0123456789012,
        positions=POSITIONS[:2],
        tip_tilt=tip_tilt,
    )
    state.save(tmp_path / "state.npz")
    loaded = ModelState.load(tmp_path / "state.npz")
    assert (loaded.cycle, loaded.part, loaded.epoch, loaded.monitor) == (
        2,
        "non-parametric",
        17,
        "val_relative_model_error",
    )
    assert loaded.value == state.value  # full precision
    np.testing.assert_array_equal(loaded.positions, POSITIONS[:2])
    if tip_tilt is None:
        assert loaded.tip_tilt is None
    else:
        np.testing.assert_array_equal(loaded.tip_tilt, tip_tilt)
    assert "epoch 17" in loaded.describe()


def test_capture_and_apply_the_per_star_tip_tilt():
    model = _model()
    tip_tilt = np.array([[0.01, -0.02], [0.03, 0.0], [-0.04, 0.05]])
    model.set_tip_tilt_prior(tip_tilt)
    state = ModelState.capture(model, cycle=1)
    assert state.part == END_OF_CYCLE and state.describe() == "end of cycle 1"
    np.testing.assert_allclose(state.tip_tilt, tip_tilt, atol=1e-7)

    other = _model()
    state.apply(other)
    np.testing.assert_allclose(other.tip_tilt_prior, tip_tilt, atol=1e-7)

    moved = ModelState(**{**vars(state), "positions": POSITIONS[::-1]})
    with pytest.raises(ValueError, match="other stars"):
        moved.apply(other)
    with pytest.raises(ValueError, match="has none"):
        state.apply(_dense_model())


def test_capture_a_model_without_per_star_tip_tilt():
    state = ModelState.capture(_dense_model(), cycle=1)
    assert state.tip_tilt is None and state.positions.shape == (0, 2)
    state.apply(_dense_model())  # nothing to apply


# --------------------------------------------------------------------------- #
# Checkpoint callback
# --------------------------------------------------------------------------- #
def _checkpoint(tmp_path, monitor="val_loss"):
    callback = BestModelCheckpoint(
        weights_path=str(tmp_path / "checkpoint_callback_m_cycle1"),
        state_path=str(tmp_path / "model_state_m_cycle1.npz"),
        monitor=monitor,
        cycle=1,
    )
    callback.set_model(_dense_model())
    return callback


def test_checkpoint_keeps_the_best_epoch_over_both_parts(tmp_path, caplog):
    callback = _checkpoint(tmp_path)
    saved = []
    callback.model.save_weights = lambda path, overwrite=True: saved.append(path)
    values = {"parametric": [3.0, 2.0, 2.5], "non-parametric": [2.2, 1.5, 1.6]}
    with caplog.at_level(logging.INFO, logger=LOGGER):
        for part, part_values in values.items():
            callback.part_marker(part).on_train_begin()
            for epoch, value in enumerate(part_values):
                callback.on_epoch_end(epoch, {"loss": 9.0, "val_loss": value})
    # Improvements: 3.0, 2.0 (parametric), 1.5 (non-parametric).
    assert len(saved) == 3 and callback.best == 1.5
    state = ModelState.load(tmp_path / "model_state_m_cycle1.npz")
    assert (state.part, state.epoch, state.value) == ("non-parametric", 2, 1.5)
    assert "improved from 2 to 1.5" in caplog.text


def test_checkpoint_rejects_a_missing_monitor(tmp_path):
    callback = _checkpoint(tmp_path, monitor="val_relative_model_error")
    with pytest.raises(KeyError, match="val_relative_model_error"):
        callback.on_epoch_end(0, {"loss": 1.0, "val_loss": 1.0})
    with pytest.raises(ValueError, match="monitor"):
        BestModelCheckpoint("w", "s.npz", monitor="", cycle=1)


def test_checkpoint_skips_a_non_finite_value(tmp_path, caplog):
    callback = _checkpoint(tmp_path)
    with caplog.at_level(logging.WARNING, logger=LOGGER):
        callback.on_epoch_end(0, {"val_loss": float("nan")})
    assert callback.best_state is None and "not saved" in caplog.text
    callback.on_epoch_end(1, {"val_loss": 1.0})
    assert callback.best_state.epoch == 2
    assert os.path.exists(tmp_path / "checkpoint_callback_m_cycle1.index")


def test_checkpoint_sees_quantities_added_by_an_earlier_callback(tmp_path):
    """Keras passes one logs dict to every callback of the list, in order."""

    class AddQuantity(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            logs["val_custom"] = [5.0, 4.0, 4.5][epoch]

    callback = _checkpoint(tmp_path, monitor="val_custom")
    model = callback.model
    x = np.zeros((4, 2), np.float32)
    history = model.fit(
        x,
        np.zeros(4),
        epochs=3,
        verbose=0,
        callbacks=[callback.part_marker("parametric"), AddQuantity(), callback],
    )
    assert callback.best == 4.0 and callback.best_state.epoch == 2
    assert history.history["val_custom"] == [5.0, 4.0, 4.5]


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def test_selection_from_a_section():
    assert SavedModelSelection.from_section(None) == SavedModelSelection(
        "psf_model", None
    )
    selection = SavedModelSelection.from_section(
        RecursiveNamespace(model_save_path="checkpoint", saved_training_cycle=2)
    )
    assert selection == SavedModelSelection("checkpoint", 2)


@pytest.mark.parametrize(
    "section, message",
    [
        ({"model_save_path": "checkpoints"}, "model_save_path"),
        ({"saved_training_cycle": 0}, "saved_training_cycle"),
        ({"saved_training_cycle": 1.5}, "saved_training_cycle"),
        ({"saved_training_cycle": True}, "saved_training_cycle"),
        ({"cycle": 2}, "Unknown key"),
    ],
)
def test_selection_rejects_bad_values(section, message):
    with pytest.raises(ValueError, match=message):
        SavedModelSelection.from_section(section)


@pytest.mark.parametrize(
    "path, cycle, save_all, expected",
    [
        ("psf_model", None, False, 3),
        ("checkpoint", None, False, 3),
        ("checkpoint", 1, False, 1),
        ("psf_model", 2, True, 2),
        ("psf_model", 3, False, 3),
    ],
)
def test_selection_resolves_the_cycle(path, cycle, save_all, expected):
    selection = SavedModelSelection(path, cycle)
    assert selection.resolve_cycle(3, save_all) == expected


@pytest.mark.parametrize(
    "path, cycle, message",
    [("psf_model", 2, "save_all_cycles"), ("checkpoint", 4, "beyond")],
)
def test_selection_rejects_cycles_that_are_not_saved(path, cycle, message):
    with pytest.raises(ValueError, match=message):
        SavedModelSelection(path, cycle).resolve_cycle(3, save_all_cycles=False)


# --------------------------------------------------------------------------- #
# Saving and loading
# --------------------------------------------------------------------------- #
def test_save_and_load_a_model(tmp_path, caplog):
    model = _model()
    layer = model.tf_np_poly_opd
    layer.assign_S_mat(layer.S_mat + 0.01)
    tip_tilt = np.array([[0.01, -0.02], [0.03, 0.0], [-0.04, 0.05]])
    model.set_tip_tilt_prior(tip_tilt)
    save_model(model, tmp_path, "physical_poly", "_run", 2)

    fresh = _model()
    weights, state = saved_model_paths(
        tmp_path, "psf_model", "physical_poly", "_run", 2
    )
    assert os.path.basename(state) == "model_state_physical_poly_run_cycle2.npz"
    with caplog.at_level(logging.INFO, logger=LOGGER):
        loaded = load_saved_model(fresh, weights, state)
    assert loaded.part == END_OF_CYCLE and "end of cycle 2" in caplog.text
    np.testing.assert_array_equal(fresh.tf_np_poly_opd.S_mat, layer.S_mat)
    np.testing.assert_allclose(fresh.tip_tilt_prior, tip_tilt, atol=1e-7)


def test_load_needs_both_files(tmp_path):
    save_model(_dense_model(), tmp_path, "m", "_run", 1)
    weights, state = saved_model_paths(tmp_path, "psf_model", "m", "_run", 1)
    os.remove(state)
    with pytest.raises(FileNotFoundError, match="No model state"):
        load_saved_model(_dense_model(), weights, state)
    with pytest.raises(FileNotFoundError, match="No saved weights"):
        load_saved_model(_dense_model(), str(tmp_path / "missing"), state)
