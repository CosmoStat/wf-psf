import pytest
import numpy as np
import tensorflow as tf
from wf_psf.data.data_adapter import DataAdapter
from wf_psf.data.data_utils import DatasetContainer
from wf_psf.training.training_data_adapter import TrainingDataAdapter

# ---- Fixtures ----


@pytest.fixture
def dummy_train_data():
    return {
        "positions": np.random.rand(5, 2),
        "sources": np.random.rand(5, 16, 16),
        "masks": np.ones((5, 16, 16)),
        "seds": np.random.rand(5, 3, 2),
    }


@pytest.fixture
def dummy_test_data():
    return {
        "positions": np.random.rand(3, 2),
        "sources": np.random.rand(3, 16, 16),
        "masks": np.ones((3, 16, 16)),
        "seds": np.random.rand(3, 3, 2),
    }


@pytest.fixture
def base_adapter(mocker, dummy_train_data, dummy_test_data):
    """Mock DataAdapter with train/test DatasetContainers."""
    adapter = mocker.Mock(spec=DataAdapter)
    adapter.train_data = DatasetContainer(dummy_train_data)
    adapter.test_data = DatasetContainer(dummy_test_data)
    return adapter


# ---- Tests ----
def test_train_inputs_returns_positions_and_seds(base_adapter):
    """Test train inputs contain positions and seds."""
    tda = TrainingDataAdapter(base_adapter)
    inputs = tda.train_inputs
    assert isinstance(inputs, list)
    assert len(inputs) == 2
    np.testing.assert_array_equal(inputs[0], base_adapter.train_data["positions"])
    np.testing.assert_array_equal(inputs[1], base_adapter.train_data["seds"])


def test_validation_inputs_returns_positions_and_seds(base_adapter):
    """Test validation inputs contain positions and seds."""
    tda = TrainingDataAdapter(base_adapter)
    inputs = tda.validation_inputs
    assert isinstance(inputs, list)
    assert len(inputs) == 2
    np.testing.assert_array_equal(inputs[0], base_adapter.test_data["positions"])
    np.testing.assert_array_equal(inputs[1], base_adapter.test_data["seds"])


def test_train_targets_mse(base_adapter):
    """Test train targets contains sources for mse loss."""
    tda = TrainingDataAdapter(base_adapter, loss_type="mse")
    targets = tda.train_targets
    np.testing.assert_array_equal(targets, base_adapter.train_data["sources"])


def test_validation_targets_mse(base_adapter):
    """Test validation targets contains sources for mse loss."""
    tda = TrainingDataAdapter(base_adapter, loss_type="mse")
    targets = tda.validation_targets
    np.testing.assert_array_equal(targets, base_adapter.test_data["sources"])


@pytest.mark.parametrize("loss_type", ["mask_mse", "mask_mse_fitted_flux"])
def test_train_targets_mask_mse(base_adapter, loss_type):
    """Test sources and masks are packed for the masked losses."""
    tda = TrainingDataAdapter(base_adapter, loss_type=loss_type)
    targets = tda.train_targets
    assert isinstance(targets, tf.Tensor)
    # shape check: last dimension stacked
    assert targets.shape[-1] == 2
    np.testing.assert_array_equal(targets[..., 0], base_adapter.train_data["sources"])
    np.testing.assert_array_equal(targets[..., 1], base_adapter.train_data["masks"])


@pytest.mark.parametrize("loss_type", ["mask_mse", "mask_mse_fitted_flux"])
def test_validation_targets_mask_mse(base_adapter, loss_type):
    tda = TrainingDataAdapter(base_adapter, loss_type=loss_type)
    targets = tda.validation_targets
    assert isinstance(targets, tf.Tensor)
    assert targets.shape[-1] == 2
    np.testing.assert_array_equal(targets[..., 0], base_adapter.test_data["sources"])
    np.testing.assert_array_equal(targets[..., 1], base_adapter.test_data["masks"])


@pytest.mark.parametrize("loss_type", ["mask_mse", "mask_mse_fitted_flux"])
def test_mask_mse_raises_if_train_masks_missing(base_adapter, loss_type):
    base_adapter.train_data.pop("masks")
    # keep validation masks
    with pytest.raises(ValueError, match=f"{loss_type} requires masks for train"):
        TrainingDataAdapter(base_adapter, loss_type=loss_type)


@pytest.mark.parametrize("loss_type", ["mask_mse", "mask_mse_fitted_flux"])
def test_mask_mse_raises_if_validation_masks_missing(base_adapter, loss_type):
    base_adapter.test_data.pop("masks")
    # keep train masks
    with pytest.raises(ValueError, match=f"{loss_type} requires masks for validation"):
        TrainingDataAdapter(base_adapter, loss_type=loss_type)


def test_inputs_without_seds(base_adapter):
    base_adapter.train_data.pop("seds")
    base_adapter.test_data.pop("seds")
    tda = TrainingDataAdapter(base_adapter)
    train_inputs = tda.train_inputs
    val_inputs = tda.validation_inputs
    # seds should be omitted if missing
    assert len(train_inputs) == 1
    assert np.array_equal(train_inputs[0], base_adapter.train_data["positions"])
    assert len(val_inputs) == 1
    assert np.array_equal(val_inputs[0], base_adapter.test_data["positions"])


def test_split_provenance_is_forwarded(base_adapter):
    """The training adapter exposes the base adapter's split indices."""
    base_adapter.train_indices = np.array([0, 2, 4, 5, 7])
    base_adapter.test_indices = np.array([1, 3, 6])
    flags = np.zeros(8, dtype=bool)
    flags[base_adapter.train_indices] = True
    base_adapter.is_training = flags

    tda = TrainingDataAdapter(base_adapter)
    np.testing.assert_array_equal(tda.train_indices, [0, 2, 4, 5, 7])
    np.testing.assert_array_equal(tda.validation_indices, [1, 3, 6])
    np.testing.assert_array_equal(tda.is_training, flags)
