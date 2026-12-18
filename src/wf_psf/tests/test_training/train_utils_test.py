# test_train_utils.py
import pytest
import tensorflow as tf
import numpy as np
from unittest.mock import patch, MagicMock, call
from wf_psf.training import train_utils


@pytest.fixture
def mock_data():
    # Dummy data for training
    inputs = np.random.randn(
        10, 64, 64, 3
    )  # Example input data (10 samples, 64x64x3 images)
    outputs = np.random.randn(
        10, 64, 64, 1
    )  # Example output data (10 samples, 64x64x1 labels)
    return inputs, outputs


@pytest.fixture
def mock_model():
    # Create a mock model to simulate TensorFlow's `fit` method
    mock_model = MagicMock()
    mock_model.fit.return_value = MagicMock()  # Mock the returned history object
    return mock_model


@pytest.fixture
def mock_noise_estimator():
    """Mock the NoiseEstimator class to return a fixed noise estimate."""
    with patch("wf_psf.training.train_utils.NoiseEstimator") as MockNoiseEstimator:
        mock_instance = MockNoiseEstimator.return_value
        mock_instance.estimate_noise_batch.side_effect = (
            lambda images, masks=None: np.array([np.std(img) for img in images])
        )
        yield mock_instance


@pytest.fixture
def mock_test_setup(mock_model, mock_data):
    """Fixture setting up common test parameters and including mock model and data."""
    inputs, outputs = mock_data
    return {
        "mock_model": mock_model,
        "inputs": inputs,
        "outputs": outputs,
        "validation_data": MagicMock(),
        "batch_size": 32,
        "learning_rate_param": 1e-2,
        "learning_rate_non_param": 1.0,
        "n_epochs_param": 20,
        "n_epochs_non_param": 100,
        "param_optim": None,
        "non_param_optim": None,
        "param_loss": None,
        "non_param_loss": None,
        "param_metrics": None,
        "non_param_metrics": None,
        "first_run": False,
        "use_sample_weights": False,
        "verbose": 1,
    }


def test_configure_optimizer_and_loss_default_configuration():
    learning_rate = 0.01
    optimizer, loss, metrics = train_utils.configure_optimizer_and_loss(learning_rate)

    assert isinstance(optimizer, tf.keras.optimizers.Adam)
    assert optimizer.learning_rate.numpy() == pytest.approx(learning_rate)
    assert isinstance(loss, tf.keras.losses.MeanSquaredError)
    assert len(metrics) == 1 and isinstance(
        metrics[0], tf.keras.metrics.MeanSquaredError
    )


def test_configure_optimizer_and_loss_custom_optimizer():
    custom_optimizer = tf.keras.optimizers.SGD(learning_rate=0.02)
    learning_rate = 0.01  # Should be ignored since custom optimizer is used
    optimizer, _, _ = train_utils.configure_optimizer_and_loss(
        learning_rate, optimizer=custom_optimizer
    )

    assert isinstance(optimizer, tf.keras.optimizers.SGD)
    assert optimizer.learning_rate.numpy() == pytest.approx(
        0.02
    )  # Ensure it uses the custom learning rate


def test_configure_optimizer_and_loss_custom_loss():
    custom_loss = tf.keras.losses.MeanAbsoluteError()
    _, loss, _ = train_utils.configure_optimizer_and_loss(0.01, loss=custom_loss)

    assert isinstance(loss, tf.keras.losses.MeanAbsoluteError)


def test_configure_optimizer_and_loss_custom_metrics():
    custom_metrics = [
        tf.keras.metrics.MeanAbsoluteError(),
        tf.keras.metrics.RootMeanSquaredError(),
    ]
    _, _, metrics = train_utils.configure_optimizer_and_loss(
        0.01, metrics=custom_metrics
    )

    assert len(metrics) == 2
    assert isinstance(metrics[0], tf.keras.metrics.MeanAbsoluteError)
    assert isinstance(metrics[1], tf.keras.metrics.RootMeanSquaredError)


def test_learning_rate_affects_default_optimizer():
    learning_rate = 0.005
    optimizer, _, _ = train_utils.configure_optimizer_and_loss(learning_rate)

    assert isinstance(optimizer, tf.keras.optimizers.Adam)
    assert optimizer.learning_rate.numpy() == pytest.approx(learning_rate)


@pytest.mark.parametrize(
    "masks",
    [
        None,
        np.random.randint(0, 2, size=(5, 32, 32)).astype(bool),  # Per-image mask
    ],
)
def test_calculate_sample_weights_integration(masks):
    """Test sample weight computation with real (unmocked) noise estimation."""
    batch_size, height, width = 5, 32, 32
    images = np.random.rand(batch_size, height, width)

    result = train_utils.calculate_sample_weights(images, masks=masks)

    assert isinstance(result, np.ndarray)
    assert result.shape == (batch_size,)  # Expecting one weight per sample
    assert np.all(result > 0)  # Weights should be positive
    assert np.isclose(
        np.median(result), 1, atol=0.1
    )  # Weights should be scaled around 1


def test_calculate_sample_weights_unit(mock_noise_estimator):
    """Test sample weighting strategy with random images."""
    images = np.random.rand(10, 32, 32)  # 10 images of size 32x32
    result = train_utils.calculate_sample_weights(images)

    # Check the type and shape of the result
    assert isinstance(result, np.ndarray)
    assert result.shape == (10,)  # Should return weights for each image

    # Check that the weights are positive
    assert np.all(result > 0)

    # Check that the median of the weights is around 1
    assert np.isclose(np.median(result), 1, atol=0.1)


def test_calculate_sample_weights_high_variance(mock_noise_estimator):
    """Test case for high variance (noisy images)."""
    # Create high variance images with more noise
    images = np.random.normal(loc=0.0, scale=10.0, size=(5, 32, 32))  # Larger noise

    # Calculate sample weights
    weights = train_utils.calculate_sample_weights(images)

    # Compare with weights from a small variance case
    small_variance_images = np.random.normal(
        loc=0.0, scale=1e-6, size=(5, 32, 32)
    )  # Small noise
    small_variance_weights = train_utils.calculate_sample_weights(small_variance_images)

    # Check if the median of the high variance weights is smaller than the median of the low variance weights
    assert np.median(weights) <= np.median(small_variance_weights), (
        f"High variance weights' median should be smaller than low variance weights' median: "
        f"{np.median(weights)} vs {np.median(small_variance_weights)}"
    )

    # Optionally check if weights are within a reasonable range (non-negative, etc.)
    assert np.all(weights >= 0), f"Weights are negative: {weights}"


@pytest.mark.parametrize(
    "loss_name",
    [
        None,
        "mean_squared_error",
        "some_other_loss",
        "non_masked_loss",
        "unmasked_mse_loss",
        "masked",
    ],
)
def test_resolve_training_outputs_unmasked_loss(loss_name):
    """Test that for a non-"masked_"-prefixed loss name, outputs pass through unchanged and masks is None."""
    outputs = np.random.rand(4, 8, 8)
    images, masks = train_utils._resolve_training_outputs(outputs, loss_name)

    assert images is outputs
    assert masks is None


@pytest.mark.parametrize(
    "loss_name", ["masked_mean_squared_error", "masked_huber_error"]
)
def test_resolve_training_outputs_masked_loss(loss_name):
    """Test that any loss name starting with "masked_" splits outputs into images
    and an inverted boolean mask, so new masked losses work without code changes."""
    batch_size, height, width = 4, 8, 8
    images = np.random.rand(batch_size, height, width)
    raw_masks = np.random.randint(0, 2, size=(batch_size, height, width))
    outputs = np.stack([images, raw_masks], axis=-1)

    resolved_images, resolved_masks = train_utils._resolve_training_outputs(
        outputs, loss_name
    )

    np.testing.assert_array_equal(resolved_images, images)
    np.testing.assert_array_equal(resolved_masks, np.array(1 - raw_masks, dtype=bool))


def test_calculate_sample_weights_uses_noise_estimator_batch():
    """Test that calculate_sample_weights delegates noise estimation to NoiseEstimator.estimate_noise_batch."""
    batch_size, height, width = 5, 32, 32
    images = np.random.rand(batch_size, height, width)
    masks = np.random.randint(0, 2, size=(batch_size, height, width)).astype(bool)

    fake_sigma = np.linspace(1.0, 2.0, batch_size)
    with patch("wf_psf.training.train_utils.NoiseEstimator") as MockNoiseEstimator:
        mock_instance = MockNoiseEstimator.return_value
        mock_instance.estimate_noise_batch.return_value = fake_sigma

        result = train_utils.calculate_sample_weights(images, masks)

    mock_instance.estimate_noise_batch.assert_called_once()
    # Passed the same images and masks through, with no knowledge of any loss
    called_images, called_masks = mock_instance.estimate_noise_batch.call_args[0][:2]
    assert called_images is images
    assert called_masks is masks

    # Weights are the median-normalised inverse variance of the returned sigma
    expected = 1 / fake_sigma**2
    expected /= np.median(expected)
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    "loss_function, metric_function",
    [
        (tf.keras.losses.MeanSquaredError(), tf.keras.metrics.MeanSquaredError()),
        (
            train_utils.MaskedMeanSquaredError(),
            train_utils.MaskedMeanSquaredErrorMetric(),
        ),
        (
            train_utils.MaskedMeanSquaredErrorFittedFlux(),
            train_utils.MaskedMeanSquaredErrorFittedFluxMetric(),
        ),
        (
            train_utils.MaskedMeanSquaredErrorRenormalised(),
            train_utils.MaskedMeanSquaredErrorRenormalisedMetric(),
        ),
    ],
)
@pytest.mark.parametrize("sample_weight", [None, np.random.randn(10)])
def test_train_cycle_part(
    mock_test_setup, loss_function, metric_function, sample_weight
):
    """Test the training cycle part for different loss functions and sample weights."""
    mock_model = mock_test_setup["mock_model"]
    inputs = mock_test_setup["inputs"]
    outputs = mock_test_setup["outputs"]
    batch_size = 2
    epochs = 1
    validation_data = None
    sample_weight = sample_weight
    verbose = mock_test_setup["verbose"]

    # Test the training function when sample weights are not used
    optimizer = tf.keras.optimizers.Adam()
    metrics = [metric_function]

    # Call the function (mocking the model's `fit` method)
    result = train_utils.train_cycle_part(
        psf_model=mock_model,
        inputs=inputs,
        outputs=outputs,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=validation_data,
        optimizer=optimizer,
        loss=loss_function,
        metrics=metrics,
        callbacks=None,
        sample_weight=sample_weight,
        verbose=verbose,
    )

    # Ensure the model was compiled at least once
    mock_model.compile.assert_called_once()

    # Retrieve the actual compile call arguments
    compile_kwargs = mock_model.compile.call_args.kwargs

    # Verify that the relevant arguments match expectations
    assert compile_kwargs["optimizer"] == optimizer
    assert compile_kwargs["loss"] == loss_function
    assert compile_kwargs["metrics"] == [metric_function]

    # Assert that the `fit` method was called with the correct arguments
    mock_model.fit.assert_called_once_with(
        x=inputs,
        y=outputs,
        batch_size=2,
        epochs=1,
        validation_data=validation_data,
        callbacks=None,
        sample_weight=sample_weight,
        verbose=1,
    )

    # Verify the result of the training function
    assert result is not None


@pytest.mark.parametrize(
    "cycle_def, param_train, non_param_train, param_zero, non_param_zero",
    [
        pytest.param("parametric", True, False, False, False, id="train-parametric"),
        pytest.param(
            "non-parametric", False, True, False, False, id="train-non-parametric"
        ),
        pytest.param("complete", True, True, False, False, id="train-complete"),
        pytest.param(
            "only-parametric", True, False, True, False, id="train-only-parametric"
        ),
        pytest.param(
            "only-non-parametric",
            False,
            True,
            False,
            True,
            id="train-only-non-parametric",
        ),
    ],
)
def test_general_train_cycle_handles_cycle_def(
    mock_test_setup, cycle_def, param_train, non_param_train, param_zero, non_param_zero
):
    # Unpack test setup
    mock_model = mock_test_setup["mock_model"]

    # Dummy inputs, outputs, and validation data
    inputs = tf.random.normal((10, 5))
    outputs = tf.random.normal((10, 1))
    validation_data = (tf.random.normal((5, 5)), tf.random.normal((5, 1)))

    # Call the function
    train_utils.general_train_cycle(
        psf_model=mock_model,
        inputs=inputs,
        outputs=outputs,
        validation_data=validation_data,
        batch_size=2,
        learning_rate_param=0.01,
        learning_rate_non_param=1.0,
        n_epochs_param=10,
        n_epochs_non_param=20,
        cycle_def=cycle_def,
    )

    # Assertions for setting parts to zero
    if param_zero:
        mock_model.set_zero_nonparam.assert_called_once()
    else:
        mock_model.set_zero_nonparam.assert_not_called()

    if non_param_zero:
        mock_model.get_coeff_matrix.assert_called_once()
        mock_model.assign_coeff_matrix.assert_called_once()
    else:
        mock_model.get_coeff_matrix.assert_not_called()
        mock_model.assign_coeff_matrix.assert_not_called()

    # Assertions for training layers
    expected_calls = []
    if param_train:
        expected_calls.append(call(param_bool=True, nonparam_bool=False))
    if non_param_train:
        expected_calls.append(call(param_bool=False, nonparam_bool=True))

    mock_model.set_trainable_layers.assert_has_calls(expected_calls, any_order=False)


def test_general_train_cycle_resolves_images_and_masks_for_masked_loss(
    mock_test_setup,
):
    """Test that general_train_cycle unpacks image/mask from outputs when the loss is masked,
    before calculate_sample_weights ever sees the data."""
    mock_model = mock_test_setup["mock_model"]
    inputs = mock_test_setup["inputs"]

    batch_size, height, width = 4, 8, 8
    images = np.random.rand(batch_size, height, width)
    raw_masks = np.random.randint(0, 2, size=(batch_size, height, width))
    outputs = np.stack([images, raw_masks], axis=-1)

    with patch(
        "wf_psf.training.train_utils.calculate_sample_weights"
    ) as mock_calculate_sample_weights:
        mock_calculate_sample_weights.return_value = np.ones(batch_size)
        train_utils.general_train_cycle(
            psf_model=mock_model,
            inputs=inputs,
            outputs=outputs,
            validation_data=mock_test_setup["validation_data"],
            batch_size=mock_test_setup["batch_size"],
            learning_rate_param=mock_test_setup["learning_rate_param"],
            learning_rate_non_param=mock_test_setup["learning_rate_non_param"],
            n_epochs_param=mock_test_setup["n_epochs_param"],
            n_epochs_non_param=mock_test_setup["n_epochs_non_param"],
            param_loss=train_utils.MaskedMeanSquaredError(),
            use_sample_weights=True,
            cycle_def="parametric",
        )

    mock_calculate_sample_weights.assert_called_once()
    called_images, called_masks = mock_calculate_sample_weights.call_args[0][:2]
    np.testing.assert_array_equal(called_images, images)
    np.testing.assert_array_equal(called_masks, np.array(1 - raw_masks, dtype=bool))


def test_general_train_cycle_skips_sample_weights_when_disabled(mock_test_setup):
    """Test that general_train_cycle leaves sample_weight as None and never calls
    calculate_sample_weights when use_sample_weights is False."""
    mock_model = mock_test_setup["mock_model"]

    with (
        patch(
            "wf_psf.training.train_utils.calculate_sample_weights"
        ) as mock_calculate_sample_weights,
        patch("wf_psf.training.train_utils.train_cycle_part") as mock_train_cycle_part,
    ):
        mock_train_cycle_part.return_value = MagicMock()
        train_utils.general_train_cycle(
            psf_model=mock_model,
            inputs=mock_test_setup["inputs"],
            outputs=mock_test_setup["outputs"],
            validation_data=mock_test_setup["validation_data"],
            batch_size=mock_test_setup["batch_size"],
            learning_rate_param=mock_test_setup["learning_rate_param"],
            learning_rate_non_param=mock_test_setup["learning_rate_non_param"],
            n_epochs_param=mock_test_setup["n_epochs_param"],
            n_epochs_non_param=mock_test_setup["n_epochs_non_param"],
            use_sample_weights=False,
            cycle_def="parametric",
        )

    mock_calculate_sample_weights.assert_not_called()
    _, train_cycle_part_kwargs = mock_train_cycle_part.call_args
    assert train_cycle_part_kwargs["sample_weight"] is None


def test_get_callbacks():
    # Test when both are None
    assert train_utils.get_callbacks(None, None) is None

    # Test when one is None
    assert train_utils.get_callbacks(None, ["callback1"]) == ["callback1"]
    assert train_utils.get_callbacks(["callback1"], None) == ["callback1"]

    # Test when both have values
    assert train_utils.get_callbacks(["callback1"], ["callback2"]) == [
        "callback1",
        "callback2",
    ]

    # Test when one is an empty list
    assert train_utils.get_callbacks([], ["callback2"]) == ["callback2"]
    assert train_utils.get_callbacks(["callback1"], []) == ["callback1"]


@pytest.mark.parametrize(
    "cycle_def, param_callback, non_param_callback, general_callback",
    [
        (
            "complete",
            [MagicMock(name="param_callback1")],
            [MagicMock(name="non_param_callback1")],
            [MagicMock(name="general_callback1")],
        ),
        (
            "parametric",
            [MagicMock(name="param_callback2")],
            None,
            [MagicMock(name="general_callback2")],
        ),
        (
            "non-parametric",
            None,
            [MagicMock(name="non_param_callback2")],
            [MagicMock(name="general_callback2")],
        ),
    ],
)
def test_general_train_cycle_with_callbacks(
    mock_test_setup, cycle_def, param_callback, non_param_callback, general_callback
):
    """Test general_train_cycle with different cycle_def and callback configurations."""
    # Unpack test setup
    mock_model = mock_test_setup["mock_model"]

    # Expected callback lists
    parametric_callbacks = (
        (param_callback or []) + general_callback
        if cycle_def in ["complete", "parametric"]
        else None
    )
    non_parametric_callbacks = (
        (non_param_callback or []) + general_callback
        if cycle_def in ["complete", "non-parametric"]
        else None
    )

    with (
        patch("wf_psf.training.train_utils.get_callbacks") as mock_get_callbacks,
        patch("wf_psf.training.train_utils.train_cycle_part") as mock_train_cycle_part,
    ):
        # Define side effect behavior dynamically
        callback_side_effects = []
        if parametric_callbacks:
            callback_side_effects.append(parametric_callbacks)
        if non_parametric_callbacks:
            callback_side_effects.append(non_parametric_callbacks)

        mock_get_callbacks.side_effect = callback_side_effects
        mock_train_cycle_part.return_value = (mock_model, MagicMock())

        # Call function under test
        psf_model, hist_param, hist_non_param = train_utils.general_train_cycle(
            mock_model,
            mock_test_setup["inputs"],
            mock_test_setup["outputs"],
            mock_test_setup["validation_data"],
            mock_test_setup["batch_size"],
            mock_test_setup["learning_rate_param"],
            mock_test_setup["learning_rate_non_param"],
            mock_test_setup["n_epochs_param"],
            mock_test_setup["n_epochs_non_param"],
            mock_test_setup["param_optim"],
            mock_test_setup["non_param_optim"],
            mock_test_setup["param_loss"],
            mock_test_setup["non_param_loss"],
            mock_test_setup["param_metrics"],
            mock_test_setup["non_param_metrics"],
            param_callback,
            non_param_callback,
            general_callback,
            mock_test_setup["first_run"],
            cycle_def,
            mock_test_setup["use_sample_weights"],
            mock_test_setup["verbose"],
        )

        # Validate calls to get_callbacks
        expected_callback_calls = [
            (param_callback, general_callback) if param_callback else None,
            (non_param_callback, general_callback) if non_param_callback else None,
        ]
        for call in expected_callback_calls:
            if call:
                mock_get_callbacks.assert_any_call(*call)

        # Assertions based on cycle_def
        assert psf_model is not None
        if cycle_def in ("complete", "parametric"):
            assert hist_param is not None
        if cycle_def in ("complete", "non-parametric"):
            assert hist_non_param is not None

        # Ensure correct number of train_cycle_part calls
        assert mock_train_cycle_part.call_count == len(callback_side_effects)

        # Validate train_cycle_part calls
        expected_calls = []
        if parametric_callbacks:
            expected_calls.append(("parametric", 20, parametric_callbacks))
        if non_parametric_callbacks:
            expected_calls.append(("non-parametric", 100, non_parametric_callbacks))

        for idx, (cycle_part, epochs, callbacks) in enumerate(expected_calls):
            call_args = mock_train_cycle_part.call_args_list[idx][1]
            assert call_args["cycle_part"] == cycle_part
            assert call_args["epochs"] == epochs
            assert call_args["callbacks"] == callbacks


# ---- Masked MSE with a fitted flux per star (loss: mask_mse_fitted_flux) ----


def _gaussian_stamps(n_stars=4, size=16, seed=0):
    """Return normalised Gaussian PSFs (n, size, size) with random widths/centres."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    stamps = []
    for _ in range(n_stars):
        cx, cy = rng.uniform(size / 2 - 1.5, size / 2 + 0.5, 2)
        sigma = rng.uniform(1.2, 2.5)
        psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma**2))
        stamps.append(psf / psf.sum())
    return np.stack(stamps)


def _random_masks(shape, fraction=0.2, seed=1):
    """Return binary masks (1 = excluded pixel) with the given masked fraction."""
    rng = np.random.default_rng(seed)
    return (rng.random(shape) < fraction).astype(np.float64)


def test_masked_fitted_flux_matches_closed_form():
    """The flux is sum(v y p) / sum(v p^2) over unmasked pixels (v = 1 - mask)."""
    rng = np.random.default_rng(2)
    y_pred = _gaussian_stamps()
    y_true = 1.7 * y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)

    flux = train_utils.masked_fitted_flux(y_true, y_pred, mask).numpy()

    visible = 1 - mask
    expected = (visible * y_true * y_pred).sum(axis=(1, 2)) / (visible * y_pred**2).sum(
        axis=(1, 2)
    )
    assert flux.shape == (y_pred.shape[0],)
    np.testing.assert_allclose(flux, expected, rtol=1e-12)


def test_masked_fitted_flux_is_clipped_and_zero_without_visible_flux():
    """A negative least-squares flux is clipped to 0, and a prediction with no
    flux on the unmasked pixels gets 0 instead of NaN."""
    y_pred = _gaussian_stamps(n_stars=2)
    y_true = y_pred.copy()
    y_true[0] *= -1.0  # anti-correlated target: least-squares flux < 0
    mask = np.zeros_like(y_pred)
    mask[1] = 1.0  # every pixel of the second star is masked

    flux = train_utils.masked_fitted_flux(y_true, y_pred, mask).numpy()

    np.testing.assert_array_equal(flux, [0.0, 0.0])


def test_masked_mse_fitted_flux_is_zero_for_true_psf_on_renormalised_stamp():
    """A stamp normalised to unit sum over its unmasked pixels is 1/(1 - f) too
    bright there. masked_mse penalises the true PSF for it; the fitted-flux loss
    does not."""
    psf = _gaussian_stamps()
    mask = _random_masks(psf.shape, fraction=0.3)
    visible = 1 - mask
    y_true = visible * psf / (visible * psf).sum(axis=(1, 2), keepdims=True)

    assert train_utils.masked_mse(y_true, psf, mask).numpy() > 0
    np.testing.assert_allclose(
        train_utils.masked_mse_fitted_flux(y_true, psf, mask).numpy(),
        0.0,
        atol=1e-20,
    )


@pytest.mark.parametrize("sample_weight", [None, np.array([0.5, 2.0, 0.0, 1.0])])
def test_masked_mse_fitted_flux_equals_masked_mse_of_scaled_prediction(sample_weight):
    """The loss is masked_mse of the prediction scaled by its fitted flux,
    including the per-sample weights."""
    rng = np.random.default_rng(3)
    y_pred = _gaussian_stamps()
    y_true = 2.0 * y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)
    flux = train_utils.masked_fitted_flux(y_true, y_pred, mask).numpy()

    loss = train_utils.masked_mse_fitted_flux(y_true, y_pred, mask, sample_weight)
    expected = train_utils.masked_mse(
        y_true, flux[:, None, None] * y_pred, mask, sample_weight
    )

    np.testing.assert_allclose(loss.numpy(), expected.numpy(), rtol=1e-12)


def test_masked_mse_fitted_flux_is_invariant_to_prediction_scale():
    """Only the shape of the prediction matters, not its normalisation."""
    rng = np.random.default_rng(4)
    y_pred = _gaussian_stamps()
    y_true = y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)

    reference = train_utils.masked_mse_fitted_flux(y_true, y_pred, mask).numpy()
    for scale in (0.1, 3.0, 50.0):
        np.testing.assert_allclose(
            train_utils.masked_mse_fitted_flux(y_true, scale * y_pred, mask).numpy(),
            reference,
            rtol=1e-10,
        )


def test_masked_mse_fitted_flux_gradient_equals_profiled_loss_gradient():
    """With the flux under stop_gradient, the gradient equals that of the loss
    with the flux profiled out (the flux derivative term vanishes at the
    least-squares flux)."""
    rng = np.random.default_rng(5)
    psf = _gaussian_stamps()
    y_true = psf + 1e-3 * rng.standard_normal(psf.shape)
    mask = _random_masks(psf.shape)
    y_pred = tf.Variable(psf * rng.uniform(0.8, 1.2, psf.shape))

    with tf.GradientTape() as tape:
        loss = train_utils.masked_mse_fitted_flux(y_true, y_pred, mask)
    grad_stopped = tape.gradient(loss, y_pred).numpy()

    with tf.GradientTape() as tape:
        flux = train_utils.masked_fitted_flux(y_true, y_pred, mask)
        profiled = train_utils.masked_mse(y_true, flux[:, None, None] * y_pred, mask)
    grad_profiled = tape.gradient(profiled, y_pred).numpy()

    np.testing.assert_allclose(loss.numpy(), profiled.numpy(), rtol=1e-12)
    np.testing.assert_allclose(
        grad_stopped, grad_profiled, rtol=1e-8, atol=1e-12 * np.abs(grad_profiled).max()
    )


def test_masked_mse_fitted_flux_accepts_mixed_dtypes():
    """float32 targets and masks with a float64 prediction (or the reverse) work,
    in the prediction's dtype, as with a Keras loss."""
    y_pred = _gaussian_stamps()
    y_true = (1.2 * y_pred).astype(np.float32)
    mask = _random_masks(y_pred.shape).astype(np.float32)

    loss64 = train_utils.masked_mse_fitted_flux(y_true, y_pred, mask)
    loss32 = train_utils.masked_mse_fitted_flux(
        y_true.astype(np.float64), y_pred.astype(np.float32), mask
    )

    assert loss64.dtype == tf.float64 and loss32.dtype == tf.float32
    np.testing.assert_allclose(loss64.numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(loss32.numpy(), 0.0, atol=1e-10)


def test_masked_mean_squared_error_fitted_flux_loss_unpacks_targets_and_masks():
    """The Keras loss reads targets and masks from the stacked y_true, and its
    name starts with "masked_" so the training loop splits the outputs."""
    rng = np.random.default_rng(6)
    y_pred = _gaussian_stamps()
    y_true = 1.3 * y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)
    stacked = tf.stack([y_true, mask], axis=-1)
    loss_fn = train_utils.MaskedMeanSquaredErrorFittedFlux()

    np.testing.assert_allclose(
        loss_fn(stacked, y_pred).numpy(),
        train_utils.masked_mse_fitted_flux(y_true, y_pred, mask).numpy(),
        rtol=1e-12,
    )

    images, valid = train_utils._resolve_training_outputs(stacked, loss_fn.name)
    np.testing.assert_array_equal(images, y_true)
    np.testing.assert_array_equal(valid, mask == 0)


def test_masked_mean_squared_error_fitted_flux_metric_averages_batches():
    """The metric is the mean of the per-batch losses and resets to empty."""
    rng = np.random.default_rng(7)
    metric = train_utils.MaskedMeanSquaredErrorFittedFluxMetric()
    assert metric.name.startswith("masked_")
    losses = []
    for seed in (10, 11):
        y_pred = _gaussian_stamps(seed=seed).astype(np.float32)
        y_true = (y_pred + 1e-3 * rng.standard_normal(y_pred.shape)).astype(np.float32)
        mask = _random_masks(y_pred.shape, seed=seed).astype(np.float32)
        metric.update_state(tf.stack([y_true, mask], axis=-1), y_pred)
        losses.append(train_utils.masked_mse_fitted_flux(y_true, y_pred, mask).numpy())

    np.testing.assert_allclose(metric.result().numpy(), np.mean(losses), rtol=1e-5)
    metric.reset_state()
    assert metric.batch_count.numpy() == 0


# ---- Masked MSE of the renormalised prediction (loss: mask_mse_renormalised) ----


def test_masked_renormalise_divides_by_the_visible_sum():
    """Each prediction is divided by its sum over the unmasked pixels, so it
    sums to 1 there, and a target normalised the same way leaves a residual
    that sums to 0 over those pixels (the flux budget)."""
    y_pred = 3.0 * _gaussian_stamps()
    mask = _random_masks(y_pred.shape, fraction=0.3)
    visible = 1 - mask

    renormalised = train_utils.masked_renormalise(y_pred, mask).numpy()

    expected = y_pred / (visible * y_pred).sum(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(renormalised, expected, rtol=1e-12)
    np.testing.assert_allclose((visible * renormalised).sum(axis=(1, 2)), 1.0)
    rng = np.random.default_rng(8)
    y_true = visible * (_gaussian_stamps(seed=9) + 1e-3 * rng.random(y_pred.shape))
    y_true /= y_true.sum(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(
        (visible * (y_true - renormalised)).sum(axis=(1, 2)), 0.0, atol=1e-12
    )


def test_masked_renormalise_is_zero_without_visible_flux():
    """A prediction with no flux on the unmasked pixels gets 0, not NaN."""
    y_pred = _gaussian_stamps(n_stars=2)
    mask = np.zeros_like(y_pred)
    mask[1] = 1.0  # every pixel of the second star is masked

    renormalised = train_utils.masked_renormalise(y_pred, mask).numpy()

    assert np.all(np.isfinite(renormalised))
    np.testing.assert_array_equal(renormalised[1], 0.0)


def test_masked_mse_renormalised_is_zero_for_true_psf_on_renormalised_stamp():
    """A stamp normalised to unit sum over its unmasked pixels is fitted
    exactly by the true PSF, which masked_mse penalises."""
    psf = _gaussian_stamps()
    mask = _random_masks(psf.shape, fraction=0.3)
    visible = 1 - mask
    y_true = visible * psf / (visible * psf).sum(axis=(1, 2), keepdims=True)

    assert train_utils.masked_mse(y_true, psf, mask).numpy() > 0
    np.testing.assert_allclose(
        train_utils.masked_mse_renormalised(y_true, psf, mask).numpy(),
        0.0,
        atol=1e-20,
    )


def test_masked_mse_renormalised_equals_masked_mse_without_masked_pixels():
    """With no masked pixel and a prediction summing to 1, nothing changes."""
    rng = np.random.default_rng(12)
    y_pred = _gaussian_stamps()
    y_true = y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = np.zeros_like(y_pred)

    np.testing.assert_allclose(
        train_utils.masked_mse_renormalised(y_true, y_pred, mask).numpy(),
        train_utils.masked_mse(y_true, y_pred, mask).numpy(),
        rtol=1e-12,
    )


@pytest.mark.parametrize("sample_weight", [None, np.array([0.5, 2.0, 0.0, 1.0])])
def test_masked_mse_renormalised_equals_masked_mse_of_renormalised_prediction(
    sample_weight,
):
    """The loss is masked_mse of the renormalised prediction, including the
    per-sample weights."""
    rng = np.random.default_rng(13)
    y_pred = _gaussian_stamps()
    y_true = 2.0 * y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)
    renormalised = train_utils.masked_renormalise(y_pred, mask)

    loss = train_utils.masked_mse_renormalised(y_true, y_pred, mask, sample_weight)
    expected = train_utils.masked_mse(y_true, renormalised, mask, sample_weight)

    np.testing.assert_allclose(loss.numpy(), expected.numpy(), rtol=1e-12)


def test_masked_mse_renormalised_is_invariant_to_prediction_scale():
    """Only the shape of the prediction matters, not its normalisation."""
    rng = np.random.default_rng(14)
    y_pred = _gaussian_stamps()
    y_true = y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)

    reference = train_utils.masked_mse_renormalised(y_true, y_pred, mask).numpy()
    for scale in (0.1, 3.0, 50.0):
        np.testing.assert_allclose(
            train_utils.masked_mse_renormalised(y_true, scale * y_pred, mask).numpy(),
            reference,
            rtol=1e-10,
        )


def test_masked_mse_renormalised_sees_a_halo_that_the_fitted_flux_misses():
    """Moving 5 % of the light from the star into a faint halo over the outer
    pixels: the fitted flux rescales the core and the loss hardly changes,
    whereas renormalising keeps the flux budget, so the core deficit counts."""
    size, s = 32, 0.05
    yy, xx = np.mgrid[:size, :size].astype(np.float64)
    r = np.hypot(yy - 16.3, xx - 16.6)
    psf = np.exp(-(r**2) / (2 * 1.0**2))
    psf /= psf.sum()
    halo = (r > 6).astype(np.float64)
    halo /= halo.sum()
    mask = np.zeros((1, size, size))
    mask[0, 14:16, 18:24] = 1.0  # a masked block next to the core
    visible = 1 - mask
    y_true = visible * psf / (visible * psf).sum()
    y_pred = ((1 - s) * psf + s * halo)[None]

    fitted = train_utils.masked_mse_fitted_flux(y_true, y_pred, mask).numpy()
    renormalised = train_utils.masked_mse_renormalised(y_true, y_pred, mask).numpy()

    assert renormalised > 20 * fitted


def test_masked_mse_renormalised_gradient_goes_through_the_normalisation():
    """The gradient includes the derivative of the normalisation: the loss is
    invariant to the prediction's scale, so its gradient is orthogonal to the
    prediction (Euler), which a gradient stopped at the normaliser is not."""
    rng = np.random.default_rng(15)
    psf = _gaussian_stamps()
    y_true = psf + 1e-3 * rng.standard_normal(psf.shape)
    mask = _random_masks(psf.shape)
    y_pred = tf.Variable(psf * rng.uniform(0.8, 1.2, psf.shape))

    with tf.GradientTape() as tape:
        loss = train_utils.masked_mse_renormalised(y_true, y_pred, mask)
    grad = tape.gradient(loss, y_pred).numpy()

    with tf.GradientTape() as tape:
        total = tf.reduce_sum((1 - mask) * y_pred, axis=[1, 2])
        stopped = train_utils.masked_mse(
            y_true, y_pred / tf.stop_gradient(total)[:, None, None], mask
        )
    grad_stopped = tape.gradient(stopped, y_pred).numpy()

    scale = np.abs(grad).max() * np.abs(psf).sum(axis=(1, 2)).max()
    np.testing.assert_allclose(
        (grad * y_pred.numpy()).sum(axis=(1, 2)), 0.0, atol=1e-10 * scale
    )
    assert np.abs((grad_stopped * y_pred.numpy()).sum(axis=(1, 2))).max() > 1e-3 * scale


def test_masked_mse_renormalised_accepts_mixed_dtypes():
    """float32 targets and masks with a float64 prediction (or the reverse) work,
    in the prediction's dtype."""
    y_pred = _gaussian_stamps()
    mask = _random_masks(y_pred.shape)
    visible = 1 - mask
    y_true = visible * y_pred / (visible * y_pred).sum(axis=(1, 2), keepdims=True)
    y_true = y_true.astype(np.float32)

    loss64 = train_utils.masked_mse_renormalised(
        y_true, y_pred, mask.astype(np.float32)
    )
    loss32 = train_utils.masked_mse_renormalised(
        y_true.astype(np.float64), y_pred.astype(np.float32), mask
    )

    assert loss64.dtype == tf.float64 and loss32.dtype == tf.float32
    np.testing.assert_allclose(loss64.numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(loss32.numpy(), 0.0, atol=1e-10)


def test_masked_mean_squared_error_renormalised_loss_unpacks_targets_and_masks():
    """The Keras loss reads targets and masks from the stacked y_true, and its
    name starts with "masked_" so the training loop splits the outputs."""
    rng = np.random.default_rng(16)
    y_pred = _gaussian_stamps()
    y_true = 1.3 * y_pred + 1e-3 * rng.standard_normal(y_pred.shape)
    mask = _random_masks(y_pred.shape)
    stacked = tf.stack([y_true, mask], axis=-1)
    loss_fn = train_utils.MaskedMeanSquaredErrorRenormalised()

    np.testing.assert_allclose(
        loss_fn(stacked, y_pred).numpy(),
        train_utils.masked_mse_renormalised(y_true, y_pred, mask).numpy(),
        rtol=1e-12,
    )

    images, valid = train_utils._resolve_training_outputs(stacked, loss_fn.name)
    np.testing.assert_array_equal(images, y_true)
    np.testing.assert_array_equal(valid, mask == 0)


def test_masked_mean_squared_error_renormalised_metric_averages_batches():
    """The metric is the mean of the per-batch losses and resets to empty."""
    rng = np.random.default_rng(17)
    metric = train_utils.MaskedMeanSquaredErrorRenormalisedMetric()
    assert metric.name.startswith("masked_")
    losses = []
    for seed in (20, 21):
        y_pred = _gaussian_stamps(seed=seed).astype(np.float32)
        y_true = (y_pred + 1e-3 * rng.standard_normal(y_pred.shape)).astype(np.float32)
        mask = _random_masks(y_pred.shape, seed=seed).astype(np.float32)
        metric.update_state(tf.stack([y_true, mask], axis=-1), y_pred)
        losses.append(train_utils.masked_mse_renormalised(y_true, y_pred, mask).numpy())

    np.testing.assert_allclose(metric.result().numpy(), np.mean(losses), rtol=1e-5)
    metric.reset_state()
    assert metric.batch_count.numpy() == 0
