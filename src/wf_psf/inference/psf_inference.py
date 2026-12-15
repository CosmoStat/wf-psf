"""Inference.

A module which provides a `PSFInference` class to perform inference
with trained PSF models. It is able to load a trained model,
perform inference on a dataset of SEDs and positions, and generate polychromatic PSFs.

:Authors: Jennifer Pollack <jennifer.pollack@cea.fr>, Tobias Liaudat <tobias.liaudat@cea.fr>

"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
from wf_psf.data.data_adapter import StructureState, RepresentationState
from wf_psf.data.data_config_handler import DataConfigHandler
from wf_psf.data.data_adapter import DataAdapter
from wf_psf.data.factory import DataAdapterFactory
from wf_psf.data.schemas import DatasetMode
from wf_psf.inference.psf_dataset import PSFDataset
from wf_psf.psf_models import psf_models
from wf_psf.psf_models.psf_model_loader import load_trained_psf_model
from wf_psf.utils.read_config import read_conf, RecursiveNamespace
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)


class InferenceConfigHandler:
    """
    Handle configuration loading and management for PSF inference.

    This class manages the loading of inference, training, and data configuration
    files required for PSF inference operations.

    Parameters
    ----------
    inference_config_path : str
        Path to the inference configuration YAML file.

    Attributes
    ----------
    inference_config_path : str
        Path to the inference configuration file.
    inference_config : RecursiveNamespace
        Loaded inference configuration.
    training_config : RecursiveNamespace
        Loaded training configuration.
    data_config : RecursiveNamespace
        Loaded data configuration.
    trained_model_path : Path
        Path to the trained model directory.
    model_subdir : str
        Subdirectory name for model files.
    trained_model_config_path : Path
        Path to the training configuration file.
    data_config_path : str or None
        Path to the data configuration file.
    """

    ids = ("inference_conf",)

    def __init__(self, inference_config_path: str):
        self.inference_config_path = inference_config_path
        self.load_configs()

    def load_configs(self):
        """
        Load configuration files based on the inference config.

        Loads the inference configuration first, then uses it to determine and load
        the training and data configurations.

        Notes
        -----
        Updates the following attributes in-place:
          - `inference_config`
          - `training_config`
          - `data_config` (if `data_config_path` is specified)
        """
        self.inference_config = read_conf(self.inference_config_path).inference
        self.set_config_paths()
        self.training_config = read_conf(self.trained_model_config_path).training

        self.data_config = None
        if self.data_config_path is not None:
            # Load the data configuration
            self.data_config = DataConfigHandler(self.data_config_path)

    def set_config_paths(self):
        """
        Extract and set the configuration paths from the inference config.

        Sets the following attributes:
          - trained_model_path
          - model_subdir
          - trained_model_config_path
          - data_config_path (None when the field is blank or missing)
        """
        # Set config paths
        config_paths = self.inference_config.configs

        self.trained_model_path = Path(config_paths.trained_model_path)
        self.model_subdir = config_paths.model_subdir
        self.trained_model_config_path = (
            self.trained_model_path / config_paths.trained_model_config_path
        )
        # data_config_path is optional: blank means no data configuration.
        data_config_path = getattr(config_paths, "data_config_path", None)
        self.data_config_path = (
            self.trained_model_path / data_config_path if data_config_path else None
        )

    @property
    def schema_mode(self) -> DatasetMode:
        """Dataset schema used to interpret input fields.

        This affects required fields and available conversion handlers.

        Choices:
          - INFERENCE: standard inference mode (expects positions and seds)
          - EVALUATION: evaluation mode (may include additional fields such as sources or masks)
        """
        raw = self.inference_config.schema_mode.upper()
        try:
            return DatasetMode[raw]
        except KeyError as exc:
            raise ValueError(
                f"Invalid dataset schema mode: {raw!r}. "
                f"Expected one of: {', '.join(DatasetMode.__members__)}."
            ) from exc

    @staticmethod
    def overwrite_model_params(
        training_config: RecursiveNamespace, inference_config: RecursiveNamespace
    ):
        """
        Overwrite training model_params with values from inference_config if available.

        Parameters
        ----------
        training_config : RecursiveNamespace
            Configuration object from training phase.
        inference_config : RecursiveNamespace
            Configuration object from inference phase.

        Notes
        -----
        Updates are applied in-place to ``training_config.model_params``.
        A field left blank (``None``) in the inference configuration keeps
        the training value.
        """
        model_params = training_config.model_params
        inf_model_params = getattr(inference_config, "model_params", None)

        if model_params and inf_model_params:
            for key, value in inf_model_params.__dict__.items():
                if value is not None and hasattr(model_params, key):
                    setattr(model_params, key, value)


class PSFInferenceEngine:
    """Engine to perform PSF inference using a trained model.

    This class handles the batch-wise computation of PSFs using a trained PSF model.
    It manages the batching of input positions and SEDs, and caches the inferred PSFs for later access.

    Parameters
    ----------
    trained_model : Model
        The trained PSF model to use for inference.
    batch_size : int
        The batch size for processing during inference.
    output_dim : int
        The output dimension (height and width) of the inferred PSFs.

    Attributes
    ----------
    trained_model : Model
        The trained PSF model used for inference.
    batch_size : int
        The batch size for processing during inference.
    output_dim : int
        The output dimension (height and width) of the inferred PSFs.

    Examples
    --------
    .. code-block:: python

        engine = PSFInferenceEngine(model, batch_size=32, output_dim=64)
        psfs = engine.compute_psfs(positions, seds)
        single_psf = engine.get_psf(0)
    """

    def __init__(self, trained_model, batch_size: int, output_dim: int):
        self.trained_model = trained_model
        self.batch_size = batch_size
        self.output_dim = output_dim
        self._inferred_psfs: np.ndarray | None = None

        self._predict_batch = tf.function(
            self._predict_batch_impl,
            reduce_retracing=True,
        )

    def _predict_batch_impl(
        self,
        positions: tf.Tensor,
        sed_data: tf.Tensor,
    ) -> tf.Tensor:
        """Run compiled model inference for one batch."""
        return self.trained_model(
            [positions, sed_data],
            training=False,
        )

    @property
    def inferred_psfs(self) -> np.ndarray | None:
        """Access the cached inferred PSFs, if available.

        Returns
        -------
        numpy.ndarray or None
            The cached inferred PSFs, or None if not yet computed.
        """
        return self._inferred_psfs

    def compute_psfs(self, positions: tf.Tensor, sed_data: tf.Tensor) -> np.ndarray:
        """Compute and cache PSFs for the input source parameters.

        Parameters
        ----------
        positions : tf.Tensor
            Tensor of shape (n_samples, 2) containing the (x, y) positions
        sed_data : tf.Tensor
            Tensor of shape (n_samples, n_bins, 2) containing the SEDs

        Returns
        -------
        numpy.ndarray
            Array of inferred PSFs with shape (n_samples, output_dim, output_dim).

        Notes
        -----
        PSFs are computed in batches according to the specified batch_size.
        Results are cached internally for subsequent access via get_psfs() or get_psf().
        """
        if positions.ndim != 2 or positions.shape[1] != 2:
            raise ValueError("positions must have shape (n_samples, 2).")

        n_samples = positions.shape[0]

        if n_samples is None or n_samples == 0:
            raise ValueError("positions must contain at least one sample.")

        self._inferred_psfs = np.zeros(
            (n_samples, self.output_dim, self.output_dim), dtype=np.float32
        )

        # Initialize counter
        counter = 0
        while counter < n_samples:
            # Calculate the batch end element
            end_sample = min(counter + self.batch_size, n_samples)

            # Define the batch positions
            batch_pos = positions[counter:end_sample, :]
            batch_seds = sed_data[counter:end_sample, :, :]
            #batch_inputs = [batch_pos, batch_seds]

            # Generate PSFs for the current batch
            batch_psfs = self._predict_batch(batch_pos, batch_seds)

            self._inferred_psfs[counter:end_sample, :, :] = batch_psfs.numpy()

            # Update the counter
            counter = end_sample

        return self._inferred_psfs

    def get_psfs(self) -> np.ndarray:
        """Get all the generated PSFs.

        Returns
        -------
        numpy.ndarray
            Array of inferred PSFs with shape (n_samples, output_dim, output_dim).
        """
        if self._inferred_psfs is None:
            raise ValueError("PSFs not yet computed. Call compute_psfs() first.")
        return self._inferred_psfs

    def get_psf(self, index: int) -> np.ndarray:
        """Get the PSF at a specific index.

        Returns
        -------
            numpy.ndarray
            The inferred PSF at the specified index with shape (output_dim, output_dim).

        Raises
        ------
        ValueError
            If PSFs have not yet been computed.
        """
        if self._inferred_psfs is None:
            raise ValueError("PSFs not yet computed. Call compute_psfs() first.")
        return self._inferred_psfs[index]

    def clear_cache(self):
        """
        Clear cached inferred PSFs.

        Resets the internal PSF cache to free memory. After calling this method,
        compute_psfs() must be called again before accessing PSFs.
        """
        self._inferred_psfs = None


class PSFInference:
    """Perform PSF inference using a pre-trained WaveDiff model.

     This class manages the configuration and data preparation required to
    generate PSF models from a pre-trained WaveDiff model. It loads or accepts
    the inference configuration, prepares the input dataset through the
    appropriate data adapter, and manages the PSF inference engine.

    Parameters
    ----------
    inference_config_path : str or None
        Path to the inference configuration YAML file. Used when no
        configuration handler is provided.

    dataset : PSFDataset
        Dataset containing the source positions and SEDs required for PSF
        inference. Optional source images and masks may also be provided.

    config_handler : InferenceConfigHandler or None
        Existing inference configuration handler. If provided, it is used
        instead of loading the configuration from ``inference_config_path``.

    Attributes
    ----------
    inference_config_path : str
        Path to the inference configuration file.
    dataset : PSFDataset
        Dataset used as input for PSF inference.
    config_handler : InferenceConfigHandler
        Handler containing the loaded inference configuration parameters.
    engine : PSFInferenceEngine or None
        PSF inference engine used to generate the PSF models. The engine
        is initialized when inference is first run.

    Examples
    --------
    Basic usage with source positions and SEDs:

    .. code-block:: python

        import numpy as np

        dataset = PSFDataset(
            positions=np.array(
                [
                    [100.5, 150.2],
                    [200.3, 250.8],
                ]
            ),
            seds=sed_array,
            sources=source_images,
        )

        psf_inf = PSFInference(
            inference_config_path="config.yaml",
            dataset=dataset,
        )

        psf_inf.run_inference()
        psfs = psf_inf.get_psfs()
        psf = psfs[0]
    """

    def __init__(self, inference_config_path: str, dataset: PSFDataset, config_handler: InferenceConfigHandler | None = None):
        self.inference_config_path = inference_config_path

        # Inputs for the model
        self.dataset = dataset

        # Internal caches for lazy-loading
        self._config_handler = config_handler
        self._simPSF = None
        self._trained_psf_model = None
        self._n_bins_lambda = None
        self._batch_size = None
        self._cycle = None
        self._output_dim = None

        # Initialise Data Adapters
        self._model_data_adapter: DataAdapter | None = None
        self._inference_data_adapter: DataAdapter | None = None

        # Initialise PSF inference engine
        self.engine: PSFInferenceEngine | None = None

    @property
    def config_handler(self):
        """
        Get or create the configuration handler.

        Returns
        -------
        InferenceConfigHandler
            The configuration handler instance with loaded configs.
        """
        if self._config_handler is None:
            self._config_handler = InferenceConfigHandler(self.inference_config_path)
        return self._config_handler

    def prepare_configs(self):
        """
        Prepare the configuration for inference.

        Overwrites training model parameters with inference configuration values.
        """
        # Overwrite model parameters with inference config
        self.config_handler.overwrite_model_params(
            self.training_config,
            self.inference_config,
        )

    @property
    def inference_config(self):
        """
        Get the inference configuration.

        Returns
        -------
        RecursiveNamespace
            The inference configuration object.
        """
        return self.config_handler.inference_config

    @property
    def training_config(self):
        """
        Get the training configuration.

        Returns
        -------
        RecursiveNamespace
            The training configuration object.
        """
        return self.config_handler.training_config

    @property
    def data_config(self):
        """
        Get the data configuration.

        Returns
        -------
        RecursiveNamespace or None
            The data configuration object, or None if not available.
        """
        return self.config_handler.data_config

    @property
    def simPSF(self):
        """
        Get or create the PSF simulator.

        Returns
        -------
        simPSF
            The PSF simulator instance.
        """
        if self._simPSF is None:
            self._simPSF = psf_models.simPSF(self.training_config.model_params)
        return self._simPSF

    @property
    def model_data_adapter(self) -> DataAdapter:
        """
        Create and return a Model DataAdapter for loading trained PSF model using the factory.

        Returns
        -------
        DataAdapter
            A fully prepared model data adapter with LoadedDataset.
        """
        if self._model_data_adapter is None:
            logger.info("Generating the model data adapter...")
            dataset_params = self.data_config
            if dataset_params is None:
                raise ValueError(
                    "No data configuration: set inference.configs.data_config_path "
                    "to build the model data adapter."
                )

            # Use the factory — it will normalize, convert dicts/dataclasses, and produce LoadedDataset
            self._model_data_adapter = DataAdapterFactory.build(dataset_params)

            # Join data, if not already complete
            if self._model_data_adapter.structure_state == StructureState.SPLIT:
                logger.info("Joining split datasets...")
                self._model_data_adapter.join_data()

        return self._model_data_adapter

    @property
    def inference_data_adapter(self) -> DataAdapter:
        """
        Create and return a DataAdapter for inference data using the factory.

        Returns
        -------
        DataAdapter
            A fully prepared data adapter with LoadedDataset ready for inference.
        """
        if self._inference_data_adapter is None:
            logger.info("Generating the inference data adapter...")
            # Use the factory — it will normalize, convert dicts/dataclasses, and produce LoadedDataset
            self._inference_data_adapter = DataAdapterFactory.build(self.dataset)

        return self._inference_data_adapter

    def _convert_inference_data_to_tensorflow(self):
        # Convert to TensorFlow according to dataset schema mode
        if (
            self.inference_data_adapter.representation_state
            == RepresentationState.NUMPY
        ):
            self.inference_data_adapter.convert_to_tensorflow(
                self.simPSF,
                self.n_bins_lambda,
                mode=self.config_handler.schema_mode,
            )

    @property
    def trained_psf_model(self):
        """
        Get or load the trained PSF model.

        Returns
        -------
        Model
            The loaded trained PSF model.
        """
        if self._trained_psf_model is None:
            self._trained_psf_model = self.load_inference_model()
        return self._trained_psf_model

    def load_inference_model(self):
        """Load the trained PSF model based on the inference configuration.

        Returns
        -------
        Model
            The loaded trained PSF model.

        Notes
        -----
        Constructs the weights path pattern based on the trained model path,
        model subdirectory, model name, id name, and cycle number specified in the
        configuration files.
        """
        model_path = self.config_handler.trained_model_path
        model_dir = self.config_handler.model_subdir
        model_name = self.training_config.model_params.model_name
        id_name = self.training_config.id_name

        weights_path_pattern = os.path.join(
            model_path,
            model_dir,
            f"{model_dir}*_{model_name}*{id_name}_cycle{self.cycle}*",
        )

        # Load the trained PSF model
        return load_trained_psf_model(
            self.training_config,
            self.inference_data_adapter.complete_data,
            weights_path_pattern,
        )

    def _model_param(self, key: str):
        """Return a model parameter, inherited from the training config when blank.

        Parameters
        ----------
        key : str
            Name of the field in ``model_params``.

        Returns
        -------
        Any
            The value in the inference configuration's ``model_params`` if it
            is set, otherwise the value in the training configuration's
            ``model_params``.

        Raises
        ------
        ValueError
            If neither configuration sets the field.
        """
        inference_params = getattr(self.inference_config, "model_params", None)
        value = getattr(inference_params, key, None)
        if value is None:
            value = getattr(self.training_config.model_params, key, None)
        if value is None:
            raise ValueError(
                f"model_params.{key} is set neither in the inference "
                "configuration nor in the training configuration."
            )
        return value

    @property
    def n_bins_lambda(self):
        """Get the number of wavelength bins for inference.

        Taken from the inference configuration's ``model_params``, or from
        the training configuration's when left blank there.

        Returns
        -------
        int
            The number of wavelength bins used during inference.
        """
        if self._n_bins_lambda is None:
            self._n_bins_lambda = self._model_param("n_bins_lambda")
        return self._n_bins_lambda

    @property
    def batch_size(self):
        """
        Get the batch size for inference.

        Returns
        -------
        int
            The batch size for processing during inference.
        """
        if self._batch_size is None:
            self._batch_size = self.inference_config.batch_size
            assert self._batch_size > 0, "Batch size must be greater than 0."
        return self._batch_size

    @property
    def cycle(self):
        """Get the cycle number for inference.

        Returns
        -------
        int
            The cycle number used for loading the trained model.
        """
        if self._cycle is None:
            self._cycle = self.inference_config.cycle
        return self._cycle

    @property
    def output_dim(self):
        """Get the output dimension for PSF inference.

        Taken from the inference configuration's ``model_params``, or from
        the training configuration's when left blank there.

        Returns
        -------
        int
            The output dimension (height and width) of the inferred PSFs.
        """
        if self._output_dim is None:
            self._output_dim = self._model_param("output_dim")
        return self._output_dim

    def run_inference(self) -> np.ndarray:
        """Run PSF inference and return the full PSF array.

        Returns
        -------
        numpy.ndarray
            Array of inferred PSFs with shape (n_samples, output_dim, output_dim).

        Notes
        -----
        Prepares configurations and input data, initializes the inference engine,
        and computes the PSF for all input positions.
        """
        # Prepare the configuration for inference
        self.prepare_configs()

        self.engine = PSFInferenceEngine(
            trained_model=self.trained_psf_model,
            batch_size=self.batch_size,
            output_dim=self.output_dim,
        )

        # Convert inference data to tensorflow type
        self._convert_inference_data_to_tensorflow()

        # Get positions and SEDs
        data = self.inference_data_adapter.complete_data

        if not isinstance(data, dict):
            raise TypeError(
                "Expected inference adapter complete_data to be a dict, "
                f"got {type(data).__name__}"
            )

        positions = data["positions"]
        sed_data = data["seds"]

        if not isinstance(positions, tf.Tensor):
            raise TypeError(
                "Expected inference positions to be a TensorFlow Tensor, "
                f"got {type(positions).__name__}."
            )

        if not isinstance(sed_data, tf.Tensor):
            raise TypeError(
                "Expected inference SED data to be a TensorFlow Tensor, "
                f"got {type(sed_data).__name__}."
            )

        return self.engine.compute_psfs(positions, sed_data)

    def _ensure_psf_inference_completed(self) -> PSFInferenceEngine:
        """Ensure that PSF inference has been completed.

        Runs inference if it has not been done yet.

        Returns
        -------
        PSFInferenceEngine
            The inference engine containing the completed PSF inference.
        """
        if self.engine is None or self.engine.inferred_psfs is None:
            self.run_inference()

        if self.engine is None:
            raise RuntimeError(
                "PSF inference engine was not initialized after running inference."
            )

        return self.engine

    def get_psfs(self) -> np.ndarray:
        """Get all inferred PSFs.

        Returns
        -------
        numpy.ndarray
            Array of inferred PSFs with shape (n_samples, output_dim, output_dim).

        Notes
        -----
        Ensures automatically that inference has been completed before accessing the PSFs.
        """
        engine = self._ensure_psf_inference_completed()

        return engine.get_psfs()

    def get_psf(self, index: int = 0) -> np.ndarray:
        """
        Get the PSF at a specific index.

        Parameters
        ----------
        index : int, optional
            Index of the PSF to retrieve (default is 0).

        Returns
        -------
        numpy.ndarray
            The inferred PSF at the specified index with shape (output_dim, output_dim).

        Notes
        -----
        Ensures automatically that inference has been completed before accessing the PSF.
        If only a single star was passed during instantiation, the index defaults to 0
        and bounds checking is relaxed.
        """
        engine = self._ensure_psf_inference_completed()
        inferred_psfs = engine.get_psfs()

        # If a single-star batch, ignore index bounds
        if inferred_psfs.shape[0] == 1:
            return inferred_psfs[0]

        # Otherwise, return the PSF at the requested index
        return inferred_psfs[index]

    def clear_cache(self):
        """
        Clear all cached properties and reset the instance.

        This method resets all lazy-loaded properties, including the config handler,
        PSF simulator, data handler, trained model, and inference engine. Useful for
        freeing memory or forcing a fresh initialization.

        Notes
        -----
        After calling this method, accessing any property will trigger re-initialization.
        """
        self._config_handler = None
        self._simPSF = None
        self._data_adapter = None
        self._trained_psf_model = None
        self._n_bins_lambda = None
        self._batch_size = None
        self._cycle = None
        self._output_dim = None
        self.engine = None


def generate_psf_models(
    dataset: PSFDataset,
    inference_config_path: str,
) -> np.ndarray:
    """Generate PSF models for a dataset.

    Parameters
    ----------
    dataset : PSFDataset
            Dataset containing the positions, SEDs, and source data required
            for PSF model generation.

    inference_config_path : str
        Path to the inference configuration file.

    Returns
    -------
    np.ndarray
        Generated PSF models.

    """
    psf_inference = PSFInference(
        inference_config_path=inference_config_path,
        dataset=dataset,
    )
    return psf_inference.get_psfs()
