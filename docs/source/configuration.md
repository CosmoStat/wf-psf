# Configuration

WaveDiff uses a set of YAML and INI configuration files to control each pipeline task. This section provides a high-level overview of the configuration system, followed by detailed explanations of each file.

## Overview of Workflows

WaveDiff consists of three CLI tasks, configured by passing a configuration file to the `wavediff` command (e.g., `wavediff -c configs.yaml -o output/`):

| Task | Purpose |
|------|---------|
| `training` | Trains a PSF model using the provided dataset and hyperparameters. |
| `metrics` | Evaluates model performance using multiple metrics, optionally comparing against a ground-truth model. |
| `plotting` | Generates figures summarising the results from the metrics pipeline. |

WaveDiff also provides two standalone Python APIs used outside the `wavediff` CLI:

| Component | Purpose |
|-----------|---------|
| `sims` | Provides classes and methods for simulating monochromatic, polychromatic, and spatially-varying PSFs<br> for generating custom datasets. |
| `inference` | Provides classes and methods for inferring PSFs as a function of position and SED from a trained PSF<br> model. |

## Configuration File Structure

WaveDiff expects configuration files under the `config/` directory. **Configuration filenames are flexible** — you can name them as you wish (e.g., `training_euclid_v2.yaml`, `my_metrics.yaml`) as long as you reference them correctly in `configs.yaml` or command-line arguments. The filenames shown below are conventional defaults used in documentation examples.

The files required depend on which task or component you are running:

```
config/
├── configs.yaml          # Master configuration (all CLI tasks)
├── data_config.yaml      # Dataset paths (training task only)
├── logging.conf          # Logging configuration (all CLI tasks)
├── training_config.yaml  # Training task
├── metrics_config.yaml   # Metrics task
├── plotting_config.yaml  # Plotting task
└── inference_config.yaml # Inference API
```

| Task / Component | Required | Optional |
|---------------|--------------|---------|
| `training` | `configs.yaml`, `data_config.yaml` ,<br> `logging.conf`, `training_config.yaml` | `metrics_config.yaml` <br> (_triggers post-training metrics_) |
| `metrics` | `configs.yaml`, `logging.conf`, <br> `metrics_config.yaml` | `plotting_config.yaml` <br>(_triggers post-metrics plotting_) |
| `plotting` | `configs.yaml`, `logging.conf`, <br> `plotting_config.yaml`| — |
| `inference` | `inference_config.yaml` | `data_config.yaml` |

**Notes:**

- **Configuration filenames are flexible.** The names shown above (e.g., `training_config.yaml`) are conventional defaults. You may use any filename as long as you reference it correctly in `configs.yaml` or via command-line arguments.
- **Keys and section names within configuration files must be preserved.** While you can rename files, the internal YAML structure (keys like `model_params`, `training`, etc.) must remain unchanged, as the software depends on them.
- The metrics and plotting tasks retrieve dataset paths from the trained model's configuration and do not require `data_config.yaml`.
- When `metrics_config.yaml` is specified as optional for the `training` task, metrics evaluation runs automatically after training completes.
- When `plotting_config.yaml` is specified as optional for the `metrics` task, plots are generated automatically after metrics evaluation completes.
- `logging.conf` uses standard INI syntax and configures logging behaviour for all CLI tasks.

Each of the configuration files is described in detail below.

(data_config)=
## Data Configuration

### 1. Purpose
Defines how datasets are resolved and standardized for use in the pipeline.

The system supports multiple input formats, allowing users to:
- load datasets from disk (split or complete), or
- pass datasets directly in memory.

Dataset structure and field names are then normalized to a canonical format
for downstream processing.

### 2. Configuration Modes

The dataset is resolved automatically based on the structure of the `params` block.

#### **A. Split dataset (train/test)**

Provide separate training and test datasets.

```yaml
params:
  train:
    data_dir: /path/to/train
    file: train.npy
    target_field: noisy_stars

  test:
    data_dir: /path/to/test
    file: test.npy
    target_field: stars
```

#### **B. Complete dataset (explicit)**
Provide a full dataset that will be split at runtime.

```yaml
params:
  complete:
    data_dir: /path/to/data
    file: data.npy
    target_field: stars

  train_fraction: 0.8
  seed: 42
```

#### **C. Shallow complete dataset (implicit)**
Same as above, but without the `complete` wrapper.

```yaml
params:
  data_dir: /path/to/data
  file: data.npy
  target_field: stars

  train_fraction: 0.8
  seed: 42
```

#### **D. In-memory dataset**
No file paths are provided. The dataset is passed directly via the API.

```yaml
params:
  target_field: stars
  train_fraction: 0.8
  seed: 42
```
⚠️ This mode is only supported when using the Python API (not CLI).


### 3. Required vs. Optional Fields


| Field | Required | Description |
|-----------|--------------|--------------|
| `target_field` | Yes | Name of the dataset field representing sources  |
| `data_dir` | Required for disk datasets | Directory containing `.npy` files |
| `file` | Required for disk datasets    | Dataset filename |
| `train_fraction` | Optional     | used when splitting complete datasets |
| `seed` | Optional | Random seed for reproducibility |
| `canonical_keys` | Optional | Fields used to determine dataset alignment |

### 4. Resolution Rules

The dataset type is inferred automatically:

- If `train` and `test` are present → **split dataset**
- If `complete` is present → **complete dataset**
- If `data_dir` and `file` are present at top level → **shallow complete dataset**
- If none of the above → **in-memory dataset**

### 5. Notes

- The default dataset bundled with WaveDiff can be used by pointing `data_dir` to its installation directory.
- The `metrics` and `plotting` tasks retrieve dataset paths automatically from the trained model's configuration file and do not require this file.
- In-memory datasets are primarily intended for integration with external pipelines.

### 6. Canonical Keys

Canonical keys define which dataset fields are considered **aligned**
(i.e. share the same number of samples) and are used to determine dataset size.


```yaml
canonical_keys:
  - sources
  - positions
  - seds
```
Optional fields:

- `masks`
- `zernike_prior`

Optional noise-model fields (not converted to TensorFlow, used by inference and
quality control):

- `icovs`: per-pixel inverse variance of the **raw** stamp, shape `(N, H, W)`.
  A value of `0` marks a pixel without information; `NaN` marks a sample whose
  inverse variance is unavailable.
- `norm_factor`: per-sample divisor applied to the raw stamp to obtain the
  normalised `sources`, shape `(N,)`. The value `1e-10` marks a zero-flux stamp.

`wf_psf.data.inverse_variance.resolve_inverse_variance` converts `icovs` to the
units of `sources` (`icovs * norm_factor**2`).

When a complete dataset is split, every per-source array is split, and the
drawn indices are recorded on the data adapter (`train_indices`,
`test_indices`, `is_training`). `join_data()` joins the canonical keys and the
optional fields above, with the rows in the order recorded by the split, so
`is_training` still matches them. A dataset provided already split joins as
train followed by test.

**Requirements**

- All canonical fields must be **array-like** and share the same leading dimension (N,).
- These arrays are assumed to represent **per-source data** and are split or filtered together.
- If your dataset uses different field names, you must update `canonical_keys` accordingly.


**Data format expectations**

- The pipeline assumes datasets are provided as **NumPy arrays** (or array-like objects convertible via `np.asarray`).
- Typical shapes:
  - `sources`: `(N, H, W)`
  - `positions`: `(N, 2)`
  - `seds`: `(N, N_lambda, 2)`

For `seds`, the last dimension is expected to contain:
- wavelength
- value (e.g. flux)

**Custom datasets**

If your dataset does not match these conventions, you have two options:
1. **Update** `canonical_keys` to match your field names
2. **Preprocess your dataset** to conform to the expected structure

Failure to provide aligned arrays will result in errors during dataset validation or batching.

(training_config)=
## Training Configuration

### 1. Purpose

Controls the training pipeline, including model selection, hyperparameters, optional post-training metrics evaluation, and data loading behaviour.


### 2. General Notes

- **All required parameters must be specified.** There is currently no default configuration — missing values will prevent the model from being instantiated.
- **Optional fields:**
  - `metrics_config` — trigger metrics evaluation after training completes
  - `multi_cycle_params.save_all_cycles`— defaults to `False`
- Some parameters are specific to the physical PSF model and may be ignored by simpler model types.
- An example training configuration file is provided in the repository root (`config/training_config.yaml`). Copy and adapt this template for your own runs.
- **Fraction notation**: Fields like `reference_shifts` accept fraction strings (e.g., "`-1/3`") which are automatically converted to floats. You can also use decimal values directly (e.g., `-0.333`).
- Every field in the YAML file includes an inline comment. If any descriptions remain unclear or unexpected behavior occurs, please open a [GitHub issue](https://github.com/CosmoStat/wf-psf/issues/new).

**Note on example values**: The parameter values shown below correspond to a typical Euclid-like WaveDiff training run. Adapt `model_name`, telescope dimensions, pixel/field coordinates, and SED settings to match your instrument and dataset.

### 3. Top-Level Training Parameters

`training`
```yaml
training:
  # ID name for this run (used in output filenames and logs)
  id_name: run_001

  # Path to data configuration file
  data_config: data_config.yaml

  # Optional: path to metrics configuration to run after training
  metrics_config:
```

### 4. Model Parameters

Controls PSF model type, geometry, oversampling, and physical corrections.

`training.model_params`
```yaml
model_params:
  # Model type. Options: 'poly', 'physical_poly'
  model_name: physical_poly

  # Number of wavelength bins for polychromatic reconstruction
  n_bins_lambda: 8

  # Downsampling rate to match telescope pixel sampling
  output_Q: 3

  # Oversampling rate of OPD/WFE PSF model
  oversampling_rate: 3

  # Pixel PSF postage stamp size
  output_dim: 32

  # OPD/Wavefront space dimensions
  pupil_diameter: 256

  # Physical correction switches
  use_prior: False
  correct_centroids: True
  add_ccd_misalignments: False

  # Centroid correction parameters
  sigma_centroid_window: 2.5       # Std dev of centroiding window
  reference_shifts: [-0.333, -0.333]   # Reference pixel shifts (Euclid default: -1/3, -1/3)

  # Obscuration geometry
  obscuration_rotation_angle: 0    # Rotation in degrees (multiples of 90); counterclockwise

  # CCD misalignments input file path
  ccd_misalignments_aux_path: /path/to/ccd_misalignments_file.txt

  # Sample weighting based on noise standard deviation
  use_sample_weights: True

  # Sample weight sigmoid function parameters
  sample_weights_sigmoid:
    apply_sigmoid: False           # Enable sigmoid weighting transform
    sigmoid_max_val: 5.0           # Maximum sample weight value
    sigmoid_power_k: 1.0           # Sigmoid steepness (higher = steeper)

  # Interpolation settings for physical-poly model
  interpolation_type: None
  interpolation_args: None

  # Spectral energy distribution (SED) parameters
  sed_interp_pts_per_bin: 0
  sed_extrapolate: True
  sed_interp_kind: linear
  sed_sigma: 0

  # Instrument response applied to the SEDs (optional; see below)
  sed_response:
    enabled: False
    source: euclid_svo_public      # or euclid_mdb
    plm_transmission_aux_path: null   # euclid_mdb only
    plm_field_point: F2               # euclid_mdb only
    quantum_efficiency_aux_path: null # euclid_mdb only
    min_fraction: 0.01

  # Field and pixel coordinates
  x_lims: [0.0, 1000.0]
  y_lims: [0.0, 1000.0]
  pix_sampling: 12       # Pixel size in microns

  # Telescope parameters
  tel_diameter: 1.2      # Aperture diameter in meters
  tel_focal_length: 24.5 # Focal length in meters
  euclid_obsc: True      # Use Euclid-specific obscuration mask (set False for other instruments)
  LP_filter_length: 3    # Low-pass filter kernel size for obscurations
```

#### SED instrument response (`sed_response`)

The polychromatic PSF is a weighted sum of `n_bins_lambda` monochromatic
PSFs. Without `sed_response` (or with `enabled: False`), each SED is binned
over its own wavelength range. With it, each bin weight is the number of
photons the instrument detects in the bin:

```{math}
w_k = \frac{\int_{e_k}^{e_{k+1}} f(\lambda)\,R(\lambda)\,\mathrm{d}\lambda}
{\int_{e_0}^{e_n} f(\lambda)\,R(\lambda)\,\mathrm{d}\lambda},
```

where {math}`f` is the SED and {math}`R` the instrument response.

- **SED:** a photon spectral density (photons per unit wavelength, up to a
  constant), with wavelengths in nm and any sampling, uniform or not. It is
  linear between its samples and is not extrapolated.
- **Bins:** the `n_bins_lambda` bins {math}`[e_k, e_{k+1}]` have equal widths. They
  span the band where {math}`R` is at least `min_fraction` of its peak, cut to the
  SED's range; a warning is issued when the SED does not cover the whole band.
  The bin wavelength is the bin midpoint.
- **Integral:** the trapezoidal rule on the union of the SED wavelengths, the
  response wavelengths and the bin edges. No common grid or resampling is
  needed.

The rest of the SED processing is unchanged: `sed_sigma` noise,
`sed_interp_pts_per_bin`, and the snapping of each wavelength to a feasible
FFT size.

Sources:

- `euclid_svo_public`: the Euclid VIS full response (PLM transmission times
  detector QE) of the SVO Filter Profile Service (`Euclid/VIS.vis`), shipped
  in `wf_psf/instrument/data/` with a README giving its provenance and the
  acknowledgement SVO asks for.
- `euclid_mdb`: the PLM transmission at field point `plm_field_point` (`F1`
  to `F9`) times the CCD quantum efficiency, read from the Euclid MDB tables
  `plm_transmission_aux_path` (`PLMTransmissionVISNominalEOLCBE_*.csv`) and
  `quantum_efficiency_aux_path`
  (`VISCBEMeanDetectorQuantumEfficiencyNominalEOL_*.csv`). If either table is
  not set or not found, a warning is logged and `euclid_svo_public` is used.

The response belongs to the trained model. It is read from the training
configuration that is copied into the run directory, so inference, star
matching and metrics use the same response as training.

### 5. Parametric Model Hyperparameters

`training.model_params.param_hparams`
```yaml
param_hparams:
  random_seed: 3877572
  l2_param: 0.0             # L2 regularization weight for OPD/WFE
  n_zernikes: 15            # Number of Zernike polynomials
  d_max: 2                  # Maximum polynomial degree
  fit_tip_tilt: True        # physical_poly: fit the tip/tilt (Zernikes 1, 2) of the field
  save_optim_history_param: True
```

`fit_tip_tilt: False` (`physical_poly` only) masks the tip/tilt rows of the
parametric field from the first cycle: their output and gradient are zero. A
tip/tilt only translates the PSF, and each star's position in its stamp is set
by its per-star term (`correct_centroids`), so the tip/tilt then lives only
there. Use it with `training_hparams.centroid_refinement`. At positions without
a per-star term (inference), the model then adds no tip/tilt from the
parametric field.

### 6. Non-Parametric Model Hyperparameters

`training.model_params.nonparam_hparams`
```yaml
nonparam_hparams:
  d_max_nonparam: 5
  num_graph_features: 0
  l1_rate: 1.0e-8
  project_dd_features: False
  reset_dd_features: False
  save_optim_history_nonparam: True
```

### 7. Training Hyperparameters

Controls batch size, loss function, monitor, optimizer selection, and multi-cycle learning.

`training.training_hparams`
```yaml
training_hparams:
  batch_size: 32           # Number of samples per training batch
  loss: 'mask_mse'         # Loss function. Options: 'mask_mse', 'mask_mse_fitted_flux', 'mask_mse_renormalised', 'mse'
  monitor: 'loss'          # Monitor function used during training for checkpoint saving, e.g. options: loss (training loss), val_loss, val_reduced_chi2, val_relative_model_error.
  validation_metrics:      # Goodness of fit of the validation stars at every epoch
    enabled: False         # Always on when monitor is val_reduced_chi2 or val_relative_model_error
    icov_units: raw        # Options: 'raw' (with norm_factor), 'normalised'
    batch_size: 32         # Stars rendered together
  optimizer:
    name: 'rectified_adam' # Options: 'adam', 'rectified_adam'

  multi_cycle_params:
    total_cycles: 2
    cycle_def: complete        # Options: 'parametric', 'non-parametric', 'complete'
    save_all_cycles: False     # If True, saves checkpoints for all cycles; otherwise only saved_cycle
    saved_cycle: cycle2        # Which cycle checkpoint to retain

    learning_rate_params: [1.0e-2, 1.0e-2]      # Per-cycle learning rate for parametric model
    learning_rate_non_params: [1.0e-1, 1.0e-1]  # Per-cycle learning rate for non-parametric model
    n_epochs_params: [20, 20]                   # Per-cycle epochs for parametric model
    n_epochs_non_params: [100, 120]             # Per-cycle epochs for non-parametric model

  centroid_refinement:       # physical_poly: refine each star's tip/tilt between cycles
    enabled: False
    weights: loss            # Options: 'loss', 'inverse_variance'
    icov_units: raw          # Options: 'raw' (with norm_factor), 'normalised'
    matching:                # Star-matching settings, except weights, flux and init
      method: exact
      jacobian: finite_difference
      batch_size: 8
```

**Centroid refinement Notes**
- With `enabled: True`, the per-star tip/tilt is refined after every cycle but
  the last (N cycles, N − 1 refinements). The first cycle uses the
  moment-based tip/tilt (`correct_centroids: True`).
- Each refinement first moves the tip/tilt of the non-parametric features
  into each star's per-star term. The features' tip/tilt is their
  least-squares projection on Zernikes 0–2 over the obscured pupil, computed
  in closed form. Every PSF is unchanged by this step. The tip/tilt of each
  training and validation star is then fitted with the star matcher
  (`wf_psf.inference.star_matching`) and becomes the star's per-star value.
  A star without a fit (no usable pixel) keeps its value. No star is added or
  removed.
- `weights: loss` fits with the training loss's pixel weights (uniform over
  the unmasked pixels) and flux: fixed for `mse` and `mask_mse`, fitted for
  `mask_mse_fitted_flux`, renormalised for `mask_mse_renormalised`. The
  refinement and the next cycle then minimise the same objective, and no
  star's loss increases. `weights: inverse_variance` uses the
  maximum-likelihood fit with the dataset's `icovs`.
- Each refinement is saved in the `psf_model` directory as
  `centroid_refinement_<model_name><id_name>_cycle<n>.npz`: the tip/tilt
  before, transferred and after, the matched centroid and flux, and χ²,
  reduced χ² and relative model error for each star. The log gives the median
  and standard deviation of the reduced χ² and of the relative model error
  for the training and validation stars.
- The per-star tip/tilt is not part of the model weights. The weights saved
  after cycle n (features without tip/tilt) and that cycle's `tip_tilt_after`
  together are the start of cycle n + 1. The `model_state` file next to the
  weights records the per-star tip/tilt that goes with them (see the Monitor
  Notes).
- Use it with `param_hparams.fit_tip_tilt: False`; otherwise a warning is
  logged. The statistics need the dataset's `icovs` (with `norm_factor` when
  `icov_units: raw`). Without `icovs` the stars are still refined, with the
  loss's uniform weights, but their χ² statistics are NaN.

**Monitor Notes**
- The `monitor` field determines which metric is used to select and save model checkpoints.
  For each cycle, the `checkpoint` directory keeps the weights of the epoch with the
  lowest value of `monitor`, over both the parametric and the non-parametric parts of
  the cycle, as `checkpoint_callback_<model_name><id_name>_cycle<n>`. The `psf_model`
  directory keeps the weights at the end of a cycle (every cycle with
  `save_all_cycles: True`, the last one otherwise).
- Next to every saved weights file, `model_state_<model_name><id_name>_cycle<n>.npz`
  records the per-star tip/tilt of the `physical_poly` physical layer that goes with
  those weights (the weights do not hold it), the star positions, and the cycle, part,
  epoch and value of `monitor` at which the weights were saved.
  `wf_psf.training.model_state.load_saved_model` loads both into a model built on the
  same stars, and refuses weights without their `model_state` file.
- A `monitor` missing from the epoch logs stops the training at the first epoch.
- `val_reduced_chi2` and `val_relative_model_error` come from `validation_metrics`, and
  `monitor` set to one of them turns it on. At every epoch, each validation star is
  rendered at its current tip/tilt, without a tip/tilt fit, and its flux is the
  closed-form inverse-variance least-squares value `a`. Over the usable pixels (valid
  mask, finite positive inverse variance `w`): `chi2 = sum w (d - a p)^2`,
  `nu = n_valid - 1` and `S^2 = sum w (a p)^2`. The logged quantities are the medians
  over the validation stars of `chi2 / nu` and of the relative model error
  `sqrt(max(chi2 - nu, 0)) / S`. Stars without inverse variance are left out, and
  the dataset must have `icovs`. Each epoch costs one more forward pass on the
  validation stars. The validation stars are the test split of the training data, so a
  checkpoint chosen on them is measured optimistically on the same stars.
- `loss` refers to the training loss defined by the `loss` parameter (e.g. `mask_mse`, `mse`).
- `mask_mse_fitted_flux` fits one flux per star (least squares over the unmasked pixels) before the masked MSE, so the loss constrains the PSF shape but not the stamp normalisation. Use it when stamps are normalised over their unmasked pixels only (real data with masked pixels set to 0): with `mask_mse`, a star with a fraction `f` of its flux masked is a target `1/(1-f)` too bright.
- `mask_mse_renormalised` divides each prediction by its sum over the unmasked pixels before the masked MSE, which is how such stamps were normalised. It is exact for masked stars, like `mask_mse_fitted_flux`, but the flux is not free: prediction and target both sum to 1 over the unmasked pixels, so light the model puts in the PSF wings is taken from the core and the loss sees it. With a fitted flux, which matches the core, a faint halo spread over many pixels costs almost nothing. For a star with no masked pixel it equals `mask_mse`.
- `val_loss` refers to the same loss computed on the validation dataset.
- Although validation data is available, `loss` may be preferred for reproducibility and consistency across configurations (e.g. when comparing masked and unmasked training setups).
- If model generalization is the priority, `val_loss` is typically recommended.

**Optimizer Notes:**
- `rectified_adam` requires tensorflow-addons to be installed manually.
- If TensorFlow Addons is not installed and `rectified_adam` is requested, WaveDiff will raise a runtime error with installation instructions.
- Standard workflows (`training`, `metrics`, `plotting`) run without TensorFlow Addons.

(metrics_config)=
## Metrics Configuration

### 1. Purpose
Defines how a trained PSF model is evaluated. This configuration specifies which metrics to compute, which model weights to use, and how ground truth stars are obtained. It allows you to:

- Select a fully trained PSF model or a checkpoint for evaluation.
- Specify which training cycle's weights to evaluate.
- Compute Polychromatic, Monochromatic, OPD, and Weak Lensing Shape metrics.
- Use precomputed ground truth stars from the dataset if available, or automatically generate them from the configured ground truth model.
- Optionally produce plots of the computed metrics via a plotting configuration file.

### 2. General Notes

- WaveDiff automatically searches the dataset used for training. If the dataset contains `stars`, `SR_stars`, or `super_res_stars` fields, these are used as the ground truth for metrics evaluation.
- If precomputed ground truth stars are not found in the dataset, WaveDiff regenerates them using the `ground_truth_model` parameters. **All required fields in `model_params` must be specified**; leaving them empty will prevent the metrics pipeline from running (see [Ground Truth Model Parameters](section-ground-truth-model) for details).
- Metrics evaluation can be run independently of training by specifying both `trained_model_path` and `trained_model_config` to point to a previously trained model.
- Metrics defined in [Metrics Overview table](metrics-table) are selectively computed according to their boolean flags. The Polychromatic Pixel Reconstruction metric is always computed.
- The `plotting_config` parameter triggers plotting of the metrics results if a valid configuration file is provided. If left empty, metrics are computed without generating plots (see [Plotting Configuration](section-plotting-config)).
- Batch size and other evaluation hyperparameters can be set under `metrics_hparams` (see [Evaluation Hyperparameters](section-evaluation-hyperparameters))

(section-metrics-overview)=
### 3. Metrics Overview

(metrics-table)=
| Metric type                        | Description                                                                                                                                                                    | Relevant v3.0 Flag                                              |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------------------------------------- |
| Polychromatic Pixel Reconstruction | Computes absolute and relative RMSE of pixel residuals between the trained polychromatic PSF model and test data at low- and super-pixel resolution.                           | `eval_train_shape_results_dict`, `eval_test_shape_results_dict` |
| Monochromatic Pixel Reconstruction | Computes absolute and relative RMSE of pixel residuals as a function of wavelength between a monochromatic PSF model and test data.                                            | `eval_mono_metric`                                              |
| Optical Path Differences (OPD)     | Computes absolute and relative RMSE of residuals between predicted OPD maps and ground truth OPD.                                                                              | `eval_opd_metric`                                               |
| Weak Lensing Shape Metrics         | Second-order moments-based metrics for PSF ellipticity and size at super-pixel resolution using [GalSim HSM](https://galsim-developers.github.io/GalSim/_build/html/hsm.html). | `eval_train_shape_results_dict`, `eval_test_shape_results_dict` |

**Notes:**
- Metrics requiring ground truth (Monochromatic, OPD) are valid only on simulated datasets.
- RMSE may be less reliable for noisy stars (e.g., real data). Alternative formulations are in development.
- Super-resolution is required for Weak Lensing Shape metrics on undersampled PSFs (e.g., Euclid observations).

### 4. Top-Level Configuration Parameters

`metrics`

```yaml
metrics:
  model_save_path: <enter psf_model or checkpoint>
  saved_training_cycle: 2
  trained_model_path: </path/to/parent/directory/of/trained/model>
  trained_model_config: <enter name of trained model config file>
  eval_mono_metric: True
  eval_opd_metric: True
  eval_train_shape_results_dict: False
  eval_test_shape_results_dict: False
  plotting_config: <enter name of plotting_config.yaml or leave empty>
```

**Parameter descriptions:**

- `model_save_path`: Specifies which weights to load. Options: `psf_model` (final trained weights) or `checkpoint` (intermediate checkpoint).
- `saved_training_cycle`: Which training cycle to evaluate (e.g., `1`, `2`, ...).
- `trained_model_path`: Absolute path to the parent directory of a previously trained model. Leave empty if running `training` + `metrics` sequentially in the same workflow.
- `trained_model_config`: Filename of the training configuration (located in `<trained_model_path>/config/`).
- `eval_mono_metric`: If `True`, computes the monochromatic pixel reconstruction metric. Requires `ground_truth_model` to be configured (see [Ground Truth Model Parameters](section-ground-truth-model)).
- `eval_opd_metric`: If `True`, computes the optical path difference (OPD) metric. Requires `ground_truth_model` to be configured.
- `eval_train_shape_results_dict`: If `True`, computes Weak Lensing Shape metrics on the training dataset.
- `eval_test_shape_results_dict`: If `True`, computes Weak Lensing Shape metrics on the test dataset.
- `plotting_config`: Optional filename of a plotting configuration (e.g., `plotting_config.yaml`) to automatically generate plots after metrics evaluation. Leave empty to skip plotting.

**Notes:**

- The Polychromatic Pixel Reconstruction metric is **always computed** regardless of flag settings.
- All other metrics (`eval_mono_metric`, `eval_opd_metric`, `eval_train_shape_results_dict`, `eval_test_shape_results_dict`) are only computed when their respective flags are set to `True`.

(section-ground-truth-model)=
### 5. Ground Truth Model Parameters

Specifies parameters for generating ground truth PSFs when precomputed stars are not available in the dataset. This configuration includes a subset of the training parameters — only those needed to simulate ground truth PSFs for comparison.

`metrics.ground_truth_model`
```yaml
ground_truth_model:
  model_params:
    model_name: <ground_truth_poly or ground_truth_physical_poly>
    n_bins_lda: 20
    output_Q: 3
    oversampling_rate: 3
    output_dim: 32
    pupil_diameter: 256
    LP_filter_length: 2
    use_prior: False
    correct_centroids: False
    sigma_centroid_window: 2.5
    reference_shifts: [-0.333, -0.333]
    obscuration_rotation_angle: 0
    add_ccd_misalignments: False
    ccd_misalignments_input_path:
    interpolation_type: None
    sed_interp_pts_per_bin: 0
    sed_extrapolate: True
    sed_interp_kind: linear
    sed_sigma: 0
    x_lims: [0.0, 1000.0]
    y_lims: [0.0, 1000.0]
    param_hparams:
      random_seed: 3877572
      l2_param: 0.0
      n_zernikes: 45
      d_max: 2
      save_optim_history_param: True
    nonparam_hparams:
      d_max_nonparam: 5
      num_graph_features: 10
      l1_rate: 1.0e-8
      project_dd_features: False
      reset_dd_features: False
      save_optim_history_nonparam: True
```
**Notes:**
- **All fields shown above are required.**  Do not leave them empty. Even if the dataset contains precomputed ground truth stars, omitting these fields will prevent the metrics pipeline from running.
- This configuration uses a subset of the training parameters — telescope geometry (`tel_diameter`, `tel_focal_length`, `pix_sampling`) and sample weighting (`use_sample_weights`, `sample_weights_sigmoid`) are not required for metrics evaluation, as these are only needed during model training.
- Ground truth model parameters should match the simulation settings used to generate your dataset for meaningful comparison.
- Future releases may allow optional instantiation of `ground_truth_model` when precomputed stars are available in the dataset.

(section-evaluation-hyperparameters)=
### 6. Evaluation Hyperparameters

`metrics.metrics_hparams`
```yaml
metrics_hparams:
  batch_size: 16
  opt_stars_rel_pix_rmse: False
  l2_param: 0.0
  output_Q: 1
  output_dim: 64

  # Optimizer configuration for metrics evaluation
  optimizer:
    name: 'adam'           # Fixed to Adam for metrics evaluation
    learning_rate: 1.0e-2
    beta_1: 0.9
    beta_2: 0.999
    epsilon: 1.0e-7
    amsgrad: False
```

**Parameter descriptions:**
- `batch_size`: Number of samples processed per batch during evaluation.
- `opt_stars_rel_pix_rmse`: (_optional individual star RMSE_) If `True`, saves the relative pixel RMSE for each individual star in the test dataset in addition to the mean across the field of view.
- `l2_param`: L2 loss weight for the OPD metric.
- `output_Q`: Downsampling rate from the high-resolution pixel modeling space to the resolution at which PSF shapes are measured. Recommended value: `1`.
- `output_dim`: Pixel dimension of the PSF postage stamp. Should be large enough to contain most of the PSF signal. The required size depends on the `output_Q` value used. Recommended value: `64` or higher.
- `optimizer`: Optimizer configuration for metrics evaluation. Unlike training, metrics evaluation always uses the standard Adam optimizer.
  - `name`: Fixed to `'adam'` (no other optimizers supported for metrics).
  - `learning_rate`: Learning rate for optimizer.
  - `beta_1, beta_2`: Exponential decay rates for moment estimates.
  - `epsilon`: Small constant for numerical stability.
  - `amsgrad`: If `True`, uses AMSGrad variant of Adam.

(section-plotting-config)=
## Plotting Configuration

The `plotting_config.yaml` file defines how WaveDiff generates diagnostic plots from the metrics produced during model evaluation. While the plotting routines are mostly pre-configured internally, this file allows you to combine and compare metrics from multiple training runs, or simply visualize the results of the most recent `metrics` pipeline execution.

### 1. Purpose

This configuration controls how metric outputs from one or more WaveDiff runs are located and aggregated for plotting. It enables users to:

- Specify where metrics outputs are stored,
- Select which runs to include in joint plots,
- Associate each run with its corresponding `metrics_config.yaml`,
- Optionally display plots interactively during execution.

### 2. General Notes

- All plotting styles and figure settings are hard-coded and do not require user modification.
- If the plotting task is executed immediately after a metrics evaluation run, all fields except `plot_show` may be left empty—the pipeline will automatically locate the outputs of the active run.
- When plotting results from multiple runs, the entries in `metrics_dir` and `metrics_config` must appear **row-aligned**, with each position referring to the same run.
- If any descriptions are unclear, or if you encounter unexpected behavior, please open a [GitHub issue](<https://github.com/CosmoStat/wf-psf/issues/new>).

### 3. Configuration Structure

`plotting_params`

```yaml
plotting_params:
  # Path to the parent folder containing WaveDiff output directories
  metrics_output_path: /path/to/wf-outputs/

  # List of output directories whose metrics should be plotted
  # Leave commented/empty if plotting immediately after a metrics run
  metrics_dir:
  #   - wf-outputs-xxxxxxxxxxxxxxxxxxx1
  #   - wf-outputs-xxxxxxxxxxxxxxxxxxx2

  # List of metrics config filenames corresponding to each directory
  # Leave commented/empty if plotting immediately after a metrics run
  metrics_config:
  #   - metrics_config_1.yaml
  #   - metrics_config_2.yaml

  # If True, plots are shown interactively during execution
  plot_show: False
```

**Parameter descriptions:**

- `metrics_output_path`: Absolute path to the parent directory containing WaveDiff output folders (e.g., `/home/user/wf-outputs/`). Can be left as `<PATH>` placeholder if plotting immediately after a metrics run.
- `metrics_dir`: List of output directory names (e.g., `wf-outputs-xxxxxxxxxxxxxxxxxxx1`) whose metrics should be included in plots. **Leave empty or commented out if plotting immediately after a metrics run** — WaveDiff will automatically locate the current run's outputs.
- `metrics_config`: List of `metrics_config.yaml` filenames corresponding to each directory in `metrics_dir`. Each entry should match the config file in `<metrics_dir>/config/`. Must be row-aligned with `metrics_dir`. **Leave empty or commented out if plotting immediately after a metrics run.**
- `plot_show`: If `True`, displays plots interactively during execution. If `False`, plots are saved to disk without display.

### 4. Example Directory Structure
Below is an example of three WaveDiff runs stored under a single parent directory:

```
wf-outputs/
├── wf-outputs-xxxxxxxxxxxxxxxxxxx1
│   ├── config
│   │   ├── data_config.yaml
│   │   └── metrics_config_200.yaml
│   ├── metrics
│   │   └── metrics-poly-coherent_euclid_200stars.npy
├── wf-outputs-xxxxxxxxxxxxxxxxxxx2
│   ├── config
│   │   ├── data_config.yaml
│   │   └── metrics_config_500.yaml
│   ├── metrics
│   │   └── metrics-poly-coherent_euclid_500stars.npy
├── wf-outputs-xxxxxxxxxxxxxxxxxxx3
│   ├── config
│   │   ├── data_config.yaml
│   │   └── metrics_config_1000.yaml
│   ├── metrics
│   │   └── metrics-poly-coherent_euclid_1000stars.npy
```

### 5. Plotting Multiple Runs
To jointly plot metrics from the three runs shown above, the `plotting_config.yaml` would be:

```yaml
plotting_params:
  metrics_output_path: /path/to/wf-outputs/

  metrics_dir:
    - wf-outputs-xxxxxxxxxxxxxxxxxxx1
    - wf-outputs-xxxxxxxxxxxxxxxxxxx2
    - wf-outputs-xxxxxxxxxxxxxxxxxxx3

  metrics_config:
    - metrics_config_200.yaml
    - metrics_config_500.yaml
    - metrics_config_1000.yaml

  plot_show: False
```
This configuration instructs the plotting pipeline to load the metrics from each listed run and include them together in summary plots.

(inference_config)=
## Inference Configuration

### 1. Purpose
Configures the WaveDiff inference API for generating polychromatic PSFs from a trained model, given a set of source positions and SEDs. Unlike the CLI tasks, the inference API is designed for external use: users are expected to load their own positions and SEDs programmatically and interact with the API directly.

### 2. Key Fields

`inference`
| Field | Required | Description |
|---------------|--------------|---------|
| `batch_size` | Yes | Number of PSFs to process per batch. |
| `cycle` | Yes | Training cycle checkpoint to load (e.g. `2`). <br> WaveDiff training typically runs two cycles.|

`inference.configs`

| Field | Required | Description |
|---------------|--------------|---------|
| `trained_model_path` | Yes | Absolute path to the directory containing the trained model. |
| `model_subdir` | Yes | Subdirectory name within `trained_model_path` containing the model weights <br> (e.g. model). |
|`trained_model_config_path` | Yes | Path to the training configuration file used to train the model, relative to <br>`trained_model_path`. |
| `data_config_path` | No. | Path to a data configuration file supplying prior information (e.g. a Phase <br> Diversity calibration prior) relevant to the inference context. This may differ <br> from the data configuration used during training. Leave blank if no external <br>prior is required. |
|`schema_mode` | Yes | Dataset schema used to interpret input fields and controls which dataset <br>contract is used during conversion. |

---

**Note on `schema_mode`:**

- `INFERENCE`: standard inference mode (expects `positions` and `seds`)
- `EVALUATION`: evaluation mode (may include additional fields such as `sources` or `masks`)

`inference.model_params`

These fields are optional. Any field left blank inherits its value from the trained model configuration file. Populated fields override the corresponding `model_params` values from the training config.

| Field | Required | Description |
|---------------|--------------|---------|
| `n_bins_lambda` | inherited | Number of wavelength bins used to reconstruct polychromatic PSFs.|
| `output_Q` | inherited | Downsampling rate to match the oversampled model to the telescope's <br> native sampling. |
| `output_dim` | inherited | Pixel dimension of the output PSF postage stamp. |
| `correct_centroids` | False | If `True`, applies centroid error correction within the PSF model during inference.. |
| `add_ccd_misalignments` | False | If `True`, incorporates CCD misalignment corrections into <br> the PSF model during inference. Required data is retrieved <br> from the trained model configuration file. |

### 3. Example

```yaml
inference:
  batch_size: 16
  cycle: 2
  configs:
    trained_model_path: /path/to/trained/model/
    model_subdir: model
    trained_model_config_path: config/training_config.yaml
    data_config_path:
  model_params:
    n_bins_lambda: 8
    output_Q: 1
    output_dim: 64
  correct_centroids: False
  add_ccd_misalignments: True
```

### 4. Notes

- `trained_model_config_path` is relative to `trained_model_path`, not to the working directory.
- All `model_params` fields are optional; omitting them inherits values from the training configuration. - Only populate fields where you explicitly want to override the trained model's parameters.
- `data_config_path` is intended for cases where inference is performed in a different data context than training, for example using an updated or alternative prior. Leave blank if the trained model's own configuration is sufficient.
- `correct_centroids` and `add_ccd_misalignments` are independent model behaviour flags that modify PSF model computation during inference. Both retrieve their required data from the trained model configuration file — no additional configuration is required to enable them.

### 5. Optional: star matching (`matching`)

`wf_psf.inference.star_matching.generate_matched_psf_models` fits the trained
model to each observed star in flux and Zernike tip/tilt, by maximum likelihood
with the per-pixel inverse variance (`icovs`). The matched stamps are the input
for chi-square validation and quality control. When the model is loaded from an
inference configuration, an optional `matching` block under `inference`
configures the matcher; every key is optional:

```yaml
inference:
  # ... fields above ...
  matching:
    method: exact           # exact | fast
    anchors: 2              # fast: oversampled re-linearisations
    polish_max_iter: 3      # fast: exact iterations after the fast stage (0 = quick look)
    polish_tol_chi2: 1.0e-3 # fast: stop when the predicted chi2 decrease is below this
    max_iter: 25
    tol_chi2: 1.0e-3
    jacobian: finite_difference  # finite_difference | analytic (exact d psf / d tip/tilt)
    fd_step: 1.0e-3         # micron, step of the finite-difference Jacobian
    batch_size: 8           # stars rendered together (memory)
    init: auto              # auto | zero | moments
    compute_errors: true
```

`exact` renders the full model at every iteration. `fast` first shifts a PSF
computed once on the oversampled grid, then takes exact iterations to the same
optimum. On a CPU it is about 1.8 times faster with the default Jacobian and
1.4 times with `jacobian: analytic`.

The exact Jacobian is by default computed by central finite differences (four
renders), which work with any change to the model. `jacobian: analytic` uses a
hand-written forward-mode derivative of the polychromatic PSF layer instead
(three FFTs per wavelength for a batch of stars, about 2.5 times faster in
exact mode on a CPU). It reproduces the layer's computation, so it must be
updated with any change to the layer; models whose PSF layer is not a
`TFBatchPolychromaticPSF` fall back to finite differences.

The stamps must have the size the model renders (`output_dim` at the training
`output_Q`), so do not override `output_Q`/`output_dim` for matching. The
positions must be those the model was built with, since the physical layer
looks them up exactly.


(master_config_file)=
## Master Configuration

### 1. Purpose
The `configs.yaml` file is the master controller for WaveDiff CLI tasks. It defines **which pipeline tasks** should be executed (`training`, `metrics`, `plotting`) and in which order. Each task entry points to a dedicated YAML configuration file, allowing WaveDiff to run multiple jobs sequentially from a single entry point.

Each task points to a dedicated YAML configuration file—allowing WaveDiff to run multiple jobs sequentially using a single entry point.

### 2. General Notes

`configs.yaml` may contain any combination of the three CLI task types:

- `training`
- `metrics`
- `plotting`

-Tasks always execute **in the order they appear** in the file.
- The current release runs all jobs sequentially on a single GPU.
- Parallel multi-GPU execution is planned for a future version.
- For questions or feedback, please open a [GitHub issue](<https://github.com/CosmoStat/wf-psf/issues/new>).

### 3. Example: Multiple Training Runs

To launch a sequence of training runs (models 1…n), list each task and its corresponding configuration file:

`configs.yaml`
```yaml
---
  training_conf_1: training_config_1.yaml
  training_conf_2: training_config_2.yaml
  ...
  training_conf_n: training_config_n.yaml
```

WaveDiff will execute each training task sequentially and organize outputs as:

```
wf-outputs-xxxxxxxxxxxxxxxxxxx1/
├── checkpoint/
│   ├── checkpoint_callback_poly-coherent_euclid_200stars_1_cycle1.*
│   ├── ...
│   ├── checkpoint_callback_poly-coherent_euclid_200stars_n_cycle1.*
├── config/
│   ├── configs.yaml
│   ├── data_config.yaml
│   ├── training_config_1.yaml
│   ├── ...
│   └── training_config_n.yaml
├── optim-hist/
├── plots/
└── psf_model/
    ├── psf_model_poly-coherent_euclid_200stars_1_cycle1.*
    ├── ...
    └── psf_model_poly-coherent_euclid_200stars_n_cycle1.*
```

### 4. Example: Training + Metrics + Plotting
To evaluate metrics and generate plots after each training run, include metrics and plotting tasks in
`configs.yaml`:

```
training_conf_1: training_config_1.yaml
metrics_conf_1: metrics_config_1.yaml
plotting_conf_1: plotting_config_1.yaml
training_conf_2: training_config_2.yaml
metrics_conf_2: metrics_config_2.yaml
plotting_conf_2: plotting_config_2.yaml
...
```

Required configuration files:

```
config/
├── configs.yaml
├── data_config.yaml
├── training_config_1.yaml
├── metrics_config_1.yaml
├── plotting_config_1.yaml
├── training_config_2.yaml
├── metrics_config_2.yaml
├── plotting_config_2.yaml
└── ...
```

**Note:** Current WaveDiff versions generate one plot per metric per model. Creating combined comparison plots across multiple runs requires a separate plotting-only run (see [Plot Configuration](section-plotting-config)). Automatic combined plots may be supported in a future release.

