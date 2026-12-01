"""
Constants for dataset handling and preprocessing.

This module defines shared default values used across the data pipeline,
including canonical internal dataset field names and default parameters
used throughout wf_psf for dataset processing operations.

External datasets may use arbitrary field names which are mapped
to these canonical identifiers through the data configuration
and adapter layers.

Author(s): Jennifer Pollack <jennifer.pollack@cea.fr>
"""

CANONICAL_DATASET_KEYS = (
    "sources",
    "positions",
    "seds",
)  # canonical dataset fields
OPTIONAL_KEYS = ("masks", "zernike_prior")
INFERENCE_OPTIONAL_KEYS = OPTIONAL_KEYS + ("sources",)

# Optional per-sample noise-model fields. They are not converted to TensorFlow
# (not part of any schema) but are kept aligned with the canonical fields when
# a dataset is split or joined.
#   icovs:       per-pixel inverse variance of the *raw* stamp (e-^-2), shape
#                (n, H, W). NaN = unavailable, 0 = no information (masked).
#   norm_factor: per-sample divisor applied to the raw stamp to obtain the
#                normalised source image (e-), shape (n,).
NOISE_MODEL_KEYS = ("icovs", "norm_factor")
PER_SAMPLE_OPTIONAL_KEYS = OPTIONAL_KEYS + NOISE_MODEL_KEYS
# Value written by she_psf_wavediff's ``normalize_images`` for zero-flux stamps.
NORM_FACTOR_SENTINEL = 1e-10
DATASET_INDEX_KEY = "positions"
DEFAULT_TRAIN_FRACTION = 0.8  # default train/test split ratio
DEFAULT_SEED = 42  # default RNG seed for reproducible splits

## Handler keys
# Key for SED processing handler
SED_DOMAIN = "seds"
