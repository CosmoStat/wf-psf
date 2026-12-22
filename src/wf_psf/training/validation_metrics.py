r"""Goodness of fit of the validation stars, computed at every training epoch.

:class:`ValidationGoodnessOfFit` adds two quantities to the epoch logs, which
``training_hparams.monitor`` can select for the checkpoints:

- ``val_reduced_chi2``: median over the validation stars of
  :math:`\chi^2 / \nu`;
- ``val_relative_model_error``: median of
  :math:`\hat\varepsilon = \sqrt{\max(\chi^2 - \nu, 0)} / S`.

For each validation star, the model is rendered at the star's position with
its current per-star tip/tilt (no tip/tilt fit), the flux :math:`a` is the
closed-form inverse-variance least-squares value, and over the usable pixels
(valid mask, finite positive inverse variance :math:`w`)

.. math::

    \chi^2 = \sum w (d - a p)^2, \qquad \nu = n_\mathrm{valid} - 1, \qquad
    S^2 = \sum w (a p)^2 .

These are the statistics of the ``matched_goodness_of_fit`` quality-control
metric without the tip/tilt fit, so only the flux is removed from the degrees
of freedom. A tip/tilt error left in the model raises them; the star matcher
removes it after training. Stars without an inverse variance are left out.

The validation stars are the test split of the training data, so the
selected epoch is chosen on the stars that then measure it: the estimate is
optimistic.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time

import numpy as np
import tensorflow as tf

from wf_psf.inference.variable_projection import profile_flux
from wf_psf.quality_control.dataset import build_quality_control_dataset
from wf_psf.quality_control.metrics.matched_goodness_of_fit import (
    relative_model_error,
)
from wf_psf.utils.read_config import read_section

logger = logging.getLogger(__name__)

#: Quantities that :class:`ValidationGoodnessOfFit` adds to the epoch logs.
VALIDATION_METRICS = ("val_reduced_chi2", "val_relative_model_error")


@dataclass
class ValidationMetricsConfig:
    """Configuration of the per-epoch validation statistics.

    Read from the ``training_hparams.validation_metrics`` section.

    Attributes
    ----------
    enabled : bool
        Compute them at every epoch. They are computed anyway when
        ``training_hparams.monitor`` is one of :data:`VALIDATION_METRICS`.
    icov_units : {"raw", "normalised"}
        Units of the dataset's ``icovs`` (``raw`` with a ``norm_factor``, as
        delivered by she_psf_wavediff).
    batch_size : int
        Number of stars rendered together.
    """

    enabled: bool = False
    icov_units: str = "raw"
    batch_size: int = 32

    def __post_init__(self):
        """Check the values."""
        if self.icov_units not in ("raw", "normalised"):
            raise ValueError(f"Unknown icov_units '{self.icov_units}'.")
        if self.batch_size < 1:
            raise ValueError("'batch_size' must be >= 1.")

    @classmethod
    def from_section(cls, section) -> ValidationMetricsConfig:
        """Build the configuration from the ``validation_metrics`` section.

        Parameters
        ----------
        section : RecursiveNamespace, dict or None
            The section, as read from the YAML file. Missing keys take their
            default; ``None`` (no section) gives the default configuration,
            disabled.

        Returns
        -------
        ValidationMetricsConfig
            The configuration.

        Raises
        ------
        ValueError
            If a key is unknown or a value is invalid.
        """
        return cls(**read_section(section, cls, "validation_metrics"))


def reduced_chi2_and_relative_error(
    d: np.ndarray, w: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the reduced chi-square and relative model error of each star.

    Closed-form flux, no tip/tilt fit: ``nu = n_valid - 1``.

    Parameters
    ----------
    d : np.ndarray
        Normalised stamps, shape ``(n, H, W)``.
    w : np.ndarray
        Inverse variances in the units of ``d``, zero on unusable pixels.
    p : np.ndarray
        Unit-flux model stamps.

    Returns
    -------
    reduced_chi2, relative_error : np.ndarray
        Shape ``(n,)``; NaN for a star with fewer than two usable pixels or a
        zero model.
    """
    n_valid = np.sum(w > 0, axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        flux, chi2 = profile_flux(d, w, p)
        dof = np.where(n_valid > 1, n_valid - 1.0, np.nan)
        snr = np.abs(flux) * np.sqrt(np.sum(w * p * p, axis=(1, 2)))
        reduced = chi2 / dof
    reduced = np.where(np.isfinite(reduced), reduced, np.nan)
    return reduced, relative_model_error(chi2, dof, snr)


def _median(values: np.ndarray) -> float:
    """Return the median of the finite values, NaN if there is none."""
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


class ValidationGoodnessOfFit(tf.keras.callbacks.Callback):
    """Add the validation stars' goodness of fit to the epoch logs.

    At the end of every epoch, renders the model for the validation stars
    and adds ``val_reduced_chi2`` and ``val_relative_model_error``, the
    medians over the stars, to the epoch logs. Build it with
    :func:`build_validation_callback`, and put it before any callback that
    reads these quantities (e.g. the checkpoint callback).

    Parameters
    ----------
    inputs : list of tf.Tensor
        Model inputs of the validation stars: ``[positions, packed_seds]``.
    sources : np.ndarray
        Their normalised stamps, shape ``(n, H, W)``.
    weights : np.ndarray
        Their inverse variances in the units of ``sources``, zero on unusable
        pixels (masked, no information, no noise model).
    batch_size : int, optional
        Number of stars rendered together.
    """

    def __init__(self, inputs, sources, weights, batch_size: int = 32):
        super().__init__()
        self.inputs = inputs
        self.sources = sources
        self.weights = weights
        self.batch_size = batch_size

    def compute(self, model) -> dict[str, np.ndarray]:
        """Render the model and return the statistics of each star.

        Parameters
        ----------
        model : tf.keras.Model
            The PSF model.

        Returns
        -------
        dict
            ``reduced_chi2`` and ``relative_model_error``, shape ``(n,)``.
        """
        p = model.predict(self.inputs, batch_size=self.batch_size, verbose=0)
        reduced, error = reduced_chi2_and_relative_error(
            self.sources, self.weights, np.asarray(p, dtype=np.float64)
        )
        return {"reduced_chi2": reduced, "relative_model_error": error}

    def on_epoch_end(self, epoch, logs=None):
        """Compute the statistics and add their medians to the logs.

        Parameters
        ----------
        epoch : int
            Epoch index (0-based) of the current part.
        logs : dict
            The epoch logs, updated in place.
        """
        t0 = time.time()
        per_star = self.compute(self.model)
        medians = {
            "val_reduced_chi2": _median(per_star["reduced_chi2"]),
            "val_relative_model_error": _median(per_star["relative_model_error"]),
        }
        if logs is not None:
            logs.update(medians)
        logger.info(
            "Epoch %d: val_reduced_chi2 = %.10g, val_relative_model_error = "
            "%.10g (%d validation stars, %.1f s).",
            epoch + 1,
            medians["val_reduced_chi2"],
            medians["val_relative_model_error"],
            len(self.sources),
            time.time() - t0,
        )


def build_validation_callback(
    psf_model,
    training_adapter,
    config: ValidationMetricsConfig,
) -> ValidationGoodnessOfFit:
    """Build the callback on the validation stars of a training run.

    The stamps, masks and inverse variances come from the model's dataset
    (``psf_model.data``, the complete dataset the model was built on), rows
    ``training_adapter.validation_indices``; the model inputs are
    ``training_adapter.validation_inputs``, as for ``val_loss``. Stars with
    fewer than two usable pixels (usually: no inverse variance) are left out.

    Parameters
    ----------
    psf_model : tf.keras.Model
        The model to train.
    training_adapter : TrainingDataAdapter
        The training data.
    config : ValidationMetricsConfig
        The configuration.

    Returns
    -------
    ValidationGoodnessOfFit
        The callback.

    Raises
    ------
    ValueError
        If the model or the data lack what the statistics need (dataset,
        validation stars, inverse variances), or if the rows do not match.
    """
    data = getattr(psf_model, "data", None)
    if data is None:
        raise ValueError(
            f"The validation metrics need the model's dataset; "
            f"{type(psf_model).__name__} keeps none."
        )
    rows = training_adapter.validation_indices
    if rows is None or len(rows) == 0:
        raise ValueError(
            "The validation metrics need validation stars; the training "
            "adapter records no validation rows."
        )
    view = build_quality_control_dataset(data, icov_units=config.icov_units)
    if view.icovs is None:
        raise ValueError(
            "The validation metrics need the dataset's inverse variances (icovs)."
        )
    inputs = list(training_adapter.validation_inputs)
    if not np.array_equal(
        np.asarray(inputs[0], dtype=np.float32),
        np.asarray(view.positions, dtype=np.float32)[rows],
    ):
        raise ValueError(
            "The validation inputs are not the dataset rows of the validation "
            "split; the rows are not aligned."
        )

    # Weights: the inverse variance on the usable pixels (unmasked, finite and
    # positive inverse variance), zero elsewhere.
    icovs = np.asarray(view.icovs[rows], dtype=np.float64)
    masks = np.asarray(view.masks[rows], dtype=bool)
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(icovs) & (icovs > 0) & ~masks
    weights = np.where(usable, icovs, 0.0)

    # A star needs two usable pixels: one degree of freedom goes to the flux.
    keep = usable.sum(axis=(1, 2)) > 1
    if not keep.any():
        raise ValueError(
            "No validation star has an inverse variance: the validation "
            f"metrics {list(VALIDATION_METRICS)} cannot be computed."
        )
    if not keep.all():
        logger.warning(
            "Validation metrics: %d of %d validation star(s) without usable "
            "inverse variance are left out.",
            int((~keep).sum()),
            len(keep),
        )

    callback = ValidationGoodnessOfFit(
        inputs=[tf.boolean_mask(x, keep) for x in inputs],
        sources=np.asarray(view.sources[rows], dtype=np.float64)[keep],
        weights=weights[keep],
        batch_size=config.batch_size,
    )
    logger.info(
        "Validation metrics %s on %d validation star(s) at every epoch.",
        list(VALIDATION_METRICS),
        int(keep.sum()),
    )
    return callback
