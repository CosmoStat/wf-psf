r"""Refinement of the stars' tip/tilt between training cycles.

The physical layer of a ``physical_poly`` model holds a fixed tip/tilt per
star, first estimated from the moments of the star's stamp. Once a cycle has
trained the model, the star matcher of :mod:`wf_psf.inference.star_matching`
estimates it again with the model itself. :func:`refine_centroids` runs after
every training cycle but the last:

1. the tip/tilt of the non-parametric OPD is moved into each star's tip/tilt
   (:meth:`~wf_psf.psf_models.models.psf_model_physical_polychromatic.TFPhysicalPolychromaticField.transfer_nonparam_tip_tilt`),
   which leaves every PSF unchanged;
2. the model is matched to every star in tip/tilt, starting from that value;
3. each star's tip/tilt becomes the matched value.

A tip/tilt only translates the PSF. With the parametric tip/tilt masked
(``param_hparams.fit_tip_tilt: false``), each star's tip/tilt then lives only in
its own term of the physical layer.

By default the matching uses the training loss's pixel weights and flux
(``weights: loss``): each star's tip/tilt then minimises the loss that the
next cycle minimises, so training and refinement descend one objective, block
by block. ``weights: inverse_variance`` uses the maximum-likelihood fit of the
star matcher instead. The stars are those the model was built with (training
and validation); none is added or removed.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, fields
import logging
import time
from typing import Any

import numpy as np

from wf_psf.inference.star_matching import MatchingConfig, StarMatcher
from wf_psf.quality_control.dataset import build_quality_control_dataset
from wf_psf.quality_control.metrics.matched_goodness_of_fit import (
    optimal_snr,
    relative_model_error,
)

logger = logging.getLogger(__name__)

#: Flux treatment of each training loss (``training_hparams.loss``): the
#: masked MSE compares the unit-flux model; the fitted-flux loss fits a
#: least-squares flux; the renormalised loss divides the model by its sum over
#: the unmasked pixels.
LOSS_FLUX = {
    "mse": "fixed",
    "mask_mse": "fixed",
    "mask_mse_fitted_flux": "fitted",
    "mask_mse_renormalised": "renormalised",
}

#: Matching keys set by the refinement itself.
_RESERVED_MATCHING_KEYS = ("weights", "flux", "init")

#: Model methods (class attributes) the refinement needs.
_MODEL_METHODS = ("tip_tilt_prior", "set_tip_tilt_prior", "transfer_nonparam_tip_tilt")
#: Model data (instance attributes) the refinement needs.
_MODEL_DATA = ("data", "positions")


def _as_dict(mapping: Any) -> dict:
    """Return a dict or a namespace (e.g. ``RecursiveNamespace``) as a dict."""
    return dict(mapping) if isinstance(mapping, dict) else dict(vars(mapping))


def _refinement_matching(mapping: Any) -> MatchingConfig:
    """Build the ``matching`` block: Fisher errors off by default, no reserved key.

    Raises
    ------
    ValueError
        If the block sets a key that the refinement sets itself.
    """
    values = {} if mapping is None else _as_dict(mapping)
    reserved = sorted(set(values) & set(_RESERVED_MATCHING_KEYS))
    if reserved:
        raise ValueError(
            f"centroid_refinement.matching cannot set {reserved}: the "
            "refinement sets them (see 'weights')."
        )
    return MatchingConfig.from_mapping({"compute_errors": False, **values})


@dataclass(frozen=True)
class CentroidRefinementConfig:
    """Configuration of the refinement (``training_hparams.centroid_refinement``).

    Attributes
    ----------
    enabled : bool
        Refine the tip/tilt after every cycle but the last. Default False.
    weights : {"loss", "inverse_variance"}
        Fit of the tip/tilt. ``loss`` (default): the training loss's pixel
        weights (uniform over the unmasked pixels) and flux treatment.
        ``inverse_variance``: the star matcher's maximum-likelihood fit.
    icov_units : {"raw", "normalised"}
        Units of the dataset's ``icovs`` (``raw`` with a ``norm_factor``, as
        delivered by she_psf_wavediff).
    matching : MatchingConfig
        Other settings of the star matcher (``method``, ``batch_size``,
        ``max_iter``, ...). Its ``weights``, ``flux`` and ``init`` are set by
        the refinement; ``compute_errors`` defaults to False.
    """

    enabled: bool = False
    weights: str = "loss"
    icov_units: str = "raw"
    matching: MatchingConfig = dataclasses.field(
        default_factory=lambda: MatchingConfig(compute_errors=False)
    )

    def __post_init__(self):
        """Validate the configuration values."""
        if self.weights not in ("loss", "inverse_variance"):
            raise ValueError(f"Unknown centroid refinement weights '{self.weights}'.")
        if self.icov_units not in ("raw", "normalised"):
            raise ValueError(f"Unknown icov_units '{self.icov_units}'.")

    @classmethod
    def from_mapping(cls, mapping: Any = None) -> CentroidRefinementConfig:
        """Build a configuration from a dict, a namespace or ``None``.

        Parameters
        ----------
        mapping : CentroidRefinementConfig, dict, RecursiveNamespace or None
            Configuration values; missing keys take their default.

        Returns
        -------
        CentroidRefinementConfig
            The configuration.

        Raises
        ------
        ValueError
            If ``mapping`` or its ``matching`` block contains unknown keys, or
            if the ``matching`` block sets a key reserved to the refinement.
        """
        if mapping is None:
            return cls()
        if isinstance(mapping, cls):
            return mapping
        values = _as_dict(mapping)
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown centroid_refinement keys: {unknown}.")
        matching = values.pop("matching", None)
        if not isinstance(matching, MatchingConfig):
            matching = _refinement_matching(matching)
        return cls(matching=matching, **values)

    def matching_config(self, loss_type: str | None) -> MatchingConfig:
        """Return the star-matcher configuration for a training loss.

        Parameters
        ----------
        loss_type : str or None
            The training loss (``training_hparams.loss``); ``None`` means
            ``mse``.

        Returns
        -------
        MatchingConfig
            ``matching`` with the weights and flux of the refinement, and a
            zero start (``init: zero``): the matcher fits offsets on top of
            each star's current tip/tilt.

        Raises
        ------
        ValueError
            If ``weights`` is ``loss`` and the loss is not supported.
        """
        if self.weights == "inverse_variance":
            weights, flux = "inverse_variance", "fitted"
        else:
            loss_type = "mse" if loss_type is None else loss_type
            if loss_type not in LOSS_FLUX:
                raise ValueError(
                    f"No centroid refinement for the training loss '{loss_type}' "
                    f"with weights 'loss'; supported: {sorted(LOSS_FLUX)}."
                )
            weights, flux = "uniform", LOSS_FLUX[loss_type]
        return dataclasses.replace(
            self.matching, weights=weights, flux=flux, init="zero"
        )


def check_refinement_support(psf_model) -> None:
    """Raise if the model cannot have its tip/tilt refined.

    Parameters
    ----------
    psf_model : tf.keras.Model
        The PSF model to train.

    Raises
    ------
    TypeError
        If the model lacks the per-star tip/tilt methods (only
        ``physical_poly`` has them).
    ValueError
        If the model holds no per-star tip/tilt.
    """
    missing = [n for n in _MODEL_METHODS if not hasattr(type(psf_model), n)]
    missing += [n for n in _MODEL_DATA if getattr(psf_model, n, None) is None]
    if missing:
        raise TypeError(
            f"Centroid refinement needs a model with per-star tip/tilt (e.g. "
            f"physical_poly); {type(psf_model).__name__} lacks {missing}."
        )
    _ = psf_model.tip_tilt_prior  # raises ValueError without per-star terms
    if getattr(psf_model, "fit_tip_tilt", True):
        logger.warning(
            "Centroid refinement with a parametric part that fits tip/tilt: "
            "set param_hparams.fit_tip_tilt to false so that each star's "
            "tip/tilt lives only in its per-star term."
        )


@dataclass
class CentroidRefinement:
    """Result of one refinement, aligned with the model's stars.

    Attributes
    ----------
    cycle : int
        The training cycle after which the refinement ran.
    positions : np.ndarray
        Star positions, shape ``(n, 2)``.
    is_training : np.ndarray
        True for training stars, False for validation stars (all True if
        unknown).
    tip_tilt_before : np.ndarray
        Per-star tip/tilt of the physical layer at the end of the cycle,
        microns, shape ``(n, 2)``.
    tip_tilt_transferred : np.ndarray
        Tip/tilt moved from the non-parametric OPD, microns, shape ``(n, 2)``.
    tip_tilt_after : np.ndarray
        Per-star tip/tilt for the next cycle, microns, shape ``(n, 2)``.
    updated : np.ndarray
        False for stars the matcher returned no value for (no usable pixel or
        non-finite fit); they keep ``before + transferred``.
    centroid : np.ndarray
        Centroid of the matched model in its stamp, ``(x, y)`` = (column,
        row), pixels.
    flux, chi2, dof, reduced_chi2, relative_model_error : np.ndarray
        Inverse-variance statistics of the matched model (NaN without a noise
        model).
    converged : np.ndarray
        The fit met its stopping rule.
    n_iter : np.ndarray
        Fit iterations.
    elapsed : float
        Wall time of the refinement, seconds.
    """

    cycle: int
    positions: np.ndarray
    is_training: np.ndarray
    tip_tilt_before: np.ndarray
    tip_tilt_transferred: np.ndarray
    tip_tilt_after: np.ndarray
    updated: np.ndarray
    centroid: np.ndarray
    flux: np.ndarray
    chi2: np.ndarray
    dof: np.ndarray
    reduced_chi2: np.ndarray
    relative_model_error: np.ndarray
    converged: np.ndarray
    n_iter: np.ndarray
    elapsed: float

    def summary(self) -> dict[str, dict[str, float]]:
        """Return the median and standard deviation of the statistics per split.

        Returns
        -------
        dict
            ``{"training" | "validation": {"n", "reduced_chi2_median",
            "reduced_chi2_std", "relative_model_error_median",
            "relative_model_error_std"}}``, over the finite values. A split
            without stars is omitted.
        """
        out = {}
        for name, rows in (
            ("training", self.is_training),
            ("validation", ~self.is_training),
        ):
            if not rows.any():
                continue
            entry = {"n": int(rows.sum())}
            for key in ("reduced_chi2", "relative_model_error"):
                values = getattr(self, key)[rows]
                values = values[np.isfinite(values)]
                entry[f"{key}_median"] = (
                    float(np.median(values)) if values.size else float("nan")
                )
                entry[f"{key}_std"] = (
                    float(np.std(values)) if values.size else float("nan")
                )
            out[name] = entry
        return out

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary of arrays (e.g. for ``np.savez``)."""
        return {f.name: np.asarray(getattr(self, f.name)) for f in fields(self)}

    def save(self, path) -> None:
        """Save the result as an ``.npz`` file.

        Parameters
        ----------
        path : str or path-like
            Output file.
        """
        np.savez(path, **self.to_dict())

    def log(self) -> None:
        """Log the counts and the statistics of each split."""
        n_failed = int((~self.updated).sum())
        logger.info(
            "Centroid refinement after cycle %d: %d star(s), %d updated, in %.1f s.",
            self.cycle,
            len(self.updated),
            int(self.updated.sum()),
            self.elapsed,
        )
        if n_failed:
            logger.warning(
                "Centroid refinement: no matched tip/tilt for %d star(s); "
                "they keep their previous value.",
                n_failed,
            )
        for name, entry in self.summary().items():
            logger.info(
                "  %s stars (%d): reduced chi2 median %.3f, std %.3f; "
                "relative model error median %.4f, std %.4f.",
                name,
                entry["n"],
                entry["reduced_chi2_median"],
                entry["reduced_chi2_std"],
                entry["relative_model_error_median"],
                entry["relative_model_error_std"],
            )


def refine_centroids(
    psf_model,
    config: CentroidRefinementConfig,
    loss_type: str | None,
    cycle: int,
    is_training: np.ndarray | None = None,
    model_params=None,
) -> CentroidRefinement:
    """Re-estimate each star's tip/tilt with the current model.

    Parameters
    ----------
    psf_model : tf.keras.Model
        Model being trained (``physical_poly``); its per-star tip/tilt and
        non-parametric features are updated in place.
    config : CentroidRefinementConfig
        Refinement configuration.
    loss_type : str or None
        The training loss, which sets the fit with ``weights: loss``.
    cycle : int
        The cycle that just ended (for the record).
    is_training : np.ndarray, optional
        Training flag of each star of the model (rows of ``psf_model.data``).
    model_params : RecursiveNamespace, optional
        Model parameters; defaults to ``psf_model.model_params``.

    Returns
    -------
    CentroidRefinement
        The tip/tilt before and after, and the statistics of the matched model.

    Raises
    ------
    ValueError
        If the dataset rows are not those of the model's per-star terms.
    """
    t0 = time.time()
    check_refinement_support(psf_model)
    view = build_quality_control_dataset(
        psf_model.data, icov_units=config.icov_units, is_training=is_training
    )
    positions = np.asarray(view.positions, dtype=np.float32)
    if not np.array_equal(positions, np.asarray(psf_model.positions)):
        raise ValueError(
            "The model's dataset positions differ from its per-star positions; "
            "the rows are not aligned."
        )
    n = len(positions)
    training = (
        np.ones(n, dtype=bool)
        if view.is_training is None
        else np.asarray(view.is_training, dtype=bool)
    )

    # 1. Move the non-parametric tip/tilt into the per-star term (PSFs unchanged).
    before = psf_model.tip_tilt_prior
    transferred = psf_model.transfer_nonparam_tip_tilt()

    # 2. Fit each star's tip/tilt. The matcher fits an offset zeta on top of
    #    the star's current per-star tip/tilt, starting from zero.
    matcher = StarMatcher(psf_model, model_params, config.matching_config(loss_type))
    matched = matcher.match(
        view.sources,
        positions,
        view.seds,
        icovs=view.icovs,
        masks=view.masks,
        zeta_init=np.zeros((n, 2)),
    )

    # 3. Accept every matched value; a star without a fit keeps its value.
    updated = matched.fitted & np.all(np.isfinite(matched.zeta), axis=1)
    after = psf_model.tip_tilt_prior  # a new array: before + transferred
    after[updated] += matched.zeta[updated]
    psf_model.set_tip_tilt_prior(after)

    # Statistics of the matched model, as in the matched_goodness_of_fit metric.
    snr = optimal_snr(matched.stamps, view.icovs, view.masks)
    snr = np.where(matched.noise_model, snr, np.nan)  # NaN without a noise model
    result = CentroidRefinement(
        cycle=int(cycle),
        positions=positions,
        is_training=training,
        tip_tilt_before=before,
        tip_tilt_transferred=transferred,
        tip_tilt_after=psf_model.tip_tilt_prior,
        updated=updated,
        centroid=matched.star_centres(),
        flux=matched.flux,
        chi2=matched.chi2,
        dof=matched.dof,
        reduced_chi2=matched.reduced_chi2,
        relative_model_error=relative_model_error(matched.chi2, matched.dof, snr),
        converged=matched.converged,
        n_iter=matched.n_iter,
        elapsed=time.time() - t0,
    )
    result.log()
    return result
