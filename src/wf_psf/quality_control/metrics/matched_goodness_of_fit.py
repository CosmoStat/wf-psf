"""Goodness of fit of matched PSF models.

Exposes, as quality-control diagnostics, the chi-square statistics of a PSF
model matched to each star in flux and Zernike tip/tilt by maximum likelihood
with the per-pixel inverse variance
(:func:`~wf_psf.inference.star_matching.generate_matched_psf_models`). Unlike
:class:`~wf_psf.quality_control.metrics.goodness_of_fit.GoodnessOfFitMetric`,
which describes the residuals of unmatched predictions, no mean residual is
subtracted and the three fitted parameters are removed from the degrees of
freedom.

The metric reads a :class:`~wf_psf.inference.star_matching.MatchingResult`
from the resource ``star_matching.<variant>`` (``star_matching.default`` by
default). The caller computes it once and passes it through
``provided_resources``, so the same matched stamps can also be written to
validation products.

Example configuration::

    resources:
      star_matching:
        default: {}          # provided by the caller

    metrics:
      matched_goodness_of_fit:
        enabled: true
        required_resources: [star_matching.default]
        params: {}           # optional: {resource: star_matching.<variant>}

    rejection:
      matched_goodness_of_fit:
        enabled: true
        diagnostic: reduced_chi2
        policy: {threshold: {value: 3.0, operator: "<"}}

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from typing import ClassVar

import numpy as np

from wf_psf.inference.star_matching import MatchingResult
from wf_psf.quality_control.context import QualityControlContext

from .base import QualityMetric

#: Resource read by default.
DEFAULT_RESOURCE = "star_matching.default"


class MatchedGoodnessOfFitMetric(QualityMetric):
    """Chi-square statistics of the matched model of each star.

    Diagnostics, one value per sample:

    ``chi2``
        ``sum icov (data - matched model)**2`` over the usable pixels.
    ``dof``
        ``n_valid - 3`` (flux and two tip/tilt offsets fitted); NaN where the
        chi-square is undefined or ``n_valid <= 3``.
    ``reduced_chi2``
        ``chi2 / dof``.
    ``p_value``
        ``P(chi2_dof > chi2)``.
    ``n_valid``
        Usable pixels: valid in the mask, finite positive inverse variance.
    ``model_flux_masked_fraction``
        Fraction of the matched model's flux that falls on masked pixels
        (dataset ``masks``, ``True`` = unusable). A low chi-square says little
        when this fraction is large: the informative pixels were not compared.
        Defined for every star (unfitted stars use the model at their starting
        offset); NaN if the model stamp sums to zero.
    ``snr``
        Optimal signal-to-noise ratio of the matched model,
        ``sqrt(sum icov * model**2)`` over the usable pixels (dataset
        ``icovs``, in the units of the sources).
    ``relative_model_error``
        ``sqrt(max(chi2 - dof, 0)) / snr``: the model residual in excess of
        the noise, relative to the star's signal, both weighted by the
        inverse variance. If the model misses a fixed fraction ``e`` of a
        star's profile, ``chi2 - dof ~ e**2 * snr**2``, so ``reduced_chi2``
        grows with brightness while this ratio estimates ``e`` whatever the
        brightness. Zero when ``chi2 <= dof`` (residual consistent with
        noise).

    Stars without a noise model (no inverse variance) or that could not be
    fitted have NaN chi-square statistics (``chi2``, ``dof``,
    ``reduced_chi2``, ``p_value``), ``snr`` and ``relative_model_error``,
    which every threshold policy rejects; their ``n_valid`` is 0.

    Parameters
    ----------
    params : dict
        Optional ``resource``: identifier of the matching result to read
        (default :data:`DEFAULT_RESOURCE`).
    """

    name = "matched_goodness_of_fit"
    diagnostics: ClassVar[frozenset[str]] = frozenset(
        {
            "chi2",
            "dof",
            "reduced_chi2",
            "p_value",
            "n_valid",
            "model_flux_masked_fraction",
            "snr",
            "relative_model_error",
        }
    )

    def compute(self, context: QualityControlContext) -> dict[str, np.ndarray]:
        """Return the matched chi-square diagnostics of every sample.

        Parameters
        ----------
        context : QualityControlContext
            Context holding the dataset and the matching result resource.

        Returns
        -------
        dict[str, np.ndarray]
            Diagnostics aligned with the dataset samples.

        Raises
        ------
        TypeError
            If the resource is not a ``MatchingResult``.
        ValueError
            If the matching result is not aligned with the dataset.
        """
        resource = (self.params or {}).get("resource", DEFAULT_RESOURCE)
        result = context.resources[resource]
        if not isinstance(result, MatchingResult):
            raise TypeError(
                f"Resource '{resource}' must be a MatchingResult (from "
                f"generate_matched_psf_models), got {type(result).__name__}."
            )
        sources = getattr(context.dataset, "sources", None)
        if sources is not None and len(result) != len(sources):
            raise ValueError(
                f"Resource '{resource}' has {len(result)} stars but the dataset "
                f"has {len(sources)}; they must be aligned row by row."
            )
        masks = getattr(context.dataset, "masks", None)
        snr = _optimal_snr(
            result.stamps, getattr(context.dataset, "icovs", None), masks
        )
        snr = np.where(np.asarray(result.noise_model, dtype=bool), snr, np.nan)
        chi2 = np.asarray(result.chi2, dtype=float)
        # NaN where undefined, whatever the result's origin (a result reloaded
        # from an older file may hold n_valid - 3 <= 0 there).
        dof = np.asarray(result.dof, dtype=float)
        dof = np.where(np.isfinite(chi2) & (dof > 0), dof, np.nan)
        return {
            "chi2": chi2,
            "dof": dof,
            "reduced_chi2": np.asarray(result.reduced_chi2, dtype=float),
            "p_value": np.asarray(result.p_value, dtype=float),
            "n_valid": np.asarray(result.n_valid, dtype=float),
            "model_flux_masked_fraction": _masked_flux_fraction(result.stamps, masks),
            "snr": snr,
            "relative_model_error": _relative_model_error(chi2, dof, snr),
        }


def _masked_flux_fraction(stamps: np.ndarray, masks: np.ndarray | None) -> np.ndarray:
    """Return the fraction of each stamp's flux on masked pixels.

    Parameters
    ----------
    stamps : np.ndarray
        Model stamps, shape ``(n, H, W)``.
    masks : np.ndarray or None
        Pixel masks (``True`` or ``1`` = unusable), same shape; ``None`` means
        no masked pixel.

    Returns
    -------
    np.ndarray
        Fraction per stamp, NaN where the stamp sums to zero.
    """
    stamps = np.asarray(stamps, dtype=float)
    total = stamps.sum(axis=(1, 2))
    if masks is None:
        masked = np.zeros_like(total)
    else:
        masked = np.where(np.asarray(masks).astype(bool), stamps, 0.0).sum(axis=(1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total != 0, masked / total, np.nan)


def _optimal_snr(
    stamps: np.ndarray, icovs: np.ndarray | None, masks: np.ndarray | None
) -> np.ndarray:
    """Return ``sqrt(sum icov * stamp**2)`` over each stamp's usable pixels.

    Parameters
    ----------
    stamps : np.ndarray
        Model stamps, shape ``(n, H, W)``.
    icovs : np.ndarray or None
        Inverse variances in the units of the stamps, same shape. Pixels with
        a non-finite or non-positive value are not usable. ``None`` gives NaN.
    masks : np.ndarray or None
        Pixel masks (``True`` or ``1`` = unusable), same shape.

    Returns
    -------
    np.ndarray
        Signal-to-noise ratio per stamp, NaN where no pixel is usable.
    """
    stamps = np.asarray(stamps, dtype=float)
    if icovs is None:
        return np.full(len(stamps), np.nan)
    icovs = np.asarray(icovs, dtype=float)
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(icovs) & (icovs > 0)
    if masks is not None:
        usable &= ~np.asarray(masks).astype(bool)
    signal2 = np.where(usable, icovs * stamps**2, 0.0).sum(axis=(1, 2))
    return np.where(usable.any(axis=(1, 2)), np.sqrt(signal2), np.nan)


def _relative_model_error(
    chi2: np.ndarray, dof: np.ndarray, snr: np.ndarray
) -> np.ndarray:
    """Return ``sqrt(max(chi2 - dof, 0)) / snr`` (NaN where undefined).

    Parameters
    ----------
    chi2, dof, snr : np.ndarray
        Chi-square, degrees of freedom and optimal signal-to-noise ratio.

    Returns
    -------
    np.ndarray
        Relative model error per star.
    """
    excess = np.asarray(chi2, dtype=float) - np.asarray(dof, dtype=float)
    snr = np.asarray(snr, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        error = np.sqrt(np.clip(excess, 0.0, None)) / snr
    return np.where(np.isfinite(excess) & (snr > 0), error, np.nan)
