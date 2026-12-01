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
        ``n_valid - 3`` (flux and two tip/tilt offsets fitted).
    ``reduced_chi2``
        ``chi2 / dof``.
    ``p_value``
        ``P(chi2_dof > chi2)``.
    ``n_valid``
        Usable pixels: valid in the mask, finite positive inverse variance.

    Stars without a noise model (no inverse variance) or that could not be
    fitted have NaN statistics, which every threshold policy rejects.

    Parameters
    ----------
    params : dict
        Optional ``resource``: identifier of the matching result to read
        (default :data:`DEFAULT_RESOURCE`).
    """

    name = "matched_goodness_of_fit"
    diagnostics: ClassVar[frozenset[str]] = frozenset(
        {"chi2", "dof", "reduced_chi2", "p_value", "n_valid"}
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
        return {
            "chi2": np.asarray(result.chi2, dtype=float),
            "dof": np.asarray(result.dof, dtype=float),
            "reduced_chi2": np.asarray(result.reduced_chi2, dtype=float),
            "p_value": np.asarray(result.p_value, dtype=float),
            "n_valid": np.asarray(result.n_valid, dtype=float),
        }
