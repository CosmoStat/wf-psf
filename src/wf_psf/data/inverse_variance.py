"""Inverse-variance resolution for PSF datasets.

Converts the per-pixel inverse variances (``icovs``) delivered with a dataset
into the units of the normalised source images used by WaveDiff, applies the
conventions for missing information, and reconciles them with the pixel masks.

Conventions
-----------
masks
    ``1``/``True`` marks a bad (excluded) pixel, as everywhere in the dataset
    layer.
icovs
    Per-pixel inverse variance. ``0`` means *no information* (infinite
    variance): the pixel is excluded. ``NaN`` means *unavailable*: a sample
    whose icov has no finite value has no noise model. Isolated non-finite
    pixels in an otherwise available icov are excluded like ``0``.
norm_factor
    The divisor applied to the raw stamp to obtain the normalised source
    image, ``sources = raw / norm_factor`` (in e-). Values that are not finite
    or not larger than :data:`~wf_psf.data.constants.NORM_FACTOR_SENTINEL`
    (written for zero-flux stamps) mark the sample as invalid.
units
    With ``icov_units="raw"`` the icov refers to the raw stamp and is
    converted as ``icov_norm = icov_raw * norm_factor**2``. With
    ``icov_units="normalised"`` it already refers to ``sources``.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import logging
from typing import Literal
import warnings

import numpy as np

from wf_psf.data.constants import NORM_FACTOR_SENTINEL
from wf_psf.utils.noise import NoiseEstimator

logger = logging.getLogger(__name__)

IcovUnits = Literal["raw", "normalised"]
IcovFallback = Literal["none", "mad"]


class IcovStatus(IntEnum):
    """Per-sample provenance of the resolved inverse variance.

    Attributes
    ----------
    OK
        The dataset icov is used.
    MAD_FALLBACK
        The dataset icov is unavailable; a uniform inverse variance from the
        MAD background noise of the stamp is used. It ignores the photon noise
        of the source, so the chi-square of bright sources is overestimated.
    UNAVAILABLE
        No noise model: the icov is unavailable and no fallback was requested
        (or the fallback failed). The resolved icov is NaN.
    INVALID_NORM_FACTOR
        The normalisation factor is the zero-flux sentinel or not finite. The
        resolved icov is NaN.
    """

    OK = 0
    MAD_FALLBACK = 1
    UNAVAILABLE = 2
    INVALID_NORM_FACTOR = 3


@dataclass(frozen=True)
class ResolvedInverseVariance:
    """Inverse variances in the units of the normalised source images.

    Attributes
    ----------
    icovs : np.ndarray
        Inverse variances, shape ``(n, H, W)``, float64. ``0`` on excluded
        pixels of samples with a noise model; ``NaN`` on every pixel of a
        sample without one (see ``status``).
    usable : np.ndarray
        Boolean array, shape ``(n, H, W)``. ``True`` where the pixel enters a
        chi-square: valid in the mask, finite and strictly positive icov.
    status : np.ndarray
        Per-sample :class:`IcovStatus` codes, shape ``(n,)``, int8.
    n_inconsistent : np.ndarray
        Per-sample count of pixels that the mask marks as valid but whose icov
        is ``<= 0`` or not finite, for samples with a dataset icov. Such
        pixels are excluded.
    """

    icovs: np.ndarray
    usable: np.ndarray
    status: np.ndarray
    n_inconsistent: np.ndarray

    @property
    def available(self) -> np.ndarray:
        """Return a boolean array, True for samples with a noise model."""
        return (self.status == IcovStatus.OK) | (self.status == IcovStatus.MAD_FALLBACK)

    def merged_masks(self, masks: np.ndarray | None = None) -> np.ndarray:
        """Return masks with the pixels that carry no information added.

        For samples with a noise model, a pixel is marked bad (``True``) if
        the dataset mask marks it bad or its icov is ``<= 0`` or not finite.
        Samples without a noise model keep the dataset mask, so that the NaN
        icov, not the mask, signals the missing noise model.

        Parameters
        ----------
        masks : np.ndarray, optional
            Dataset masks (``True`` = bad), shape ``(n, H, W)``. All pixels
            valid if omitted.

        Returns
        -------
        np.ndarray
            Boolean masks, ``True`` = bad, shape ``(n, H, W)``.
        """
        base = (
            np.zeros(self.usable.shape, dtype=bool)
            if masks is None
            else np.asarray(masks).astype(bool)
        )
        no_information = ~self.usable & self.available[:, None, None]
        return base | no_information


def valid_norm_factor(norm_factor: np.ndarray) -> np.ndarray:
    """Return a boolean array, True where the normalisation factor is usable.

    Parameters
    ----------
    norm_factor : np.ndarray
        Per-sample normalisation factors, shape ``(n,)``.

    Returns
    -------
    np.ndarray
        ``True`` where the factor is finite and larger than the zero-flux
        sentinel :data:`~wf_psf.data.constants.NORM_FACTOR_SENTINEL`.
    """
    norm_factor = np.asarray(norm_factor, dtype=np.float64)
    return np.isfinite(norm_factor) & (norm_factor > NORM_FACTOR_SENTINEL)


def _broadcast_icovs(icovs: np.ndarray, image_shape: tuple[int, ...]) -> np.ndarray:
    """Broadcast scalar-per-sample icovs to per-pixel maps (float64 copy)."""
    icovs = np.asarray(icovs, dtype=np.float64)
    n = image_shape[0]
    if icovs.shape == (n,):
        icovs = icovs[:, None, None]
    try:
        return np.array(np.broadcast_to(icovs, image_shape), dtype=np.float64)
    except ValueError as exc:
        raise ValueError(
            f"icovs with shape {icovs.shape} cannot be broadcast to the "
            f"source shape {image_shape}."
        ) from exc


def resolve_inverse_variance(
    sources: np.ndarray,
    masks: np.ndarray | None = None,
    icovs: np.ndarray | None = None,
    norm_factor: np.ndarray | None = None,
    icov_units: IcovUnits = "raw",
    fallback: IcovFallback = "none",
) -> ResolvedInverseVariance:
    """Resolve the per-pixel inverse variance of the normalised source images.

    Parameters
    ----------
    sources : np.ndarray
        Normalised source images, shape ``(n, H, W)``.
    masks : np.ndarray, optional
        Dataset masks, ``True``/``1`` = bad pixel, shape ``(n, H, W)``. All
        pixels valid if omitted.
    icovs : np.ndarray, optional
        Inverse variances, shape ``(n, H, W)`` or one value per sample,
        ``(n,)``. If omitted, every sample is unavailable (or uses the
        fallback).
    norm_factor : np.ndarray, optional
        Per-sample normalisation factors, shape ``(n,)``. Required when
        ``icov_units="raw"`` and ``icovs`` is given. When provided, samples
        with an invalid factor are marked ``INVALID_NORM_FACTOR``.
    icov_units : {"raw", "normalised"}, optional
        Units of ``icovs``. ``"raw"`` (default) for the raw stamp, as
        delivered by she_psf_wavediff; ``"normalised"`` for ``sources``.
    fallback : {"none", "mad"}, optional
        What to do for samples whose icov is unavailable. ``"none"``
        (default) leaves them without a noise model (NaN). ``"mad"`` uses a
        uniform inverse variance from the MAD of the stamp background, flagged
        as ``MAD_FALLBACK``.

    Returns
    -------
    ResolvedInverseVariance
        Inverse variances in the units of ``sources``, the usable-pixel map,
        and per-sample provenance.

    Raises
    ------
    ValueError
        If the shapes are inconsistent, the options are unknown, or raw icovs
        are given without ``norm_factor``.
    """
    if icov_units not in ("raw", "normalised"):
        raise ValueError(f"Unknown icov_units '{icov_units}'.")
    if fallback not in ("none", "mad"):
        raise ValueError(f"Unknown fallback '{fallback}'.")

    sources = np.asarray(sources)
    if sources.ndim != 3:
        raise ValueError("sources must have shape (n_samples, height, width).")
    shape = sources.shape
    n = shape[0]

    bad = (
        np.zeros(shape, dtype=bool) if masks is None else np.asarray(masks).astype(bool)
    )
    if bad.shape != shape:
        raise ValueError(f"masks have shape {bad.shape}, sources have shape {shape}.")

    nf_valid = np.ones(n, dtype=bool)
    if norm_factor is not None:
        norm_factor = np.asarray(norm_factor, dtype=np.float64).reshape(-1)
        if norm_factor.shape != (n,):
            raise ValueError(
                f"norm_factor must have one value per sample, got {norm_factor.shape}."
            )
        nf_valid = valid_norm_factor(norm_factor)

    if icovs is None:
        icov = np.full(shape, np.nan)
    else:
        icov = _broadcast_icovs(icovs, shape)
        if icov_units == "raw":
            if norm_factor is None:
                raise ValueError("icov_units='raw' requires norm_factor.")
            # Var(raw / N) = Var(raw) / N**2  =>  icov_norm = icov_raw * N**2
            scale = np.where(nf_valid, norm_factor, np.nan) ** 2
            icov *= scale[:, None, None]

    finite = np.isfinite(icov)
    has_icov = finite.reshape(n, -1).any(axis=1) & nf_valid

    status = np.full(n, IcovStatus.UNAVAILABLE, dtype=np.int8)
    status[has_icov] = IcovStatus.OK
    status[~nf_valid] = IcovStatus.INVALID_NORM_FACTOR

    positive = finite & (icov > 0)
    usable = ~bad & positive & has_icov[:, None, None]
    n_inconsistent = np.where(
        has_icov, np.sum(~bad & ~positive, axis=(1, 2)), 0
    ).astype(np.int64)

    resolved = np.where(usable, icov, 0.0)
    resolved[~has_icov] = np.nan

    if fallback == "mad":
        todo = np.flatnonzero(status == IcovStatus.UNAVAILABLE)
        if todo.size:
            estimator = NoiseEstimator(img_dim=shape[1:])
            with warnings.catch_warnings():
                # Empty background regions give NaN (no fallback) with a warning.
                warnings.simplefilter("ignore", RuntimeWarning)
                sigma = estimator.estimate_noise_batch(
                    images=sources[todo], masks=~bad[todo]
                )
            ok = np.isfinite(sigma) & (sigma > 0)
            for i, s in zip(todo[ok], sigma[ok]):
                usable[i] = ~bad[i]
                resolved[i] = np.where(usable[i], 1.0 / s**2, 0.0)
                status[i] = IcovStatus.MAD_FALLBACK

    if np.any(n_inconsistent):
        logger.info(
            "%d sample(s) have pixels valid in the mask but with icov <= 0 or "
            "non-finite (%d pixels in total); they are excluded.",
            int(np.count_nonzero(n_inconsistent)),
            int(n_inconsistent.sum()),
        )
    counts = {s.name: int(np.sum(status == s)) for s in IcovStatus}
    logger.info("Inverse-variance resolution: %s", counts)

    return ResolvedInverseVariance(
        icovs=resolved, usable=usable, status=status, n_inconsistent=n_inconsistent
    )


def background_variance_ratio(
    sources: np.ndarray,
    resolved: ResolvedInverseVariance,
    exclusion_radius: int | None = None,
) -> np.ndarray:
    """Return a robust per-sample unit check of the inverse variances.

    For each sample, the pixels outside a central disc are standardised as
    ``z = sources * sqrt(icov)`` and their robust variance
    ``(1.4826 * MAD(z))**2`` is returned. It is close to 1 when the icovs are
    inverse variances in the units of ``sources``, and is off by
    ``norm_factor**2`` when the raw/normalised conversion is missing. The PSF
    wings add a little variance, so values slightly above 1 are expected for
    bright sources.

    Parameters
    ----------
    sources : np.ndarray
        Normalised source images, shape ``(n, H, W)``.
    resolved : ResolvedInverseVariance
        Output of :func:`resolve_inverse_variance` for the same sources.
    exclusion_radius : int, optional
        Radius in pixels of the excluded central disc. Defaults to the
        :class:`~wf_psf.utils.noise.NoiseEstimator` window radius.

    Returns
    -------
    np.ndarray
        Ratio per sample, shape ``(n,)``. NaN for samples without a noise
        model or without usable background pixels.
    """
    sources = np.asarray(sources, dtype=np.float64)
    estimator = NoiseEstimator(img_dim=sources.shape[1:], win_rad=exclusion_radius)
    outer = estimator.window[None] & resolved.usable
    ratio = np.full(sources.shape[0], np.nan)
    for i in np.flatnonzero(resolved.available):
        sel = outer[i]
        if sel.sum() < 10:
            continue
        z = sources[i][sel] * np.sqrt(resolved.icovs[i][sel])
        ratio[i] = NoiseEstimator.sigma_mad(z) ** 2
    return ratio


def check_inverse_variance_units(
    sources: np.ndarray,
    resolved: ResolvedInverseVariance,
    tolerance: tuple[float, float] = (0.5, 2.0),
) -> float:
    """Check that the resolved inverse variances are in the units of ``sources``.

    Computes the median over samples of :func:`background_variance_ratio`
    and logs a warning if it falls outside ``tolerance``.

    Parameters
    ----------
    sources : np.ndarray
        Normalised source images, shape ``(n, H, W)``.
    resolved : ResolvedInverseVariance
        Output of :func:`resolve_inverse_variance` for the same sources.
    tolerance : tuple of float, optional
        Accepted range of the median ratio. Default ``(0.5, 2.0)``.

    Returns
    -------
    float
        Median background variance ratio (NaN if no sample has a noise
        model).
    """
    ratio = background_variance_ratio(sources, resolved)
    if not np.any(np.isfinite(ratio)):
        logger.warning("Inverse-variance unit check: no sample with a noise model.")
        return float("nan")
    median = float(np.nanmedian(ratio))
    lo, hi = tolerance
    if not lo <= median <= hi:
        logger.warning(
            "Inverse-variance unit check failed: the median background variance "
            "ratio is %.3g (expected ~1, accepted %s). Check icov_units and "
            "norm_factor.",
            median,
            tolerance,
        )
    else:
        logger.info("Inverse-variance unit check: median ratio %.3f.", median)
    return median
