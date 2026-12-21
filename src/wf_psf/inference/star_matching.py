r"""Flux and tip/tilt matching of WaveDiff PSF models to observed stars.

Before a model stamp is compared with an observed star, the model is matched
to the star by maximum likelihood with the per-pixel inverse variance:

.. math::

    \min_{a,\,\zeta_1,\zeta_2} \sum_j w_j \big(d_j - a\,p_j(\zeta_1, \zeta_2)\big)^2,

where :math:`d` is the normalised stamp, :math:`w` the inverse variance in the
same units, :math:`a` the flux and :math:`\zeta` an offset in microns added to
the model's Zernike tip/tilt (indices 1 and 2). The least squares are in
:mod:`wf_psf.inference.variable_projection`; this module renders the model and
drives the fit.

Two modes are available (:class:`MatchingConfig`):

``exact`` (default)
    Every iteration renders the full WaveDiff model.
``fast``
    Tip/tilt translates the PSF, so the first iterations shift a polychromatic
    PSF computed once on the oversampled grid (Fourier shift, then ``Q x Q``
    pooling), re-anchored ``anchors`` times. Exact iterations (at most
    ``polish_max_iter``) then converge to the exact-mode optimum.

The exact Jacobian ``d psf / d zeta`` is by default a central finite
difference (four renders), which works with any change to the model.
``jacobian: analytic`` uses instead a hand-written forward-mode derivative of
the polychromatic PSF layer (:func:`_make_jvp_function`), three FFTs per
wavelength and about 2.5 times faster in exact mode on a CPU; it mirrors the
layer, so it must follow any change to it.

The fit weights and flux can follow a training loss instead (``weights:
uniform``, ``flux: fixed | renormalised``), e.g. to refine the centroids
between training cycles; the returned flux, stamps and chi-square are then the
inverse-variance values at the fitted tip/tilt.

The returned stamps are always full-model renders. The model is used through
its public attributes (:data:`_MODEL_HOOKS`); with ``interpolation_type: None``
the physical layer looks positions up exactly, so the positions must be those
the model was built with.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, fields
import logging
import time
from typing import Any, Callable

import numpy as np
from scipy import stats
import tensorflow as tf

from wf_psf.data.centroids import compute_centroid_correction
from wf_psf.data.data_zernike_utils import ZernikeDataset
from wf_psf.data.inverse_variance import IcovStatus, resolve_inverse_variance
from wf_psf.data.schemas import DatasetMode
from wf_psf.data.tensorflow_converter import TensorFlowDatasetConverter
from wf_psf.inference.variable_projection import (
    LMResult,
    fisher_errors,
    levenberg_marquardt,
    profile_flux,
)
from wf_psf.psf_models.tf_modules.tf_layers import TFBatchPolychromaticPSF
from wf_psf.psf_models.tf_modules.tf_modules import TFBuildPhase
from wf_psf.psf_models.zernike_projection import TIP_TILT_INDICES

logger = logging.getLogger(__name__)

#: Number of fitted parameters per star: flux and two tip/tilt offsets.
N_FIT_PARAMS = 3
#: Relative precision of a chi-square computed from float32 renders (about
#: 6e-8 relative). It floors the stopping tolerance, otherwise a poorly fitting
#: star (chi2 ~ 2e4) can never meet an absolute tolerance of 1e-3.
CHI2_FLOAT32_FLOOR = 2.0 * float(np.finfo(np.float32).eps)

_MODEL_HOOKS = (
    "predict_opd",
    "zernike_maps",
    "tf_batch_poly_PSF",
    "obscurations",
    "output_Q",
    "output_dim",
)


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MatchingConfig:
    """Configuration of the star matcher (``matching:`` block).

    Attributes
    ----------
    method : {"exact", "fast"}
        Optimisation mode, see the module documentation. Default ``"exact"``.
    anchors : int
        Fast mode: number of oversampled PSF evaluations (re-linearisations).
    polish_max_iter : int
        Fast mode: maximum number of exact iterations after the fast stage.
        ``0`` keeps the fast solution (quick looks).
    polish_tol_chi2 : float
        Fast mode: stopping tolerance of the exact iterations.
    max_iter : int
        Maximum number of iterations of the exact mode and of each fast-mode
        anchor.
    tol_chi2 : float
        Stopping tolerance of the exact mode and of the fast-mode anchors: the
        chi-square decrease predicted by a Gauss-Newton step. ``t`` means about
        ``sqrt(t)`` Fisher standard deviations from the optimum. Floored at
        ``CHI2_FLOAT32_FLOOR * chi2``.
    jacobian : {"finite_difference", "analytic"}
        Exact Jacobian ``d psf / d zeta``: central finite differences
        (default), or the hand-written forward-mode derivative of the PSF
        layer. With ``analytic``, models whose PSF layer is not a
        ``TFBatchPolychromaticPSF`` fall back to finite differences.
    fd_step : float
        Central finite-difference step in microns, for ``jacobian:
        finite_difference``. Keep it small compared with the PSF core: at
        0.03 um (0.2 px) the shift matrix comes out 3 % low.
    lambda_init : float
        Initial Levenberg-Marquardt damping.
    batch_size : int
        Number of stars rendered together; bounds the memory.
    init : {"auto", "zero", "moments"}
        Starting tip/tilt offset: ``"zero"`` if the model already holds each
        star's moment-based tip/tilt, ``"moments"`` otherwise; ``"auto"``
        decides from the model.
    compute_errors : bool
        Compute Fisher (Gauss-Newton) 1-sigma errors of the fitted parameters.
    shift_matrix : list of list of float, optional
        Fast mode: 2x2 matrix mapping a tip/tilt offset (microns) to a pixel
        shift (row, col). Estimated from the model if omitted.
    weights : {"inverse_variance", "uniform"}
        Fit weights. ``inverse_variance`` (default): the per-pixel inverse
        variance (maximum likelihood). ``uniform``: one weight per star on
        every unmasked pixel, as in the masked training losses; its value, the
        star's median positive inverse variance, only sets the scale of
        ``tol_chi2``.
    flux : {"fitted", "fixed", "renormalised"}
        Flux of the fit. ``fitted`` (default): closed-form least squares at
        each tip/tilt. ``fixed``: the unit-flux model. ``renormalised``: the
        model divided by its sum over the fitted pixels (positive weight).
        With any setting other than ``inverse_variance`` and ``fitted``, the
        tip/tilt comes from that fit; the flux, stamps and chi-square
        returned are the inverse-variance values at that tip/tilt, and no
        Fisher errors are computed.
    """

    method: str = "exact"
    anchors: int = 2
    polish_max_iter: int = 3
    polish_tol_chi2: float = 1e-3
    max_iter: int = 25
    tol_chi2: float = 1e-3
    jacobian: str = "finite_difference"
    fd_step: float = 1e-3
    lambda_init: float = 1e-3
    batch_size: int = 8
    init: str = "auto"
    compute_errors: bool = True
    shift_matrix: tuple | None = None
    weights: str = "inverse_variance"
    flux: str = "fitted"

    def __post_init__(self):
        """Validate the configuration values."""
        if self.method not in ("fast", "exact"):
            raise ValueError(f"Unknown matching method '{self.method}'.")
        if self.weights not in ("inverse_variance", "uniform"):
            raise ValueError(f"Unknown matching weights '{self.weights}'.")
        if self.flux not in ("fitted", "fixed", "renormalised"):
            raise ValueError(f"Unknown matching flux '{self.flux}'.")
        if self.init not in ("auto", "zero", "moments"):
            raise ValueError(f"Unknown matching init '{self.init}'.")
        if self.jacobian not in ("analytic", "finite_difference"):
            raise ValueError(f"Unknown matching jacobian '{self.jacobian}'.")
        for name in ("anchors", "batch_size", "max_iter"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"'{name}' must be >= 1.")
        if int(self.polish_max_iter) < 0:
            raise ValueError("'polish_max_iter' must be >= 0.")
        for name in ("polish_tol_chi2", "tol_chi2", "fd_step"):
            if not float(getattr(self, name)) > 0:
                raise ValueError(f"'{name}' must be > 0.")
        if self.shift_matrix is not None:
            matrix = np.asarray(self.shift_matrix, dtype=float)
            if matrix.shape != (2, 2):
                raise ValueError("'shift_matrix' must be a 2x2 matrix.")
            object.__setattr__(self, "shift_matrix", tuple(map(tuple, matrix)))

    @property
    def maximum_likelihood(self) -> bool:
        """True for the inverse-variance fit with a fitted flux (the default)."""
        return self.weights == "inverse_variance" and self.flux == "fitted"

    @classmethod
    def from_mapping(cls, mapping: Any = None) -> MatchingConfig:
        """Build a configuration from a dict, a namespace or ``None``.

        Parameters
        ----------
        mapping : MatchingConfig, dict, RecursiveNamespace or None
            Configuration values; missing keys take their default.

        Returns
        -------
        MatchingConfig
            The configuration.

        Raises
        ------
        ValueError
            If ``mapping`` contains unknown keys.
        """
        if mapping is None:
            return cls()
        if isinstance(mapping, cls):
            return mapping
        values = dict(mapping) if isinstance(mapping, dict) else dict(vars(mapping))
        unknown = sorted(set(values) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"Unknown matching configuration keys: {unknown}.")
        return cls(**values)


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #
def _make_render_function(psf_model, oversampled: bool = False) -> Callable:
    """Compile ``(opd0, packed_seds, zeta) -> psf``, adding ``zeta`` to the tip/tilt.

    With ``oversampled=True`` the PSF is rendered at ``Q = 1`` on the
    ``Q x output_dim`` grid; sum-pooling it by ``Q x Q`` reproduces the
    standard output (same per-wavelength normalisation).
    """
    if oversampled:
        layer = TFBatchPolychromaticPSF(
            obscurations=psf_model.obscurations,
            output_Q=1,
            output_dim=int(psf_model.output_dim) * int(psf_model.output_Q),
        )
    else:
        layer = psf_model.tf_batch_poly_PSF
    zmaps = tf.stack([psf_model.zernike_maps[k] for k in TIP_TILT_INDICES])

    @tf.function(reduce_retracing=True)
    def render(opd0, packed, zeta):
        return layer([opd0 + tf.einsum("bk,kij->bij", zeta, zmaps), packed])

    return render


def _make_jvp_function(psf_model) -> Callable:
    r"""Compile ``(opd0, packed_seds, zeta) -> [psf, d psf / d zeta]`` (analytic JVP).

    Hand-written forward-mode derivative of the polychromatic PSF layer
    (:class:`TFBatchPolychromaticPSF`) with respect to the tip/tilt offsets.
    For one wavelength, the pupil field is :math:`U = O\,e^{ikW}` (OPD
    :math:`W`, obscurations :math:`O`, :math:`k = 2\pi/\lambda`), the
    monochromatic stamp is :math:`p = C/S` with
    :math:`C = \mathcal{P}\,|\mathcal{F}U|^2` (:math:`\mathcal{F}` the padded
    FFT, :math:`\mathcal{P}` the centred crop and :math:`Q \times Q` average
    pooling) and :math:`S = \sum C`. With :math:`\partial_j U = ik Z_j U`:

    .. math::

        \partial_j C = \mathcal{P}\,2\,\mathrm{Re}\big[\overline{\mathcal{F}U}\,
        \mathcal{F}(ik Z_j U)\big], \qquad
        \partial_j p = \big(\partial_j C - p \textstyle\sum \partial_j C\big)/S,

    and the polychromatic stamp sums the SED-weighted monochromatic stamps.
    Each wavelength costs three FFTs (field and two derivatives) for the whole
    batch, against four renders for central differences. Only the
    ``output_Q * output_dim`` central frequencies are kept after the FFT
    (equivalent to the layer's ``fftshift`` and crop), so intensities are only
    formed on the stamp. The phase, obscurations and padding come from the
    model's own :class:`TFBuildPhase`.

    The stars of one call must share the wavelength bins (``phase_N`` and
    ``lambda_obs`` of the packed SEDs), as SEDs on a common wavelength grid do;
    :class:`ZernikeOffsetRenderer` checks this.

    Parameters
    ----------
    psf_model : tf.keras.Model
        Model whose ``tf_batch_poly_PSF`` is a :class:`TFBatchPolychromaticPSF`.

    Returns
    -------
    callable
        Compiled function returning a float64 tensor of shape
        ``(n, 3, output_dim, output_dim)``: the unit-flux stamps, then the
        derivatives with respect to ``zeta_1`` and ``zeta_2`` (per micron).

    Raises
    ------
    TypeError
        If the model's PSF layer is of another type (its forward model may
        differ from the one differentiated here).
    """
    layer = psf_model.tf_batch_poly_PSF
    if type(layer) is not TFBatchPolychromaticPSF:
        raise TypeError(
            f"The analytic Jacobian supports TFBatchPolychromaticPSF layers, not "
            f"{type(layer).__name__}."
        )
    q, dim = int(layer.output_Q), int(layer.output_dim)
    crop = q * dim
    obscurations = layer.obscurations
    zmaps = tf.stack([psf_model.zernike_maps[k] for k in TIP_TILT_INDICES])
    zmaps_complex = tf.cast(zmaps, tf.complex64)[None]

    def one_wavelength(opd, elems):
        # elems: (n, 3) packed (phase_N, lambda_obs, SED weight) of one bin.
        build = TFBuildPhase(elems[0, 0], elems[0, 1], obscurations)
        field = build.apply_obscurations(build.opd_to_phase(opd))  # (n, P, P)
        ik = tf.complex(0.0, 2.0 * np.pi / elems[0, 1])
        fields = tf.concat([field[:, None], ik * zmaps_complex * field[:, None]], 1)
        n, pupil = tf.shape(fields)[0], tf.shape(fields)[2]
        spectrum = tf.signal.fft2d(
            build.zero_padding_diffraction(tf.reshape(fields, [-1, pupil, pupil]))
        )
        # fftshift then centred crop == these frequencies of the unshifted FFT.
        freq = tf.math.floormod(tf.range(crop) - crop // 2, tf.shape(spectrum)[1])
        spectrum = tf.gather(tf.gather(spectrum, freq, axis=1), freq, axis=2)
        spectrum = tf.reshape(spectrum, [n, 3, crop, crop])
        e_re = tf.cast(tf.math.real(spectrum[:, :1]), tf.float64)
        e_im = tf.cast(tf.math.imag(spectrum[:, :1]), tf.float64)
        de_re = tf.cast(tf.math.real(spectrum[:, 1:]), tf.float64)
        de_im = tf.cast(tf.math.imag(spectrum[:, 1:]), tf.float64)
        intensity = tf.concat(
            [e_re**2 + e_im**2, 2.0 * (e_re * de_re + e_im * de_im)], axis=1
        )
        pooled = tf.reduce_mean(
            tf.reshape(intensity, [n, 3, dim, q, dim, q]), axis=[3, 5]
        )
        total = tf.reduce_sum(pooled[:, :1], axis=[2, 3], keepdims=True)
        psf = pooled[:, :1] / total
        dpsf = (
            pooled[:, 1:]
            - psf * tf.reduce_sum(pooled[:, 1:], axis=[2, 3], keepdims=True)
        ) / total
        sed = tf.cast(elems[:, 2], tf.float64)[:, None, None, None]
        return sed * tf.concat([psf, dpsf], axis=1)

    @tf.function(reduce_retracing=True)
    def jvp(opd0, packed, zeta):
        opd = opd0 + tf.einsum("bk,kij->bij", zeta, zmaps)
        per_wavelength = tf.map_fn(  # one bin at a time bounds the memory
            lambda elems: one_wavelength(opd, elems),
            tf.transpose(packed, [1, 0, 2]),
            fn_output_signature=tf.float64,
            parallel_iterations=1,
        )
        return tf.reduce_sum(per_wavelength, axis=0)

    return jvp


class ZernikeOffsetRenderer:
    """Full WaveDiff forward model with a tip/tilt offset (exact renders).

    The OPD of each star is computed once with ``psf_model.predict_opd``; an
    offset ``zeta`` adds ``zeta_1 Z_1 + zeta_2 Z_2`` to it before the
    polychromatic PSF layer.

    Parameters
    ----------
    psf_model : tf.keras.Model
        Trained WaveDiff model exposing the matching hooks.
    positions : tf.Tensor
        Star positions, shape ``(n, 2)``, float32.
    packed_seds : tf.Tensor
        Packed SEDs, as produced by the dataset converter.
    fd_step : float
        Finite-difference step in microns (when ``jvp_fn`` is None).
    render_fn, oversampled_fn : callable, optional
        Compiled render functions, shared across batches to avoid retracing.
        Compiled here if omitted.
    jvp_fn : callable, optional
        Compiled analytic JVP (:func:`_make_jvp_function`). The Jacobian is
        taken by finite differences if omitted.
    """

    def __init__(
        self,
        psf_model,
        positions,
        packed_seds,
        fd_step: float = 1e-3,
        render_fn: Callable | None = None,
        oversampled_fn: Callable | None = None,
        jvp_fn: Callable | None = None,
    ):
        self._opd0 = psf_model.predict_opd(positions)
        self._packed = packed_seds
        self.fd_step = float(fd_step)
        self.output_Q = int(psf_model.output_Q)
        self.output_dim = int(psf_model.output_dim)
        if render_fn is None:
            render_fn = _make_render_function(psf_model)
        if oversampled_fn is None:
            oversampled_fn = _make_render_function(psf_model, oversampled=True)
        self._render_fn = render_fn
        self._oversampled_fn = oversampled_fn
        self._jvp_fn = jvp_fn
        # The batched JVP needs the same wavelength bins for all stars.
        bins = np.asarray(packed_seds)[:, :, :2]
        self._shared_bins = bool(np.all(bins == bins[:1]))

    def subset(self, idx: np.ndarray) -> ZernikeOffsetRenderer:
        """Return a renderer for the stars ``idx`` only (shares the compiled functions)."""
        new = copy.copy(self)
        new._opd0 = tf.gather(self._opd0, idx)
        new._packed = tf.gather(self._packed, idx)
        return new

    def _run(self, fn, zeta, idx):
        out = fn(
            tf.gather(self._opd0, idx),
            tf.gather(self._packed, idx),
            tf.constant(zeta, dtype=tf.float32),
        )
        return out.numpy().astype(np.float64)

    def render(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return the unit-flux stamps of the stars ``idx`` at ``zeta``."""
        return self._run(self._render_fn, zeta, idx)

    def render_oversampled(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return the unit-sum PSFs of the stars ``idx`` on the oversampled grid."""
        return self._run(self._oversampled_fn, zeta, idx)

    def jacobian(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return ``d psf / d zeta`` of the stars ``idx``, shape ``(n, 2, H, W)``.

        Analytic with a ``jvp_fn`` (one call for the batch, or one per star if
        the stars do not share the wavelength bins), central finite
        differences otherwise.
        """
        if self._jvp_fn is None:
            return self.finite_difference_jacobian(zeta, idx)
        if self._shared_bins:
            return self._run(self._jvp_fn, zeta, idx)[:, 1:]
        return np.concatenate(
            [
                self._run(self._jvp_fn, zeta[i : i + 1], idx[i : i + 1])[:, 1:]
                for i in range(len(idx))
            ]
        )

    def finite_difference_jacobian(
        self, zeta: np.ndarray, idx: np.ndarray
    ) -> np.ndarray:
        """Return ``d psf / d zeta`` by central finite differences (4 renders)."""
        out = np.empty((len(idx), 2, self.output_dim, self.output_dim))
        for k in range(2):
            step = np.zeros_like(zeta)
            step[:, k] = self.fd_step
            out[:, k] = (
                self.render(zeta + step, idx) - self.render(zeta - step, idx)
            ) / (2.0 * self.fd_step)
        return out


class FourierShiftRenderer:
    """Fast-mode surrogate: Fourier translation of an oversampled PSF.

    ``render(zeta)`` shifts the oversampled PSF computed at ``zeta0`` by
    ``s = M (zeta - zeta0)`` output pixels (row, col) and sum-pools it by
    ``Q x Q``. Its Jacobian is analytic.

    Parameters
    ----------
    psf_os : np.ndarray
        Oversampled unit-sum PSFs at ``zeta0``, shape ``(n, Q D, Q D)``.
    zeta0 : np.ndarray
        Anchor offsets, shape ``(n, 2)``.
    shift_matrix : np.ndarray
        2x2 matrix ``M``, output pixels per micron.
    q : int
        Oversampling factor.
    """

    def __init__(self, psf_os, zeta0, shift_matrix, q: int):
        self.q = int(q)
        self.zeta0 = np.asarray(zeta0, dtype=np.float64)
        self.matrix = np.asarray(shift_matrix, dtype=np.float64)
        self._fft = np.fft.fft2(psf_os)
        n_r, n_c = psf_os.shape[1:]
        self._kr = np.fft.fftfreq(n_r)[:, None]
        self._kc = np.fft.fftfreq(n_c)[None, :]

    def _pool(self, img):
        b, h, w = img.shape
        q = self.q
        return img.reshape(b, h // q, q, w // q, q).sum(axis=(2, 4))

    def _shifted_spectrum(self, zeta, idx):
        s = (np.asarray(zeta) - self.zeta0[idx]) @ self.matrix.T * self.q
        phase = (
            -2j
            * np.pi
            * (self._kr * s[:, 0, None, None] + self._kc * s[:, 1, None, None])
        )
        return self._fft[idx] * np.exp(phase)

    def render(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return the surrogate unit-flux stamps of the stars ``idx`` at ``zeta``."""
        return self._pool(np.fft.ifft2(self._shifted_spectrum(zeta, idx)).real)

    def shift_jacobian(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return ``d psf / d s`` (output-pixel shift), shape ``(n, 2, D, D)``."""
        spec = self._shifted_spectrum(zeta, idx)
        return np.stack(
            [
                self._pool(np.fft.ifft2(spec * (-2j * np.pi * self.q * k)).real)
                for k in (self._kr, self._kc)
            ],
            axis=1,
        )

    def jacobian(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return ``d psf / d zeta``, shape ``(n, 2, D, D)``."""
        return np.einsum("bshw,sk->bkhw", self.shift_jacobian(zeta, idx), self.matrix)


class RenormalisedRenderer:
    """Model divided by its sum over given pixels (``flux: renormalised``).

    Wraps any renderer (exact or fast-mode surrogate): ``render`` returns
    ``p / sum_v p`` and ``jacobian`` its derivative
    ``dp / s - p (sum_v dp) / s**2``, with ``s = sum_v p`` over the pixels
    ``v`` of each star.

    Parameters
    ----------
    renderer : object
        Renderer with ``render(zeta, idx)`` and ``jacobian(zeta, idx)``.
    pixels : np.ndarray
        Pixels of the sum, shape ``(n, H, W)``, aligned with the renderer's
        stars (boolean or weights).
    """

    def __init__(self, renderer, pixels):
        self.renderer = renderer
        self.pixels = np.asarray(pixels, dtype=np.float64)

    def render(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return the renormalised stamps of the stars ``idx`` at ``zeta``."""
        p = self.renderer.render(zeta, idx)
        total = np.sum(self.pixels[idx] * p, axis=(1, 2))
        return p / total[:, None, None]

    def jacobian(self, zeta: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Return ``d (p / s) / d zeta``, shape ``(n, 2, H, W)``."""
        p = self.renderer.render(zeta, idx)
        dp = self.renderer.jacobian(zeta, idx)
        v = self.pixels[idx]
        total = np.sum(v * p, axis=(1, 2))
        dtotal = np.einsum("bkhw,bhw->bk", dp, v)
        return (
            dp / total[:, None, None, None]
            - p[:, None] * (dtotal / total[:, None] ** 2)[:, :, None, None]
        )


def estimate_shift_matrix(
    renderer, psf_os: np.ndarray, zeta0: np.ndarray
) -> np.ndarray:
    """Estimate the map from tip/tilt offsets (microns) to pixel shifts.

    For each star, the exact derivative ``d p / d zeta`` (``renderer.jacobian``)
    is projected by least squares on the translation derivatives ``d p / d s``
    of its oversampled PSF; the median over the stars is returned.

    Parameters
    ----------
    renderer : ZernikeOffsetRenderer
        Exact renderer of the stars.
    psf_os : np.ndarray
        Their oversampled PSFs at ``zeta0``.
    zeta0 : np.ndarray
        Their offsets, shape ``(n, 2)``.

    Returns
    -------
    np.ndarray
        2x2 matrix ``M``: rows are the (row, col) pixel shift, columns the
        tip/tilt index.
    """
    idx = np.arange(len(zeta0))
    exact = renderer.jacobian(zeta0, idx)
    g = FourierShiftRenderer(
        psf_os, zeta0, np.eye(2), renderer.output_Q
    ).shift_jacobian(zeta0, idx)
    gtg = np.einsum("bshw,bthw->bst", g, g)
    gte = np.einsum("bshw,bkhw->bsk", g, exact)
    return np.median(np.linalg.solve(gtg, gte), axis=0)


# --------------------------------------------------------------------------- #
# Matcher
# --------------------------------------------------------------------------- #
@dataclass
class MatchingResult:
    """Matched model stamps and fit results, aligned with the input stars.

    Attributes
    ----------
    stamps : np.ndarray
        Matched model ``flux * p(zeta)`` in the units of the input sources,
        shape ``(n, H, W)``; full-model renders in every mode.
    flux : np.ndarray
        Fitted flux ``a`` (about 1 for normalised stamps). NaN if not fitted.
        With fit weights or flux other than the default (inverse variance,
        fitted flux), the inverse-variance least-squares flux at ``zeta``.
    zeta : np.ndarray
        Fitted tip/tilt offsets in microns, relative to the model's own
        tip/tilt, shape ``(n, 2)``.
    zeta_init : np.ndarray
        Starting offsets, shape ``(n, 2)``.
    chi2 : np.ndarray
        ``sum icov (d - stamps)**2`` over the usable pixels; NaN without a
        noise model.
    n_valid : np.ndarray
        Usable pixels (valid mask, finite positive icov).
    dof : np.ndarray
        ``n_valid - 3`` (float); NaN without a noise model or if
        ``n_valid <= 3``.
    reduced_chi2, p_value : np.ndarray
        ``chi2 / dof`` and ``P(chi2_dof > chi2)``; NaN where ``dof`` is.
    sigma : np.ndarray
        Fisher 1-sigma errors of (flux, zeta_1, zeta_2), shape ``(n, 3)``.
    n_iter : np.ndarray
        Levenberg-Marquardt iterations (all stages).
    converged : np.ndarray
        The final stage met its stopping rule.
    fitted : np.ndarray
        False for stars without any weighted pixel; their stamp is the
        unit-flux model at ``zeta_init``.
    noise_model : np.ndarray
        True where the input provided an inverse variance; the chi-square
        statistics are only defined there. Stars without one are fitted with
        a uniform MAD-based weight.
    method : str
        Matching mode used.
    shift_matrix : np.ndarray or None
        Fast mode: tip/tilt to pixel-shift matrix used (pixels per micron).
    """

    stamps: np.ndarray
    flux: np.ndarray
    zeta: np.ndarray
    zeta_init: np.ndarray
    chi2: np.ndarray
    n_valid: np.ndarray
    dof: np.ndarray
    reduced_chi2: np.ndarray
    p_value: np.ndarray
    sigma: np.ndarray
    n_iter: np.ndarray
    converged: np.ndarray
    fitted: np.ndarray
    noise_model: np.ndarray
    method: str
    shift_matrix: np.ndarray | None = None

    def __len__(self) -> int:
        """Return the number of stars."""
        return int(self.stamps.shape[0])

    def to_dict(self) -> dict[str, Any]:
        """Return the result as a dictionary of arrays (e.g. for ``np.savez``)."""
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        if out["shift_matrix"] is None:
            out.pop("shift_matrix")
        return out

    def star_centres(self) -> np.ndarray:
        """Return the centre of each star in its stamp, in stamp pixels.

        The centroid of the matched model: its first moment over the whole
        stamp (the flux cancels). The stamp is the noise-free model, so masked
        pixels do not bias it, unlike a centroid of the data. Unfitted stars
        get the centroid of their unit-flux model at ``zeta_init``.

        Returns
        -------
        np.ndarray
            Shape ``(n, 2)``: ``(x, y)`` = (column, row), 0-based, integer
            values at pixel centres (the convention of the ``pixel_mask``
            metric's ``centroid`` aperture, read from
            ``QualityControlDataset.star_centres``). NaN for a stamp
            without net flux.
        """
        stamps = np.asarray(self.stamps, dtype=np.float64)
        ny, nx = stamps.shape[-2:]
        total = stamps.sum(axis=(1, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            x = stamps.sum(axis=1) @ np.arange(nx) / total
            y = stamps.sum(axis=2) @ np.arange(ny) / total
        centres = np.stack([x, y], axis=-1)
        centres[~np.isfinite(total) | (total == 0)] = np.nan
        return centres


def _model_has_tip_tilt(psf_model, model_params) -> bool:
    """Return True if the model already holds each star's moment-based tip/tilt.

    Same rule as :func:`~wf_psf.data.data_zernike_utils.assemble_zernike_contributions`:
    the correction is applied when ``correct_centroids`` is set and the model
    was built with source stamps.
    """
    params = getattr(psf_model, "model_params", model_params)
    data = getattr(psf_model, "data", None)
    return (
        bool(getattr(params, "correct_centroids", False))
        and data is not None
        and ZernikeDataset(data).centroid_inputs is not None
    )


def _chi2_statistics(chi2: np.ndarray, n_valid: np.ndarray):
    """Return degrees of freedom, reduced chi-square and p-value per star.

    All three are NaN where the chi-square is undefined (no noise model) or the
    fit leaves no degree of freedom (``n_valid <= 3``), so that a threshold
    policy on any of them rejects the star.
    """
    ok = np.isfinite(chi2) & (n_valid > N_FIT_PARAMS)
    dof = np.where(ok, n_valid - N_FIT_PARAMS, np.nan)
    reduced = np.full(chi2.shape, np.nan)
    p_value = np.full(chi2.shape, np.nan)
    reduced[ok] = chi2[ok] / dof[ok]
    p_value[ok] = stats.chi2.sf(chi2[ok], dof[ok])
    return dof, reduced, p_value


class StarMatcher:
    """Match a trained WaveDiff model to observed stars in flux and tip/tilt.

    Parameters
    ----------
    psf_model : tf.keras.Model
        Trained model exposing the matching hooks (e.g. ``physical_poly``).
    model_params : RecursiveNamespace, optional
        Model parameters (SED binning, centroiding settings). Defaults to
        ``psf_model.model_params``.
    config : MatchingConfig, dict or RecursiveNamespace, optional
        Matching configuration; defaults to :class:`MatchingConfig`.
    simPSF : PSFSimulator, optional
        Simulator used to pack the SEDs; built from ``model_params`` if
        omitted.

    Attributes
    ----------
    shift_matrix : np.ndarray or None
        Fast mode: tip/tilt to pixel-shift matrix. Taken from the
        configuration, or estimated on the first fitted batch and then reused
        for all later batches and calls of this matcher.
    """

    def __init__(self, psf_model, model_params=None, config=None, simPSF=None):
        missing = [name for name in _MODEL_HOOKS if not hasattr(psf_model, name)]
        if missing:
            raise TypeError(
                f"The PSF model {type(psf_model).__name__} lacks the attributes "
                f"{missing} required for matching."
            )
        self.psf_model = psf_model
        self.model_params = (
            model_params
            if model_params is not None
            else getattr(psf_model, "model_params", None)
        )
        if self.model_params is None:
            raise ValueError("model_params is required (not found on the model).")
        self.config = MatchingConfig.from_mapping(config)
        self._simPSF = simPSF
        self.shift_matrix = (
            None
            if self.config.shift_matrix is None
            else np.asarray(self.config.shift_matrix, dtype=np.float64)
        )
        self._render_fn = _make_render_function(psf_model)
        self._oversampled_fn = _make_render_function(psf_model, oversampled=True)
        self._jvp_fn = None
        if self.config.jacobian == "analytic":
            try:
                self._jvp_fn = _make_jvp_function(psf_model)
            except TypeError as err:
                logger.warning("%s Using finite differences.", err)

    @property
    def simPSF(self):
        """PSF simulator used to pack the SEDs."""
        if self._simPSF is None:
            from wf_psf.psf_models import psf_models

            self._simPSF = psf_models.simPSF(self.model_params)
        return self._simPSF

    def _renderer(self, positions, seds) -> ZernikeOffsetRenderer:
        """Return the exact renderer of a batch of stars."""
        converted = TensorFlowDatasetConverter().convert_dataset(
            {"positions": np.asarray(positions, dtype=np.float32), "seds": seds},
            self.simPSF,
            self.model_params.n_bins_lambda,
            mode=DatasetMode.INFERENCE,
        )
        return ZernikeOffsetRenderer(
            self.psf_model,
            converted["positions"],
            converted["seds"],
            fd_step=self.config.fd_step,
            render_fn=self._render_fn,
            oversampled_fn=self._oversampled_fn,
            jvp_fn=self._jvp_fn,
        )

    def initial_offsets(self, sources: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Return the starting tip/tilt offsets according to ``config.init``.

        Parameters
        ----------
        sources : np.ndarray
            Normalised stamps, shape ``(n, H, W)``.
        masks : np.ndarray
            Boolean masks, ``True`` = bad pixel.

        Returns
        -------
        np.ndarray
            Offsets in microns, shape ``(n, 2)``.
        """
        init = self.config.init
        if init == "auto":
            has_tip_tilt = _model_has_tip_tilt(self.psf_model, self.model_params)
            init = "zero" if has_tip_tilt else "moments"
            logger.info("Matching initialisation: %s.", init)
        if init == "zero":
            return np.zeros((len(sources), 2))
        zk = compute_centroid_correction(
            self.model_params,
            {"stamps": np.asarray(sources), "masks": np.asarray(masks)},
            batch_size=self.config.batch_size,
        )
        return np.asarray(zk, dtype=np.float64)[:, list(TIP_TILT_INDICES)]

    @staticmethod
    def _fit_weights(sources, masks, icovs):
        """Return fit weights, usable-pixel map and noise-model flag per star.

        The inverse variances are resolved by
        :func:`~wf_psf.data.inverse_variance.resolve_inverse_variance` (already
        in the units of ``sources``). Stars without one get its uniform MAD
        weight (``fallback="mad"``) for the fit only: they have no noise model
        and no chi-square statistics.
        """
        resolved = resolve_inverse_variance(
            sources, masks, icovs, icov_units="normalised", fallback="mad"
        )
        usable = resolved.usable & (resolved.status == IcovStatus.OK)[:, None, None]
        noise_model = usable.any(axis=(1, 2))
        n_fallback = int(np.sum(resolved.status == IcovStatus.MAD_FALLBACK))
        if n_fallback:
            logger.warning(
                "%d star(s) have no inverse variance: fitted with a uniform "
                "MAD-based weight; their chi-square statistics are NaN.",
                n_fallback,
            )
        return np.nan_to_num(resolved.icovs, nan=0.0), usable, noise_model

    @staticmethod
    def _uniform_weights(weights: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """Return one weight per star on every unmasked pixel (``weights: uniform``).

        The value is the star's median positive inverse variance (zero if it
        has none, so that the star is not fitted). It does not change the
        optimum, only the scale of the stopping tolerance.
        """
        level = np.array(
            [np.median(w[w > 0]) if np.any(w > 0) else 0.0 for w in weights]
        )
        return np.where(masks, 0.0, level[:, None, None])

    def _surrogate(self, renderer, zeta) -> FourierShiftRenderer:
        """Return the fast-mode surrogate anchored at ``zeta`` (one oversampled render)."""
        psf_os = renderer.render_oversampled(zeta, np.arange(len(zeta)))
        if self.shift_matrix is None:
            self.shift_matrix = estimate_shift_matrix(renderer, psf_os, zeta)
            logger.info(
                "Estimated tip/tilt shift matrix [px/um]: %s",
                np.round(self.shift_matrix, 4).tolist(),
            )
        return FourierShiftRenderer(psf_os, zeta, self.shift_matrix, renderer.output_Q)

    def _fit(self, renderer, d, w, zeta0) -> tuple[LMResult, np.ndarray]:
        """Fit every star of ``renderer``; return the fit and the Fisher errors."""
        cfg = self.config
        errors = cfg.compute_errors and cfg.maximum_likelihood

        def lm(model, zeta, max_iter, tol):
            if cfg.flux == "renormalised":
                model = RenormalisedRenderer(model, w > 0)
            return levenberg_marquardt(
                d, w, zeta, model.render, model.jacobian,
                max_iter=max_iter, tol_chi2=tol, rtol_chi2=CHI2_FLOAT32_FLOOR,
                lambda_init=cfg.lambda_init, update_jacobian=errors,
                fit_flux=cfg.flux == "fitted",
            )  # fmt: skip

        # Exact mode is the fast schedule without surrogate stages.
        zeta, n_iter, surrogate = zeta0, 0, None
        if cfg.method == "fast":
            for _ in range(cfg.anchors):
                surrogate = lm(
                    self._surrogate(renderer, zeta), zeta, cfg.max_iter, cfg.tol_chi2
                )
                zeta, n_iter = surrogate.zeta, n_iter + surrogate.n_iter
            max_iter, tol = cfg.polish_max_iter, cfg.polish_tol_chi2
        else:
            max_iter, tol = cfg.max_iter, cfg.tol_chi2

        res = lm(renderer, zeta, max_iter, tol)  # max_iter = 0: exact render only
        res.n_iter += n_iter
        if max_iter == 0:
            res.converged = surrogate.converged
        sigma = (
            fisher_errors(w, res.flux, res.psf, res.jacobian)
            if errors
            else np.full((len(d), N_FIT_PARAMS), np.nan)
        )
        return res, sigma

    def match(
        self,
        sources: np.ndarray,
        positions: np.ndarray,
        seds: np.ndarray,
        icovs: np.ndarray | None = None,
        masks: np.ndarray | None = None,
        zeta_init: np.ndarray | None = None,
    ) -> MatchingResult:
        """Match the model to every star.

        Parameters
        ----------
        sources : np.ndarray
            Normalised stamps, shape ``(n, H, W)``; ``H = W = output_dim``.
        positions : np.ndarray
            Positions, shape ``(n, 2)``, exactly as used to build the model.
        seds : np.ndarray
            Raw SEDs, shape ``(n, n_lambda, 2)``.
        icovs : np.ndarray, optional
            Inverse variances **in the units of** ``sources`` (e.g. resolved by
            :func:`~wf_psf.data.inverse_variance.resolve_inverse_variance`).
            ``0`` excludes a pixel; NaN everywhere means no noise model.
        masks : np.ndarray, optional
            Boolean masks, ``True`` = bad pixel. All valid if omitted.
        zeta_init : np.ndarray, optional
            Starting offsets in microns, shape ``(n, 2)``. Overrides
            ``config.init``.

        Returns
        -------
        MatchingResult
            Matched stamps, fit results and goodness-of-fit statistics. The
            statistics always use the inverse variance, whatever
            ``config.weights`` and ``config.flux``.
        """
        cfg = self.config
        sources = np.asarray(sources, dtype=np.float64)
        n, dim = len(sources), int(self.psf_model.output_dim)
        if sources.shape[1:] != (dim, dim):
            raise ValueError(
                f"Stamps have shape {sources.shape[1:]}, but the model renders "
                f"({dim}, {dim}) stamps (check output_dim / output_Q)."
            )
        masks = (
            np.zeros(sources.shape, dtype=bool)
            if masks is None
            else np.asarray(masks, dtype=bool)
        )
        weights, usable, noise_model = self._fit_weights(sources, masks, icovs)
        fit_weights = (
            weights
            if cfg.weights == "inverse_variance"
            else self._uniform_weights(weights, masks)
        )
        fitted = (fit_weights > 0).any(axis=(1, 2))
        zeta_init = (
            self.initial_offsets(sources, masks)
            if zeta_init is None
            else np.asarray(zeta_init, dtype=np.float64).reshape(n, 2)
        )

        stamps = np.empty(sources.shape)
        flux = np.full(n, np.nan)
        zeta = zeta_init.copy()
        chi2 = np.full(n, np.nan)
        sigma = np.full((n, N_FIT_PARAMS), np.nan)
        n_iter = np.zeros(n, dtype=int)
        converged = np.zeros(n, dtype=bool)

        t0 = time.time()
        n_batches = int(np.ceil(n / cfg.batch_size))
        for b, start in enumerate(range(0, n, cfg.batch_size)):
            rows = np.arange(start, min(start + cfg.batch_size, n))
            renderer = self._renderer(positions[rows], seds[rows])
            fit = fitted[rows]
            if fit.any():
                sub = renderer.subset(np.flatnonzero(fit))
                r = rows[fit]
                res, sig = self._fit(sub, sources[r], fit_weights[r], zeta_init[r])
                psf, res_flux, res_chi2 = res.psf, res.flux, res.chi2
                if not cfg.maximum_likelihood:
                    # The tip/tilt comes from another fit: report the
                    # inverse-variance flux and chi-square at that tip/tilt.
                    # The renormalised fit returns p / sum(p); render p again so
                    # that the flux multiplies the unit-flux model.
                    if cfg.flux == "renormalised":
                        psf = sub.render(res.zeta, np.arange(len(r)))
                    res_flux, res_chi2 = profile_flux(sources[r], weights[r], psf)
                stamps[r] = res_flux[:, None, None] * psf
                flux[r], zeta[r], chi2[r], sigma[r] = res_flux, res.zeta, res_chi2, sig
                n_iter[r], converged[r] = res.n_iter, res.converged
            if not fit.all():  # nothing to fit: unit-flux model at the start
                stamps[rows[~fit]] = renderer.render(
                    zeta_init[rows[~fit]], np.flatnonzero(~fit)
                )
            logger.info(
                "Matching batch %d/%d done (%.1f s elapsed).",
                b + 1,
                n_batches,
                time.time() - t0,
            )

        # The fit chi-square uses the icov weights, so it is the statistic itself.
        chi2[~noise_model] = np.nan
        n_valid = usable.sum(axis=(1, 2))
        dof, reduced, p_value = _chi2_statistics(chi2, n_valid)

        logger.info(
            "Matched %d star(s) with method '%s' (weights '%s', flux '%s') in "
            "%.1f s: %d converged, median reduced chi2 %.3f.",
            int(fitted.sum()),
            cfg.method,
            cfg.weights,
            cfg.flux,
            time.time() - t0,
            int(converged.sum()),
            float(np.nanmedian(reduced))
            if np.isfinite(reduced).any()
            else float("nan"),
        )
        return MatchingResult(
            stamps=stamps,
            flux=flux,
            zeta=zeta,
            zeta_init=zeta_init,
            chi2=chi2,
            n_valid=n_valid,
            dof=dof,
            reduced_chi2=reduced,
            p_value=p_value,
            sigma=sigma,
            n_iter=n_iter,
            converged=converged,
            fitted=fitted,
            noise_model=noise_model,
            method=cfg.method,
            shift_matrix=self.shift_matrix if cfg.method == "fast" else None,
        )


def _load_model_from_inference_config(inference_config_path, view):
    """Load the trained model of an inference configuration for ``view``."""
    from wf_psf.inference.psf_dataset import PSFDataset
    from wf_psf.inference.psf_inference import PSFInference

    inference = PSFInference(
        inference_config_path,
        PSFDataset(
            positions=view.positions,
            seds=view.seds,
            sources=view.sources,
            masks=view.masks,
        ),
    )
    inference.prepare_configs()
    model = inference.trained_psf_model
    model_params = inference.training_config.model_params
    matching = getattr(inference.inference_config, "matching", None)
    return model, model_params, inference.simPSF, matching


def generate_matched_psf_models(
    dataset,
    psf_model=None,
    model_params=None,
    inference_config_path: str | None = None,
    matching_config=None,
    target_field: str | None = None,
    icov_units: str = "raw",
    icov_fallback: str = "none",
    zeta_init: np.ndarray | None = None,
) -> MatchingResult:
    """Match a trained WaveDiff model to every star of a dataset.

    Parameters
    ----------
    dataset : dict, dataclass, DataAdapter or QualityControlDataset
        Stars to match: source stamps, positions, SEDs and, optionally, masks,
        ``icovs`` and ``norm_factor``. Read with
        :func:`~wf_psf.quality_control.dataset.build_quality_control_dataset`,
        which converts the icovs to the units of the sources.
    psf_model : tf.keras.Model, optional
        In-memory trained model (e.g. right after training). If omitted, the
        model is loaded from ``inference_config_path``.
    model_params : RecursiveNamespace, optional
        Model parameters; defaults to ``psf_model.model_params``.
    inference_config_path : str, optional
        Inference configuration used to load the model when ``psf_model`` is
        omitted. Its optional ``inference.matching`` block configures the
        matcher unless ``matching_config`` is given.
    matching_config : MatchingConfig, dict or RecursiveNamespace, optional
        Matcher configuration.
    target_field : str, optional
        Name of the source-image field (``sources`` or ``images`` by default).
    icov_units : {"raw", "normalised"}, optional
        Units of the dataset icovs. Default ``"raw"``.
    icov_fallback : {"none", "mad"}, optional
        Inverse variance for stars without one. Default ``"none"``.
    zeta_init : np.ndarray, optional
        Starting tip/tilt offsets in microns; overrides the configured rule.

    Returns
    -------
    MatchingResult
        Matched stamps in the units of the sources, fit results and
        statistics, aligned with the dataset rows.

    Raises
    ------
    ValueError
        If neither ``psf_model`` nor ``inference_config_path`` is given, or
        the dataset lacks positions or SEDs.
    """
    from wf_psf.quality_control.dataset import build_quality_control_dataset

    view = build_quality_control_dataset(
        dataset,
        target_field=target_field,
        icov_units=icov_units,
        icov_fallback=icov_fallback,
    )
    if view.positions is None or view.seds is None:
        raise ValueError("The dataset must provide positions and seds.")

    simPSF = None
    if psf_model is None:
        if inference_config_path is None:
            raise ValueError("Provide either psf_model or inference_config_path.")
        psf_model, loaded_params, simPSF, file_config = (
            _load_model_from_inference_config(inference_config_path, view)
        )
        model_params = model_params if model_params is not None else loaded_params
        if matching_config is None:
            matching_config = file_config

    matcher = StarMatcher(psf_model, model_params, matching_config, simPSF=simPSF)
    return matcher.match(
        view.sources,
        view.positions,
        view.seds,
        icovs=view.icovs,
        masks=view.masks,
        zeta_init=zeta_init,
    )
