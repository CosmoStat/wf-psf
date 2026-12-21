r"""Variable-projection least squares for flux + tip/tilt fits.

Pure NumPy core of :mod:`wf_psf.inference.star_matching`. For a batch of stars
with data :math:`d`, weights :math:`w` and a unit-flux model
:math:`p(\zeta)` depending on two parameters :math:`\zeta`, it minimises

.. math::

    \chi^2(a, \zeta) = \sum_j w_j \big(d_j - a\,p_j(\zeta)\big)^2 .

The flux :math:`a` is eliminated in closed form (variable projection; Golub &
Pereyra 1973) and :math:`\zeta` is fitted by Levenberg-Marquardt on the
profiled chi-square with Kaufman's (1975) Jacobian. With ``fit_flux=False``
the flux is held at :math:`a = 1` and only :math:`\zeta` is fitted. The model
enters only through two callables, so the same solver runs on the exact
WaveDiff renders and on the fast-mode surrogate. The maths is in the project
documentation (``methodology.md``).

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

#: Damping is multiplied by this factor after a rejected step and divided by it
#: after an accepted one.
DAMPING_FACTOR = 10.0
#: A star whose damping exceeds this value stops iterating (not converged).
MAX_DAMPING = 1e10


def profile_flux(
    d: np.ndarray, w: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the closed-form flux and the profiled chi-square per star.

    Parameters
    ----------
    d, w, p : np.ndarray
        Data, weights and unit-flux model, shape ``(n, H, W)``.

    Returns
    -------
    flux : np.ndarray
        ``<d, p>_w / <p, p>_w``, shape ``(n,)``.
    chi2 : np.ndarray
        ``sum w (d - flux * p)**2``, shape ``(n,)``.
    """
    flux = np.sum(w * d * p, axis=(1, 2)) / np.sum(w * p * p, axis=(1, 2))
    chi2 = np.sum(w * (d - flux[:, None, None] * p) ** 2, axis=(1, 2))
    return flux, chi2


def unit_flux_chi2(
    d: np.ndarray, w: np.ndarray, p: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return a unit flux and the chi-square at that flux, per star.

    Parameters
    ----------
    d, w, p : np.ndarray
        Data, weights and model, shape ``(n, H, W)``.

    Returns
    -------
    flux : np.ndarray
        Ones, shape ``(n,)``.
    chi2 : np.ndarray
        ``sum w (d - p)**2``, shape ``(n,)``.
    """
    return np.ones(len(d)), np.sum(w * (d - p) ** 2, axis=(1, 2))


def _fixed_flux_system(d, w, p, dp):
    """Return ``J^T J`` and ``J^T r`` at a unit flux.

    ``J = -W^(1/2) dp`` and ``r = W^(1/2) (d - p)``; ``J^T r`` is half the
    gradient of the chi-square.
    """
    sw = np.sqrt(w)
    jac = -sw[:, None] * dp
    res = sw * (d - p)
    return np.einsum("bkhw,blhw->bkl", jac, jac), np.einsum("bkhw,bhw->bk", jac, res)


def _projected_system(d, w, flux, p, dp):
    """Return ``J^T J`` and ``J^T r`` of the variable-projection problem.

    ``J = -flux * Pi_perp W^(1/2) dp`` (Kaufman) and ``r = W^(1/2) (d - flux p)``,
    with ``Pi_perp`` the projector orthogonal to ``W^(1/2) p``. At the
    closed-form flux, ``J^T r`` is exactly half the gradient of the profiled
    chi-square.
    """
    sw = np.sqrt(w)
    u = sw * p
    g = sw[:, None] * dp
    proj = np.einsum("bkhw,bhw->bk", g, u) / np.sum(u * u, axis=(1, 2))[:, None]
    jac = -flux[:, None, None, None] * (g - proj[:, :, None, None] * u[:, None])
    res = sw * (d - flux[:, None, None] * p)
    return np.einsum("bkhw,blhw->bkl", jac, jac), np.einsum("bkhw,bhw->bk", jac, res)


@dataclass
class LMResult:
    """Result of :func:`levenberg_marquardt` for a batch of stars.

    Attributes
    ----------
    zeta : np.ndarray
        Fitted parameters, shape ``(n, 2)``.
    flux : np.ndarray
        Closed-form flux at ``zeta`` (ones with ``fit_flux=False``), shape
        ``(n,)``.
    chi2 : np.ndarray
        Chi-square at ``zeta`` and that flux, shape ``(n,)``.
    psf : np.ndarray
        Unit-flux model at ``zeta``, shape ``(n, H, W)``.
    jacobian : np.ndarray
        ``d psf / d zeta`` at ``zeta``, shape ``(n, 2, H, W)``. Zero for stars
        whose Jacobian was never evaluated (``update_jacobian=False``).
    n_iter : np.ndarray
        Attempted steps per star.
    converged : np.ndarray
        True where the stopping rule was met.
    """

    zeta: np.ndarray
    flux: np.ndarray
    chi2: np.ndarray
    psf: np.ndarray
    jacobian: np.ndarray
    n_iter: np.ndarray
    converged: np.ndarray


def levenberg_marquardt(
    d: np.ndarray,
    w: np.ndarray,
    zeta0: np.ndarray,
    render: Callable[[np.ndarray, np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray, np.ndarray], np.ndarray],
    max_iter: int = 25,
    tol_chi2: float = 1e-3,
    rtol_chi2: float = 0.0,
    lambda_init: float = 1e-3,
    update_jacobian: bool = True,
    fit_flux: bool = True,
) -> LMResult:
    """Fit two parameters per star on the flux-profiled chi-square.

    Each star has its own damping and convergence flag, and only stars still
    iterating are rendered. A star has converged when the chi-square decrease
    predicted by a full Gauss-Newton step, ``(J^T r)^T (J^T J)^{-1} (J^T r)``,
    falls below ``max(tol_chi2, rtol_chi2 * chi2)``. It stops unconverged after
    ``max_iter`` steps or when its damping exceeds :data:`MAX_DAMPING`.

    Parameters
    ----------
    d, w : np.ndarray
        Data and weights, shape ``(n, H, W)``.
    zeta0 : np.ndarray
        Starting parameters, shape ``(n, 2)``.
    render : callable
        ``render(zeta, idx)``: unit-flux model of the stars ``idx``.
    jacobian : callable
        ``jacobian(zeta, idx)``: ``d model / d zeta`` of the stars ``idx``,
        shape ``(len(idx), 2, H, W)``.
    max_iter : int, optional
        Maximum number of steps. ``0`` only evaluates the model at ``zeta0``.
    tol_chi2 : float, optional
        Absolute tolerance on the predicted chi-square decrease. About the
        squared distance to the optimum in Fisher standard deviations.
    rtol_chi2 : float, optional
        Relative tolerance, for a chi-square that is only known to finite
        precision (e.g. computed from float32 renders). Default 0.
    lambda_init : float, optional
        Initial damping.
    update_jacobian : bool, optional
        If True (default), the returned Jacobian is evaluated at the returned
        ``zeta`` for every star, including stars stopped by ``max_iter`` right
        after an accepted step.
    fit_flux : bool, optional
        If True (default), the flux is the closed-form least-squares value at
        each ``zeta``. If False, it is held at 1 and the chi-square is
        ``sum w (d - p)**2``.

    Returns
    -------
    LMResult
        Fitted parameters, flux, chi-square, model, Jacobian and status.
    """
    n = len(d)
    flux_chi2 = profile_flux if fit_flux else unit_flux_chi2
    zeta = np.array(zeta0, dtype=np.float64)
    psf = render(zeta, np.arange(n))
    flux, chi2 = flux_chi2(d, w, psf)
    jac = np.zeros((n, 2) + psf.shape[1:])
    lam = np.full(n, float(lambda_init))
    active = np.ones(n, dtype=bool)
    converged = np.zeros(n, dtype=bool)
    stale = np.ones(n, dtype=bool)  # Jacobian not evaluated at the current zeta
    n_iter = np.zeros(n, dtype=int)

    for _ in range(int(max_iter)):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        upd = idx[stale[idx]]
        if upd.size:
            jac[upd] = jacobian(zeta[upd], upd)
            stale[upd] = False

        if fit_flux:
            jtj, jtr = _projected_system(d[idx], w[idx], flux[idx], psf[idx], jac[idx])
        else:
            jtj, jtr = _fixed_flux_system(d[idx], w[idx], psf[idx], jac[idx])
        gauss_newton = np.einsum("bkl,bl->bk", np.linalg.pinv(jtj), jtr)
        predicted = np.einsum("bk,bk->b", jtr, gauss_newton)
        done = predicted < np.maximum(tol_chi2, rtol_chi2 * chi2[idx])
        converged[idx[done]] = True
        active[idx[done]] = False
        idx, jtj, jtr = idx[~done], jtj[~done], jtr[~done]
        if idx.size == 0:
            break

        # Marquardt's scaling: damp with the diagonal of J^T J.
        damped = jtj + lam[idx, None, None] * (jtj * np.eye(2))
        zeta_try = zeta[idx] - np.einsum("bkl,bl->bk", np.linalg.pinv(damped), jtr)
        psf_try = render(zeta_try, idx)
        flux_try, chi2_try = flux_chi2(d[idx], w[idx], psf_try)

        accept = chi2_try < chi2[idx]
        acc = idx[accept]
        zeta[acc] = zeta_try[accept]
        psf[acc] = psf_try[accept]
        flux[acc] = flux_try[accept]
        chi2[acc] = chi2_try[accept]
        stale[acc] = True
        lam[acc] /= DAMPING_FACTOR
        lam[idx[~accept]] *= DAMPING_FACTOR
        n_iter[idx] += 1
        active &= lam < MAX_DAMPING

    if update_jacobian:
        upd = np.flatnonzero(stale)
        if upd.size:
            jac[upd] = jacobian(zeta[upd], upd)

    return LMResult(zeta, flux, chi2, psf, jac, n_iter, converged)


def fisher_errors(
    w: np.ndarray, flux: np.ndarray, psf: np.ndarray, jacobian: np.ndarray
) -> np.ndarray:
    """Return 1-sigma errors of (flux, zeta_1, zeta_2) per star.

    Gauss-Newton (Fisher) approximation ``Cov = (G^T G)^{-1}`` with
    ``G = W^(1/2) [p, a dp/dzeta_1, a dp/dzeta_2]``.

    Parameters
    ----------
    w : np.ndarray
        Weights, shape ``(n, H, W)``.
    flux : np.ndarray
        Fitted flux, shape ``(n,)``.
    psf : np.ndarray
        Unit-flux model, shape ``(n, H, W)``.
    jacobian : np.ndarray
        ``d psf / d zeta``, shape ``(n, 2, H, W)``.

    Returns
    -------
    np.ndarray
        Standard deviations, shape ``(n, 3)``. NaN where the Fisher matrix is
        singular.
    """
    sw = np.sqrt(w)
    a = flux[:, None, None]
    g = np.stack([sw * psf, sw * a * jacobian[:, 0], sw * a * jacobian[:, 1]], axis=1)
    fisher = np.einsum("bkhw,blhw->bkl", g, g)
    sigma = np.full((len(w), 3), np.nan)
    for i, f in enumerate(fisher):
        try:
            sigma[i] = np.sqrt(np.diag(np.linalg.inv(f)))
        except np.linalg.LinAlgError:
            pass
    return sigma
