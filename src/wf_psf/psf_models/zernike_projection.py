r"""Least-squares Zernike coefficients of wavefronts over the obscured pupil.

The obscurations break the orthogonality of the Zernike maps, so a plain inner
product does not return the coefficients of a wavefront. The coefficients that
fit a wavefront :math:`w` best over the pupil, with the pupil transmission
:math:`P` as weight, are

.. math::

    c = (Z^\top P Z)^{-1} Z^\top (P \odot w),

where :math:`Z` holds the Zernike maps as columns. This is also the fixed
point of the iterative projection of Centofanti et al. (2026,
arXiv:2607.01032; :func:`wf_psf.utils.utils.decompose_tf_obscured_opd_basis`)
applied to the pupil-masked wavefront :math:`P \odot w`, computed exactly in
one step. The pupil edges are soft (low-pass filtered obscurations), so the
iterative algorithm must be fed :math:`P \odot w` and this projector :math:`w`.

Removing the tip/tilt part :math:`c_1 Z_1 + c_2 Z_2` of a wavefront subtracts a
linear phase ramp, which translates the PSF without changing its shape.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

import numpy as np

#: Zernike indices (wf-psf convention, 0 = piston) of tip and tilt.
TIP_TILT_INDICES = (1, 2)


class ObscuredZernikeProjector:
    """Fit Zernike maps to wavefronts by least squares over the obscured pupil.

    Parameters
    ----------
    zernike_maps : array_like
        Zernike maps, shape ``(n_zernikes, H, W)``, e.g. ``model.zernike_maps``
        (or a slice of it).
    obscurations : array_like
        Pupil transmission, shape ``(H, W)``; complex values (as in the PSF
        models) are reduced to their real part.

    Raises
    ------
    ValueError
        If the shapes do not match, or if the maps are linearly dependent over
        the pupil.
    """

    def __init__(self, zernike_maps, obscurations):
        maps = np.asarray(zernike_maps, dtype=np.float64)
        pupil = np.real(np.asarray(obscurations)).astype(np.float64)
        if maps.ndim != 3 or maps.shape[1:] != pupil.shape:
            raise ValueError(
                f"Zernike maps of shape {maps.shape} do not match obscurations "
                f"of shape {pupil.shape}."
            )
        self.maps = maps
        self.pupil = pupil
        self._flat = maps.reshape(len(maps), -1)
        self._weighted = self._flat * pupil.ravel()  # (P Z)^T, (k, H W)
        gram = self._weighted @ self._flat.T
        if np.linalg.cond(gram) > 1e8:
            raise ValueError("The Zernike maps are linearly dependent over the pupil.")
        self._gram_inv = np.linalg.inv(gram)

    @property
    def n_zernikes(self) -> int:
        """Number of Zernike maps in the basis."""
        return len(self.maps)

    def coefficients(self, wavefronts) -> np.ndarray:
        """Return the least-squares coefficients of each wavefront.

        Parameters
        ----------
        wavefronts : array_like
            Wavefronts in the units of the maps (e.g. microns), shape
            ``(..., H, W)``, not multiplied by the pupil: the transmission
            weights are applied here (the pupil edges are soft, so weighting
            twice would change the result). Their values where the
            transmission is zero do not matter.

        Returns
        -------
        np.ndarray
            Coefficients, shape ``(..., n_zernikes)``.
        """
        w = np.asarray(wavefronts, dtype=np.float64)
        lead = w.shape[:-2]
        flat = w.reshape(-1, self._flat.shape[1])
        coeffs = flat @ self._weighted.T @ self._gram_inv.T
        return coeffs.reshape(lead + (self.n_zernikes,))

    def subtract(self, wavefronts, coefficients, indices) -> np.ndarray:
        """Subtract ``sum_k coefficients[..., k] * maps[k]`` for ``k`` in ``indices``.

        Parameters
        ----------
        wavefronts : array_like
            Wavefronts, shape ``(..., H, W)``.
        coefficients : array_like
            Coefficients, shape ``(..., n_zernikes)``, e.g. from
            :meth:`coefficients`.
        indices : sequence of int
            Positions in the basis of the terms to remove.

        Returns
        -------
        np.ndarray
            The wavefronts without those terms, float64.
        """
        idx = list(indices)
        c = np.asarray(coefficients, dtype=np.float64)[..., idx]
        return np.asarray(wavefronts, dtype=np.float64) - np.tensordot(
            c, self.maps[idx], axes=1
        )
