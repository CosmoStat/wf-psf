"""Toy PSF model for the matching tests: a Gaussian translated by tip/tilt.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import numpy as np

#: Tip/tilt -> (row, col) pixel shift; axes swapped as in WaveDiff.
TOY_M = np.array([[0.0, 6.8], [6.8, 0.0]])


class ToyRenderer:
    """Gaussian PSF translated by ``s = M zeta`` (output pixels).

    ``render`` is the ``Q x Q`` sum-pooling of ``render_oversampled``, as in
    WaveDiff, so the Fourier-shift surrogate is exact up to sampling. It
    implements the renderer interface of the matcher (``render``,
    ``jacobian``, ``render_oversampled``, ``output_dim``, ``output_Q``); the
    star indices are ignored because every star has the same PSF.
    """

    def __init__(self, n, dim=32, q=3, sigma=1.6, matrix=TOY_M, fd_step=1e-4):
        self.n, self.output_dim, self.output_Q = n, dim, q
        self.sigma, self.matrix, self.fd_step = sigma, np.asarray(matrix), fd_step

    def render_oversampled(self, zeta, idx=None):
        """Return unit-sum Gaussians on the oversampled grid."""
        q, dim = self.output_Q, self.output_dim
        shift = np.asarray(zeta) @ self.matrix.T * q
        grid = np.arange(dim * q) - (dim * q - 1) / 2.0
        rows = np.exp(-0.5 * ((grid[None] - shift[:, :1]) / (self.sigma * q)) ** 2)
        cols = np.exp(-0.5 * ((grid[None] - shift[:, 1:]) / (self.sigma * q)) ** 2)
        img = rows[:, :, None] * cols[:, None, :]
        return img / img.sum(axis=(1, 2), keepdims=True)

    def render(self, zeta, idx=None):
        """Return the pooled unit-flux stamps."""
        q, dim = self.output_Q, self.output_dim
        os = self.render_oversampled(zeta, idx)
        return os.reshape(len(os), dim, q, dim, q).sum(axis=(2, 4))

    def jacobian(self, zeta, idx=None):
        """Return ``d psf / d zeta`` by central differences with ``fd_step``."""
        out = np.empty((len(zeta), 2, self.output_dim, self.output_dim))
        for k in range(2):
            e = np.zeros_like(zeta)
            e[:, k] = self.fd_step
            out[:, k] = (self.render(zeta + e) - self.render(zeta - e)) / (
                2 * self.fd_step
            )
        return out


def toy_problem(rng, n=8, sigma_noise=2e-4, dim=32):
    """Return noisy toy stars with known flux and offsets."""
    toy = ToyRenderer(n, dim=dim)
    zeta_true = rng.uniform(-0.05, 0.05, size=(n, 2))
    flux_true = rng.uniform(0.9, 1.1, size=n)
    model = flux_true[:, None, None] * toy.render(zeta_true)
    d = model + rng.normal(0.0, sigma_noise, size=model.shape)
    w = np.full(d.shape, 1.0 / sigma_noise**2)
    return toy, d, w, zeta_true, flux_true
