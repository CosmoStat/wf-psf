"""Test utilities for quality control tests.

This module contains utilities and classes for setting up tests in the
quality control package.

:Author: Jennifer Pollack <jennifer.pollack@cea.fr>

"""

import numpy as np


class PSFDataset:
    """Simple dataset of numpy arrays."""

    def __init__(self, n_src: int = 10, n_pix: int = 32):
        self.n_src = n_src
        self.n_pix = n_pix
        self.positions = np.arange(n_src * 2).reshape(n_src, 2)
        # Star centres in stamp pixels (x, y), off the stamp centre.
        self.star_centres = np.full((n_src, 2), n_pix / 2)
        self.sources = np.zeros((n_src, n_pix, n_pix), dtype=float)
        self.masks = np.zeros((n_src, n_pix, n_pix), dtype=bool)
        self.icovs = None


def get_pixel_mask(
    shape: tuple[int, int],
    masked_pixels: list[tuple[int, int]],
) -> np.ndarray:
    """Generate a boolean pixel mask from masked pixel coordinates."""
    mask = np.zeros(shape, dtype=bool)

    for y, x in masked_pixels:
        mask[y, x] = True

    return mask


def get_radial_mask(
    shape: tuple[int, int],
    centre: tuple[float, float],
    radius: float,
) -> np.ndarray:
    """Generate a circular boolean mask for testing."""
    ny, nx = shape
    y, x = np.ogrid[:ny, :nx]
    cx, cy = centre

    return np.hypot(x - cx, y - cy) <= radius
