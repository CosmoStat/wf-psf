"""UNIT TESTS FOR PACKAGE MODULE: Quality Control Metrics Pixel Masks.

This module contains unit tests for the quality control metrics pixel masks module.

:Author:
    Jennifer Pollack <jennifer.pollack@cea.fr>
"""

from typing import Any

import numpy as np
import pytest

from wf_psf.quality_control.context import QualityControlContext
from wf_psf.quality_control.metrics.pixel_masks import PixelMaskMetric
from wf_psf.tests.test_quality_control.test_utils import (
    PSFDataset,
    get_pixel_mask,
    get_radial_mask,
)


@pytest.fixture()
def params_factory():
    def params(aperture_params: dict[str, Any]):
        return {
            "aperture": {
                "type": aperture_params["type"],
                "centre": aperture_params["centre"],
                "radius": aperture_params["radius"],
                "unit": aperture_params["unit"],
            },
        }

    return params


@pytest.mark.parametrize(
    "centre, expected",
    [
        (
            "stamp_centre",
            np.ones((PSFDataset().n_src, 2)) * (PSFDataset().n_pix - 1) / 2,
        ),
        ("centroid", PSFDataset().star_centres),
    ],
)
def test_get_centres_stamp_valid(centre, expected, context, params_factory):
    aperture_params = {
        "type": "circular",
        "centre": centre,
        "radius": 5,
        "unit": "pixel",
    }

    _, Nx, Ny = np.shape(context.dataset.masks)
    context.dataset.masks[:, int(Nx / 2 - 1), int(Ny / 2 - 1)] = True
    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))
    centres = pixel_mask._get_centres(context)
    assert np.array_equal(centres, expected)


def test_get_centres_stamp_invalid(context, params_factory):
    aperture_params = {
        "type": "circular",
        "centre": "foobar",
        "radius": 5,
        "unit": "pixel",
    }

    _, Nx, Ny = np.shape(context.dataset.masks)
    context.dataset.masks[:, int(Nx / 2 - 1), int(Ny / 2 - 1)] = True
    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    with pytest.raises(
        ValueError, match=f"Unknown aperture centre: '{aperture_params['centre']}'."
    ):
        _ = pixel_mask._get_centres(context)


def test_get_aperture_radius_valid(params_factory):
    aperture_params = {
        "type": "circular",
        "centre": "stamp_centre",
        "radius": 5,
        "unit": "pixel",
    }

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    radius = pixel_mask._get_aperture_radius()
    assert radius == aperture_params["radius"]


def test_get_aperture_radius_invalid_unit(params_factory):
    aperture_params = {
        "type": "circular",
        "centre": "stamp_centre",
        "radius": 5,
        "unit": "sigma",
    }

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    with pytest.raises(
        ValueError, match=f"Unknown aperture unit: '{aperture_params['unit']}'."
    ):
        _ = pixel_mask._get_aperture_radius()


@pytest.mark.parametrize("radius", [(0), (np.inf)])
def test_get_aperture_radius_invalid(radius, params_factory):
    aperture_params = {
        "type": "circular",
        "centre": "stamp_centre",
        "radius": radius,
        "unit": "pixel",
    }

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    with pytest.raises(
        ValueError,
        match=f"Aperture radius must be finite and positive, got '{radius}'.",
    ):
        _ = pixel_mask._get_aperture_radius()


@pytest.mark.parametrize(
    "centre, radius, star_centres, expected_mask",
    [
        (
            "stamp_centre",
            1,
            None,
            get_radial_mask(shape=(5, 5), centre=(2, 2), radius=1),
        ),
        (
            "stamp_centre",
            np.sqrt(2),
            None,
            get_radial_mask(shape=(5, 5), centre=(2, 2), radius=np.sqrt(2)),
        ),
        ("stamp_centre", 10, None, np.ones((5, 5), dtype=bool)),
        (
            "centroid",
            1,
            np.array([[1, 2]]),
            get_radial_mask(shape=(5, 5), centre=(1, 2), radius=1),
        ),
        (
            "centroid",
            1,
            np.array([[1, 3]]),
            get_radial_mask(shape=(5, 5), centre=(1, 3), radius=1),
        ),
    ],
)
def test_get_aperture_mask_valid(
    centre, radius, star_centres, expected_mask, params_factory, dataset_factory
):
    aperture_params = {
        "type": "circular",
        "centre": centre,
        "radius": radius,
        "unit": "pixel",
    }
    dataset = dataset_factory(n_src=1, n_pix=5)
    context = QualityControlContext(dataset=dataset)

    if star_centres is not None:
        context.dataset.star_centres = star_centres

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))
    aperture = pixel_mask._get_aperture_mask(context)

    np.testing.assert_array_equal(aperture[0], expected_mask)


@pytest.mark.parametrize(
    "centre, radius, star_centres, masks, expected",
    [
        (
            "stamp_centre",
            1,
            None,
            get_radial_mask(shape=(5, 5), centre=(2, 2), radius=0),
            (1, 0.2),
        ),
        (
            "stamp_centre",
            np.sqrt(2),
            None,
            get_pixel_mask(
                shape=(5, 5), masked_pixels=[(0, 0), (0, 4), (4, 0), (4, 4)]
            ),
            (0, 0),
        ),
        (
            "stamp_centre",
            2,
            None,
            get_pixel_mask(
                shape=(5, 5), masked_pixels=[(0, 0), (0, 4), (2, 2), (4, 0), (4, 4)]
            ),
            (1, 1 / 13),
        ),
        (
            "stamp_centre",
            10,
            None,
            get_pixel_mask(
                shape=(5, 5), masked_pixels=[(0, 0), (0, 4), (2, 2), (4, 0), (4, 4)]
            ),
            (5, 0.2),
        ),
        (
            "centroid",
            1,
            np.array([[1, 2]]),
            get_pixel_mask(
                shape=(5, 5),
                masked_pixels=[(0, 0), (0, 4), (2, 2), (4, 0), (4, 4)],
            )[None, :, :],
            (1, 0.2),
        ),
        (
            "centroid",
            2,
            np.array([[1, 3]]),
            get_pixel_mask(
                shape=(5, 5),
                masked_pixels=[(0, 0), (0, 4), (2, 2), (4, 0), (4, 4)],
            )[None, :, :],
            (2, 2 / 11),
        ),
    ],
)
def test_compute_aperture_masked_pixel_stats_valid(
    centre, radius, star_centres, masks, expected, params_factory, dataset_factory
):
    aperture_params = {
        "type": "circular",
        "centre": centre,
        "radius": radius,
        "unit": "pixel",
    }
    dataset = dataset_factory(n_src=1, n_pix=5)
    context = QualityControlContext(dataset=dataset)

    if star_centres is not None:
        context.dataset.star_centres = star_centres

    if masks is not None:
        context.dataset.masks = masks

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))
    aperture_stats = pixel_mask._compute_aperture_masked_pixel_stats(context)
    np.testing.assert_array_equal(aperture_stats[0], expected[0])
    np.testing.assert_allclose(aperture_stats[1], expected[1])


def test_compute_aperture_masked_pixel_stats_empty_stamp_centre_aperture(
    params_factory, dataset_factory
):
    aperture_params = {
        "type": "circular",
        "centre": "stamp_centre",
        "radius": 0.7,
        "unit": "pixel",
    }
    dataset = dataset_factory(n_src=3, n_pix=32)
    context = QualityControlContext(dataset=dataset)

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    with pytest.warns(
        RuntimeWarning,
        match="The configured aperture contains no pixels for one or more samples. "
        "Aperture-masked pixel statistics have been set to NaN for these samples.",
    ):
        _ = pixel_mask._compute_aperture_masked_pixel_stats(context)


def test_compute_aperture_masked_pixel_stats_empty_centroid_aperture(
    params_factory, dataset_factory
):
    aperture_params = {
        "type": "circular",
        "centre": "centroid",
        "radius": 0.5,
        "unit": "pixel",
    }
    dataset = dataset_factory(n_src=3, n_pix=32)
    dataset.star_centres = np.array([[0.1, 0.1], [13.4, 13.4], [15, 15]])
    context = QualityControlContext(dataset=dataset)

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    with pytest.warns(
        RuntimeWarning,
        match="The configured aperture contains no pixels for one or more samples. "
        "Aperture-masked pixel statistics have been set to NaN for these samples.",
    ):
        n_aperture_masked_pixels, aperture_masked_fraction = (
            pixel_mask._compute_aperture_masked_pixel_stats(context)
        )

    np.testing.assert_array_equal(n_aperture_masked_pixels, np.array([0, np.nan, 0]))
    np.testing.assert_array_equal(aperture_masked_fraction, np.array([0, np.nan, 0]))


def _centroid_params(params_factory, radius=1):
    return params_factory(
        {"type": "circular", "centre": "centroid", "radius": radius, "unit": "pixel"}
    )


def test_get_centres_centroid_ignores_focal_plane_positions(
    params_factory, dataset_factory
):
    """The centroid aperture uses the star centres, never dataset.positions."""
    dataset = dataset_factory(n_src=2, n_pix=32)
    dataset.positions = np.array([[120.3, -45.2], [-80.1, 133.7]])  # mm
    dataset.star_centres = np.array([[16.4, 16.6], [15.2, 16.9]])
    context = QualityControlContext(dataset=dataset)

    centres = PixelMaskMetric(params=_centroid_params(params_factory))._get_centres(
        context
    )

    np.testing.assert_array_equal(centres, dataset.star_centres)


def test_get_centres_centroid_requires_star_centres(params_factory, dataset_factory):
    dataset = dataset_factory(n_src=2, n_pix=32)
    dataset.star_centres = None
    context = QualityControlContext(dataset=dataset)

    with pytest.raises(ValueError, match="needs dataset.star_centres"):
        PixelMaskMetric(params=_centroid_params(params_factory))._get_centres(context)


def test_get_centres_centroid_rejects_wrong_shape(params_factory, dataset_factory):
    dataset = dataset_factory(n_src=2, n_pix=32)
    dataset.star_centres = np.full((3, 2), 16.0)
    context = QualityControlContext(dataset=dataset)

    with pytest.raises(ValueError, match=r"must have shape \(2, 2\)"):
        PixelMaskMetric(params=_centroid_params(params_factory))._get_centres(context)


@pytest.mark.parametrize(
    "centroid",
    [(120.3, -45.2), (-0.6, 16.0), (16.0, 31.6), (32.0, 16.0)],
)
def test_get_centres_centroid_rejects_centres_outside_the_stamp(
    centroid, params_factory, dataset_factory
):
    """Centres off the stamp (e.g. focal-plane positions in mm) are an error,
    not a silently empty aperture."""
    dataset = dataset_factory(n_src=2, n_pix=32)
    dataset.star_centres = np.array([[16.0, 16.0], centroid])
    context = QualityControlContext(dataset=dataset)

    with pytest.raises(ValueError, match="1 star centres lie outside"):
        PixelMaskMetric(params=_centroid_params(params_factory))._get_centres(context)


def test_get_centres_centroid_accepts_the_stamp_edges(params_factory, dataset_factory):
    dataset = dataset_factory(n_src=2, n_pix=32)
    dataset.star_centres = np.array([[-0.5, -0.5], [31.5, 31.5]])
    context = QualityControlContext(dataset=dataset)

    centres = PixelMaskMetric(params=_centroid_params(params_factory))._get_centres(
        context
    )

    np.testing.assert_array_equal(centres, dataset.star_centres)


def test_compute_aperture_masked_pixel_stats_nan_centroid(
    params_factory, dataset_factory
):
    """A star without a centre gets NaN diagnostics, so a threshold rejects it."""
    dataset = dataset_factory(n_src=2, n_pix=5)
    dataset.star_centres = np.array([[2.0, 2.0], [np.nan, np.nan]])
    dataset.masks[:, 2, 2] = True
    context = QualityControlContext(dataset=dataset)
    pixel_mask = PixelMaskMetric(params=_centroid_params(params_factory))

    with pytest.warns(RuntimeWarning, match="contains no pixels"):
        n_masked, fraction = pixel_mask._compute_aperture_masked_pixel_stats(context)

    np.testing.assert_array_equal(n_masked, [1, np.nan])
    np.testing.assert_allclose(fraction, [1 / 5, np.nan])


def test_compute(params_factory, dataset_factory):
    aperture_params = {
        "type": "circular",
        "centre": "stamp_centre",
        "radius": 1,
        "unit": "pixel",
    }

    dataset = dataset_factory(n_src=1, n_pix=5)
    dataset.masks = get_pixel_mask(
        shape=(5, 5),
        masked_pixels=[
            (0, 0),
            (0, 4),
            (2, 2),
            (4, 0),
        ],
    )[None, :, :]
    context = QualityControlContext(dataset=dataset)

    pixel_mask = PixelMaskMetric(params=params_factory(aperture_params))

    metrics = pixel_mask.compute(context)

    expected = {
        "total_masked_pixels": np.array([4]),
        "total_masked_fraction": np.array([4 / 25]),
        "aperture_masked_pixels": np.array([1]),
        "aperture_masked_fraction": np.array([1 / 5]),
    }

    assert set(metrics) == set(expected)
    np.testing.assert_array_equal(
        metrics["total_masked_pixels"], expected["total_masked_pixels"]
    )
    np.testing.assert_allclose(
        metrics["total_masked_fraction"], expected["total_masked_fraction"]
    )
    np.testing.assert_array_equal(
        metrics["aperture_masked_pixels"], expected["aperture_masked_pixels"]
    )
    np.testing.assert_allclose(
        metrics["aperture_masked_fraction"],
        expected["aperture_masked_fraction"],
    )
