"""Unit tests for wf_psf.quality_control.dataset.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest

from wf_psf.data.data_adapter import DataAdapter, LoadedDataset
from wf_psf.data.inverse_variance import IcovStatus
from wf_psf.quality_control.dataset import (
    QualityControlDataset,
    build_quality_control_dataset,
)
from wf_psf.quality_control.pipeline import QualityControlPipeline
from wf_psf.utils.read_config import RecursiveNamespace

N, PIX = 6, 12


def _she_like_dict(seed=0):
    """Dict shaped like a loaded she_psf_dataset.npy."""
    rng = np.random.default_rng(seed)
    norm_factor = np.linspace(100.0, 600.0, N)
    sigma_norm = 0.01
    images = rng.normal(0.0, sigma_norm, (N, PIX, PIX))
    icovs = np.broadcast_to(
        1.0 / (sigma_norm * norm_factor[:, None, None]) ** 2, images.shape
    ).astype(np.float32)
    masks = np.zeros((N, PIX, PIX), dtype=np.int8)
    masks[0, 5:7, 5:7] = 1
    return {
        "positions": rng.random((N, 2)),
        "seds": rng.random((N, 5, 2)),
        "images": images,
        "norm_factor": norm_factor,
        "masks": masks,
        "icovs": icovs,
        "flux": rng.random(N),
        "ra": rng.random(N),
        "metadata": {"object_ids": list(range(N))},
    }


@dataclass
class _SHELikeDataset:
    positions: np.ndarray
    seds: np.ndarray
    images: np.ndarray
    norm_factor: np.ndarray
    masks: np.ndarray
    icovs: np.ndarray
    flux: np.ndarray
    ra: np.ndarray
    metadata: dict
    params: Optional[Any] = None


def test_build_from_dict():
    data = _she_like_dict()
    qc = build_quality_control_dataset(data)

    assert isinstance(qc, QualityControlDataset)
    assert len(qc) == N
    np.testing.assert_array_equal(qc.sources, data["images"])
    assert qc.masks.dtype == bool
    np.testing.assert_array_equal(qc.masks, data["masks"].astype(bool))
    # raw icovs converted to the units of the normalised sources
    expected = data["icovs"].astype(float) * data["norm_factor"][:, None, None] ** 2
    expected[qc.masks] = 0.0
    np.testing.assert_allclose(qc.icovs, expected, rtol=1e-6)
    assert np.all(qc.icov_status == IcovStatus.OK)
    assert set(qc.extras) == {"flux", "ra"}
    assert qc.metadata == {"metadata": {"object_ids": list(range(N))}}
    assert qc.is_training is None


def test_build_from_dataclass():
    qc = build_quality_control_dataset(_SHELikeDataset(**_she_like_dict()))
    assert len(qc) == N
    assert set(qc.extras) == {"flux", "ra"}
    assert set(qc.metadata) == {"metadata", "params"}


def test_explicit_target_field_and_missing_field():
    data = _she_like_dict()
    data["stars"] = data.pop("images")
    with pytest.raises(KeyError, match="No source images"):
        build_quality_control_dataset(data)
    qc = build_quality_control_dataset(data, target_field="stars")
    assert len(qc) == N
    with pytest.raises(KeyError, match="'nope' not found"):
        build_quality_control_dataset(data, target_field="nope")


def test_without_icovs_and_masks(caplog):
    data = _she_like_dict()
    for key in ("icovs", "masks"):
        data.pop(key)
    qc = build_quality_control_dataset(data)
    assert qc.icovs is None and qc.icov_status is None
    assert qc.masks.shape == qc.sources.shape and not qc.masks.any()
    assert "inverse-variance metrics will not be available" in caplog.text

    qc_mad = build_quality_control_dataset(data, icov_fallback="mad")
    assert np.all(qc_mad.icov_status == IcovStatus.MAD_FALLBACK)


def test_misaligned_field_raises():
    data = _she_like_dict()
    data["norm_factor"] = data["norm_factor"][:-1]
    with pytest.raises(ValueError, match="norm_factor"):
        build_quality_control_dataset(data)


def test_is_training_override_and_validation():
    flags = np.array([True, False] * (N // 2))
    qc = build_quality_control_dataset(_she_like_dict(), is_training=flags)
    np.testing.assert_array_equal(qc.is_training, flags)
    with pytest.raises(ValueError, match="is_training"):
        build_quality_control_dataset(_she_like_dict(), is_training=flags[:-1])


def test_build_from_data_adapter_carries_split():
    data = _she_like_dict()
    data.pop("metadata")
    params = RecursiveNamespace(target_field="images", train_fraction=0.5, seed=7)
    adapter = DataAdapter(
        dataset=LoadedDataset(complete=data), converter=None, params=params
    )
    adapter.split_data()

    qc = build_quality_control_dataset(adapter)
    np.testing.assert_array_equal(qc.sources, data["images"])
    np.testing.assert_array_equal(qc.is_training, adapter.is_training)
    assert qc.is_training.sum() == N // 2


def test_build_from_adapter_after_split_and_join_keeps_rows_aligned():
    """is_training still matches the rows after split_data then join_data."""
    data = _she_like_dict()
    data.pop("metadata")
    params = RecursiveNamespace(target_field="images", train_fraction=0.5, seed=7)
    adapter = DataAdapter(
        dataset=LoadedDataset(complete=data), converter=None, params=params
    )
    adapter.split_data()
    train_images = adapter.train_data["sources"].copy()
    adapter.join_data()

    qc = build_quality_control_dataset(adapter)
    np.testing.assert_array_equal(qc.sources, data["images"])
    np.testing.assert_array_equal(qc.positions, data["positions"])
    np.testing.assert_array_equal(qc.is_training, adapter.is_training)
    np.testing.assert_array_equal(qc.sources[adapter.train_indices], train_images)


def test_build_from_presplit_adapter_requires_join():
    data = _she_like_dict()
    data.pop("metadata")
    half = {k: v[:3] for k, v in data.items()}
    other = {k: v[3:] for k, v in data.items()}
    params = RecursiveNamespace(
        train=RecursiveNamespace(target_field="images"),
        test=RecursiveNamespace(target_field="images"),
    )
    adapter = DataAdapter(
        dataset=LoadedDataset(train=half, test=other), converter=None, params=params
    )
    with pytest.raises(ValueError, match="join_data"):
        build_quality_control_dataset(adapter)
    adapter.join_data()
    qc = build_quality_control_dataset(adapter)
    np.testing.assert_array_equal(qc.is_training, [True] * 3 + [False] * 3)
    # icovs and norm_factor survive the join and are resolved
    assert np.all(qc.icov_status == IcovStatus.OK)


def test_subset():
    flags = np.array([True, False] * (N // 2))
    qc = build_quality_control_dataset(_she_like_dict(), is_training=flags)
    sub = qc.subset(np.array([0, 2, 3]))
    assert len(sub) == 3
    np.testing.assert_array_equal(sub.sources, qc.sources[[0, 2, 3]])
    np.testing.assert_array_equal(sub.extras["flux"], qc.extras["flux"][[0, 2, 3]])
    np.testing.assert_array_equal(sub.is_training, flags[[0, 2, 3]])
    keep = qc.subset(flags)
    assert len(keep) == N // 2
    with pytest.raises(ValueError, match="Boolean selection"):
        qc.subset(flags[:-1])


def test_pipeline_runs_on_built_dataset():
    """End-to-end: the built dataset is accepted by the QC pipeline."""
    data = _she_like_dict()
    data["masks"][1, 4:8, 4:8] = 1  # core masked -> rejected by the aperture policy
    qc = build_quality_control_dataset(data)
    config = (
        Path(__file__).parent
        / "data"
        / "valid"
        / "quality_control_pixel_masks_metrics_and_rejection.yaml"
    )
    result = QualityControlPipeline(config).run(qc)
    assert result.valid_mask.shape == (N,)
    assert not result.valid_mask[1]
    assert result.valid_mask[2:].all()


def test_star_centres_are_read_sliced_and_drive_the_centroid_aperture(tmp_path):
    """star_centres is a per-sample field: read from the input, sliced by
    subset, and used by pixel_mask's centroid aperture (not the positions)."""
    data = _she_like_dict()
    centroids = np.tile([[8.0, 8.0]], (N, 1))  # stars off the stamp centre (5.5)
    centroids[1] = [np.nan, np.nan]
    data["star_centres"] = centroids
    data["masks"][2, 7:10, 7:10] = 1  # star core masked, stamp centre clear
    qc = build_quality_control_dataset(data)

    np.testing.assert_array_equal(qc.star_centres, centroids)
    assert "star_centres" not in qc.extras
    np.testing.assert_array_equal(qc.subset([0, 2]).star_centres, centroids[[0, 2]])
    with pytest.raises(ValueError, match="star_centres"):
        build_quality_control_dataset({**data, "star_centres": centroids[:-1]})

    fixture = (
        Path(__file__).parent
        / "data"
        / "valid"
        / "quality_control_pixel_masks_metrics_and_rejection.yaml"
    )
    config = tmp_path / "centroid.yaml"
    config.write_text(
        fixture.read_text().replace("centre: stamp_centre", "centre: centroid")
    )
    with pytest.warns(RuntimeWarning, match="contains no pixels"):
        result = QualityControlPipeline(config).run(qc)
    fraction = result.metrics["pixel_mask"]["aperture_masked_fraction"]
    assert fraction[2] == 1.0  # core masked around the star
    assert np.isnan(fraction[1])  # no centre: NaN, rejected
    np.testing.assert_array_equal(
        result.valid_mask, [True, False, False] + [True] * (N - 3)
    )
    # The stamp-centred aperture misses the masked core of star 2.
    assert QualityControlPipeline(fixture).run(qc).valid_mask[2]


def test_building_from_a_built_dataset_does_not_rescale_icovs():
    """Resolved icovs must not be multiplied by norm_factor**2 a second time."""
    qc = build_quality_control_dataset(_she_like_dict())
    again = build_quality_control_dataset(qc)
    assert again is qc
    flags = np.array([True, False] * (N // 2))
    flagged = build_quality_control_dataset(qc, is_training=flags)
    np.testing.assert_array_equal(flagged.icovs, qc.icovs)
    np.testing.assert_array_equal(flagged.is_training, flags)
    with pytest.raises(ValueError, match="is_training"):
        build_quality_control_dataset(qc, is_training=flags[:-1])
