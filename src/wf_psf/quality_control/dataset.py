"""Quality control dataset.

Builds the dataset object consumed by the quality control pipeline from the
dataset representations used across wf-psf and its callers: a
:class:`~wf_psf.data.data_adapter.DataAdapter`, a ``dict`` (e.g. a loaded
``she_psf_dataset.npy``), a dataclass (e.g. she_psf_wavediff's
``SHEPSFDataset``) or any object with attributes.

The builder canonicalises the source field, normalises the masks to booleans
(``True`` = bad pixel), and resolves the inverse variances into the units of
the normalised sources with
:func:`~wf_psf.data.inverse_variance.resolve_inverse_variance`.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import logging
from typing import Any

import numpy as np

from wf_psf.data.data_adapter import DataAdapter
from wf_psf.data.data_utils import to_container
from wf_psf.data.inverse_variance import (
    IcovFallback,
    IcovUnits,
    check_inverse_variance_units,
    resolve_inverse_variance,
)

logger = logging.getLogger(__name__)

# Fields with a dedicated attribute on QualityControlDataset.
_KNOWN_FIELDS = (
    "sources",
    "masks",
    "positions",
    "seds",
    "icovs",
    "norm_factor",
    "is_training",
    "star_centres",
)
# Candidate names of the source images, in order of preference.
_SOURCE_FIELD_CANDIDATES = ("sources", "images")


@dataclass
class QualityControlDataset:
    """Per-sample data consumed by the quality control pipeline.

    All per-sample arrays are aligned on their leading dimension.

    Attributes
    ----------
    sources : np.ndarray
        Normalised source images, shape ``(n, H, W)``.
    masks : np.ndarray
        Boolean pixel masks, ``True`` = bad pixel, shape ``(n, H, W)``.
    positions : np.ndarray, optional
        Focal-plane positions, shape ``(n, 2)``.
    seds : np.ndarray, optional
        Spectral energy distributions, as stored in the input dataset.
    icovs : np.ndarray, optional
        Inverse variances in the units of ``sources``, shape ``(n, H, W)``.
        ``0`` on pixels without information, ``NaN`` on every pixel of a
        sample without a noise model. ``None`` if the input has no icovs and
        no fallback was requested.
    icov_status : np.ndarray, optional
        Per-sample :class:`~wf_psf.data.inverse_variance.IcovStatus` codes.
    norm_factor : np.ndarray, optional
        Per-sample normalisation factors (raw stamp = ``sources * norm_factor``).
    is_training : np.ndarray, optional
        Boolean array, ``True`` for samples used in training.
    star_centres : np.ndarray, optional
        Star centres in stamp pixel coordinates, shape ``(n, 2)``: ``(x, y)``
        = (column, row), 0-based, integer values at pixel centres. Read by the
        ``pixel_mask`` metric for ``centre: centroid`` (e.g.
        :meth:`~wf_psf.inference.star_matching.MatchingResult.star_centres`).
    extras : dict[str, np.ndarray]
        Other per-sample arrays of the input (e.g. catalogue columns).
    metadata : Any, optional
        Non-per-sample information carried over from the input.
    """

    sources: np.ndarray
    masks: np.ndarray
    positions: np.ndarray | None = None
    seds: np.ndarray | None = None
    icovs: np.ndarray | None = None
    icov_status: np.ndarray | None = None
    norm_factor: np.ndarray | None = None
    is_training: np.ndarray | None = None
    star_centres: np.ndarray | None = None
    extras: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Any = None

    def __len__(self) -> int:
        """Return the number of samples."""
        return int(self.sources.shape[0])

    def subset(self, selection: np.ndarray) -> QualityControlDataset:
        """Return the samples selected by an index or boolean array.

        Parameters
        ----------
        selection : np.ndarray
            Integer indices or a boolean array of length ``len(self)``.

        Returns
        -------
        QualityControlDataset
            A new dataset with every per-sample array sliced; ``metadata`` is
            shared.
        """
        selection = np.asarray(selection)
        if selection.dtype == bool and selection.shape != (len(self),):
            raise ValueError(
                f"Boolean selection must have shape ({len(self)},), "
                f"got {selection.shape}."
            )

        def take(value):
            return None if value is None else value[selection]

        return replace(
            self,
            sources=self.sources[selection],
            masks=self.masks[selection],
            positions=take(self.positions),
            seds=take(self.seds),
            icovs=take(self.icovs),
            icov_status=take(self.icov_status),
            norm_factor=take(self.norm_factor),
            is_training=take(self.is_training),
            star_centres=take(self.star_centres),
            extras={k: v[selection] for k, v in self.extras.items()},
        )


def _resolve_source_field(container, target_field: str | None) -> str:
    """Return the name of the source-image field in ``container``."""
    if target_field is not None:
        if target_field not in container:
            raise KeyError(
                f"Target field '{target_field}' not found. "
                f"Available fields: {list(container.keys())}"
            )
        return target_field
    for name in _SOURCE_FIELD_CANDIDATES:
        if name in container:
            return name
    raise KeyError(
        f"No source images found (looked for {_SOURCE_FIELD_CANDIDATES}); "
        "pass target_field. Available fields: "
        f"{list(container.keys())}"
    )


def _as_container(data):
    """Return a mapping view of ``data`` with canonical numpy fields."""
    if isinstance(data, DataAdapter):
        complete = data.complete_numpy_data
        if complete is None:
            raise ValueError(
                "The DataAdapter has no complete dataset; call join_data() first."
            )
        container = dict(to_container(complete).to_dict())
        if "is_training" not in container and data.is_training is not None:
            container["is_training"] = data.is_training
        return container
    container = to_container(data)
    if container is None:
        raise ValueError("Cannot build a quality control dataset from None.")
    return dict(container.to_dict())


def build_quality_control_dataset(
    data,
    target_field: str | None = None,
    icov_units: IcovUnits = "raw",
    icov_fallback: IcovFallback = "none",
    is_training: np.ndarray | None = None,
    check_units: bool = True,
) -> QualityControlDataset:
    """Build a :class:`QualityControlDataset` from a dataset representation.

    Parameters
    ----------
    data : DataAdapter, QualityControlDataset, dict, dataclass or object
        Input dataset. A ``DataAdapter`` must hold its complete (joined)
        dataset; its train/test split provides ``is_training``. A
        ``QualityControlDataset`` is returned unchanged (its icovs are already
        resolved, so resolving them again would rescale them twice), apart from
        an ``is_training`` override. A ``dict``, dataclass (e.g.
        ``SHEPSFDataset``) or object is read field by field.
    target_field : str, optional
        Name of the source-image field. Defaults to ``sources`` if present,
        else ``images``.
    icov_units : {"raw", "normalised"}, optional
        Units of the input ``icovs``. Default ``"raw"`` (raw stamp, with
        ``norm_factor``), as delivered by she_psf_wavediff.
    icov_fallback : {"none", "mad"}, optional
        Inverse variance for samples without one; see
        :func:`~wf_psf.data.inverse_variance.resolve_inverse_variance`.
    is_training : np.ndarray, optional
        Boolean array marking training samples. Overrides any value found in
        ``data``.
    check_units : bool, optional
        If ``True`` (default), log a warning when the background variance
        check suggests the icovs are not in the units of the sources.

    Returns
    -------
    QualityControlDataset
        Dataset ready for :meth:`QualityControlPipeline.run`.

    Raises
    ------
    KeyError
        If no source-image field is found.
    ValueError
        If per-sample arrays are not aligned with the sources.
    """
    if isinstance(data, QualityControlDataset):
        if is_training is None:
            return data
        if np.shape(is_training) != (len(data),):
            raise ValueError(
                f"is_training must have shape ({len(data)},), "
                f"got {np.shape(is_training)}."
            )
        return replace(data, is_training=np.asarray(is_training, dtype=bool))

    container = _as_container(data)
    source_field = _resolve_source_field(container, target_field)
    sources = np.asarray(container[source_field])
    if sources.ndim != 3:
        raise ValueError(f"Sources must have shape (n, H, W), got {sources.shape}.")
    n = sources.shape[0]

    def per_sample(name):
        value = container.get(name)
        if value is None:
            return None
        value = np.asarray(value)
        if value.shape[:1] != (n,):
            raise ValueError(
                f"Field '{name}' has leading dimension {value.shape[:1]}, "
                f"expected ({n},)."
            )
        return value

    masks = per_sample("masks")
    masks = np.zeros(sources.shape, dtype=bool) if masks is None else masks.astype(bool)
    if masks.shape != sources.shape:
        raise ValueError(
            f"masks have shape {masks.shape}, sources have shape {sources.shape}."
        )

    norm_factor = per_sample("norm_factor")
    raw_icovs = per_sample("icovs")

    icovs = icov_status = None
    if raw_icovs is not None or icov_fallback != "none":
        resolved = resolve_inverse_variance(
            sources=sources,
            masks=masks,
            icovs=raw_icovs,
            norm_factor=norm_factor,
            icov_units=icov_units,
            fallback=icov_fallback,
        )
        icovs, icov_status = resolved.icovs, resolved.status
        if check_units and raw_icovs is not None:
            check_inverse_variance_units(sources, resolved)
    else:
        logger.warning(
            "No icovs in the dataset and no fallback requested: inverse-variance "
            "metrics will not be available."
        )

    if is_training is None:
        is_training = per_sample("is_training")
    elif np.shape(is_training) != (n,):
        raise ValueError(
            f"is_training must have shape ({n},), got {np.shape(is_training)}."
        )
    if is_training is not None:
        is_training = np.asarray(is_training, dtype=bool)

    skip = set(_KNOWN_FIELDS) | {source_field}
    extras, metadata = {}, {}
    for key, value in container.items():
        if key in skip:
            continue
        if isinstance(value, np.ndarray) and value.shape[:1] == (n,):
            extras[key] = value
        else:
            metadata[key] = value

    return QualityControlDataset(
        sources=sources,
        masks=masks,
        positions=per_sample("positions"),
        seds=per_sample("seds"),
        icovs=icovs,
        icov_status=icov_status,
        norm_factor=norm_factor,
        is_training=is_training,
        star_centres=per_sample("star_centres"),
        extras=extras,
        metadata=metadata or None,
    )
