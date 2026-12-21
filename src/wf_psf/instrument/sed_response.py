r"""Instrument response applied to the SEDs before their wavelength binning.

The polychromatic PSF of WaveDiff is a weighted sum of monochromatic PSFs,
one per wavelength bin. Without an instrument response, ``PSFSimulator``
bins the SED over the SED's own wavelength range. With a response
:math:`R(\lambda)`, each bin weight is the number of photons the instrument
detects in that bin,

.. math::

    w_k = \frac{\int_{e_k}^{e_{k+1}} f(\lambda)\, R(\lambda)\,
    \mathrm{d}\lambda}{\int_{e_0}^{e_n} f(\lambda)\, R(\lambda)\,
    \mathrm{d}\lambda},

where :math:`f` is the SED (a photon spectral density) and the :math:`n`
bins :math:`[e_k, e_{k+1}]` have equal widths and span the band where the
response reaches at least ``min_fraction`` of its peak, cut to the SED's
wavelength range.

Both :math:`f` and :math:`R` are linear between their own samples. The
integral uses the trapezoidal rule on the union of the SED wavelengths, the
response wavelengths and the bin edges, so the SED can have any sampling,
uniform or not, without resampling it to a common grid.

Two responses are available, selected by ``model_params.sed_response.source``:

- ``euclid_svo_public``: the Euclid VIS full response (PLM transmission times
  detector QE) of the SVO Filter Profile Service, shipped in
  ``wf_psf/instrument/data`` (see the README there).
- ``euclid_mdb``: the PLM transmission at one field point times the CCD QE,
  read from the Euclid Mission Database (MDB) tables. If a table is not
  found, a warning is logged and ``euclid_svo_public`` is used instead.

:Author: Tobias Liaudat <tobias.liaudat@cea.fr>

"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from importlib.resources import as_file, files
from pathlib import Path
from typing import Any, Union

import numpy as np
from scipy.integrate import cumulative_trapezoid

logger = logging.getLogger(__name__)

#: Source name of the public Euclid VIS response shipped with wf-psf.
EUCLID_SVO_PUBLIC = "euclid_svo_public"
#: Source name of the Euclid MDB tables (PLM transmission x CCD QE).
EUCLID_MDB = "euclid_mdb"
#: Valid values of ``model_params.sed_response.source``.
SED_RESPONSE_SOURCES = (EUCLID_SVO_PUBLIC, EUCLID_MDB)

#: Default fraction of the response peak that bounds the integration band.
DEFAULT_MIN_FRACTION = 0.01
#: Default PLM field point (column of the PLM transmission table).
DEFAULT_PLM_FIELD_POINT = "F2"
#: Column of the CCD QE table.
QE_COLUMN = "QE"

_EUCLID_SVO_PUBLIC_FILE = "euclid_vis_svo_public.csv"
_EUCLID_SVO_PUBLIC_DESCRIPTION = (
    "Euclid VIS full response (PLM transmission x detector QE), "
    "SVO Filter Profile Service Euclid/VIS.vis"
)

PathLike = Union[str, Path]


def read_response_table(
    path: PathLike, column: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Read a response table in the layout of the Euclid MDB CSV tables.

    The file holds comma-separated values preceded by ``#`` header lines (an
    optional byte-order mark is accepted). The column names are on the header
    line just before the ``#units`` line, and the first column is the
    wavelength, whose unit must be nm, for example::

        #100 rows 2 columns
        #lambda QE
        #units :nm %
        200.000,0.09600

    Parameters
    ----------
    path : str or pathlib.Path
        Path of the table.
    column : str, optional
        Name of the column to return. If omitted, the table must have exactly
        two columns and the second one is returned.

    Returns
    -------
    wavelength : numpy.ndarray
        Wavelengths in nm, strictly increasing.
    values : numpy.ndarray
        Values of the selected column.

    Raises
    ------
    ValueError
        If the header has no ``#units`` line or no column names before it,
        the names do not match the number of columns, the wavelength unit is
        not nm, the column is unknown, or the wavelengths are not strictly
        increasing.
    """
    path = Path(path)
    with open(path, encoding="utf-8-sig") as table_file:
        lines = [line.strip() for line in table_file if line.strip()]
    header = [line.lstrip("#").split() for line in lines if line.startswith("#")]
    data = np.loadtxt(
        [line for line in lines if not line.startswith("#")], delimiter=",", ndmin=2
    )

    # The column names are on the header line just before the '#units' line.
    units_rows = [
        i for i, row in enumerate(header) if row and row[0].lower().startswith("units")
    ]
    if not units_rows or units_rows[0] == 0:
        raise ValueError(
            f"{path}: expected a '#units' header line preceded by the column names."
        )
    names = header[units_rows[0] - 1]
    units = header[units_rows[0]][1:]
    wavelength_unit = units[0].lstrip(":").lower() if units else ""

    if len(names) != data.shape[1]:
        raise ValueError(
            f"{path}: {len(names)} column names {names} for {data.shape[1]} columns."
        )
    if wavelength_unit != "nm":
        raise ValueError(
            f"{path}: the wavelength unit must be nm, not {wavelength_unit!r}."
        )
    if column is None:
        if len(names) != 2:
            raise ValueError(
                f"{path}: {len(names)} columns {names}; name the column to read."
            )
        column = names[1]
    if column not in names[1:]:
        raise ValueError(
            f"{path}: no column {column!r}; available columns: {names[1:]}."
        )

    wavelength, values = data[:, 0], data[:, names.index(column)]
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError(f"{path}: the wavelengths must be strictly increasing.")
    return wavelength, values


def _sed_columns(sed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the wavelengths and values of an SED array, after checking them."""
    sed = np.asarray(sed, dtype=np.float64)
    if sed.ndim != 2 or sed.shape[0] < 2 or sed.shape[1] < 2:
        raise ValueError(
            f"The SED must have shape (n_samples >= 2, 2), not {sed.shape}."
        )
    wavelength, values = sed[:, 0], sed[:, 1]
    if not (np.all(np.isfinite(wavelength)) and np.all(np.isfinite(values))):
        raise ValueError("The SED must be finite.")
    if np.any(np.diff(wavelength) <= 0):
        raise ValueError("The SED wavelengths must be strictly increasing.")
    return wavelength, values


@dataclass(frozen=True, eq=False)
class SEDResponse:
    """Instrument response used to weight and bin the SEDs.

    Parameters
    ----------
    wavelength : numpy.ndarray
        Wavelengths of the response samples in nm, strictly increasing.
    response : numpy.ndarray
        Response at each wavelength, non-negative. It is linear between the
        samples and zero outside them. Only its shape matters: the binned
        weights are normalised.
    source : str
        Name of the response, e.g. ``"euclid_svo_public"``.
    description : str, optional
        Human-readable provenance.
    min_fraction : float, optional
        The integration band is where the response is at least
        ``min_fraction`` times its peak. Default 0.01.
    """

    wavelength: np.ndarray
    response: np.ndarray
    source: str
    description: str = ""
    min_fraction: float = DEFAULT_MIN_FRACTION

    def __post_init__(self):
        """Validate and freeze the response samples."""
        wavelength = np.array(self.wavelength, dtype=np.float64)
        response = np.array(self.response, dtype=np.float64)
        if wavelength.ndim != 1 or wavelength.shape != response.shape:
            raise ValueError("wavelength and response must be 1-D of equal length.")
        if len(wavelength) < 2:
            raise ValueError("The response needs at least two samples.")
        if not (np.all(np.isfinite(wavelength)) and np.all(np.isfinite(response))):
            raise ValueError("The response samples must be finite.")
        if np.any(np.diff(wavelength) <= 0):
            raise ValueError("The response wavelengths must be strictly increasing.")
        if np.any(response < 0) or response.max() <= 0:
            raise ValueError("The response must be non-negative, with a positive peak.")
        if not 0.0 < self.min_fraction < 1.0:
            raise ValueError(
                f"min_fraction must be in (0, 1), not {self.min_fraction}."
            )
        wavelength.setflags(write=False)
        response.setflags(write=False)
        object.__setattr__(self, "wavelength", wavelength)
        object.__setattr__(self, "response", response)

    @property
    def band(self) -> tuple[float, float]:
        """Return the band where the response is at least ``min_fraction`` of its peak.

        Returns
        -------
        tuple of float
            First and last response wavelength (nm) at or above the threshold.
        """
        above = np.flatnonzero(self.response >= self.min_fraction * self.response.max())
        return float(self.wavelength[above[0]]), float(self.wavelength[above[-1]])

    def bin_sed(self, sed: np.ndarray, n_bins: int) -> np.ndarray:
        """Integrate the SED times the response over equal-width wavelength bins.

        The SED values are a photon spectral density (photons per unit
        wavelength, up to a constant), linear between the SED samples. The
        ``n_bins`` bins split the response band, cut to the SED's wavelength
        range, into equal widths. The weight of each bin is the integral of
        SED x response over the bin, by the trapezoidal rule on the union of
        the SED wavelengths, the response wavelengths and the bin edges.

        Parameters
        ----------
        sed : numpy.ndarray
            Array of shape ``(n_samples, 2)``: wavelengths in nm (strictly
            increasing, any spacing) and SED values.
        n_bins : int
            Number of wavelength bins.

        Returns
        -------
        numpy.ndarray
            Array of shape ``(n_bins, 2)``: bin midpoints in nm and the bin
            weights, normalised to sum to one. Same layout as
            ``PSFSimulator.filter_SED``.

        Raises
        ------
        ValueError
            If the SED is malformed, does not overlap the response band, or
            carries no positive flux in it.

        Warns
        -----
        UserWarning
            If the SED does not cover the whole response band; the bins then
            span only the overlap.
        """
        sed_wavelength, sed_values = _sed_columns(sed)
        if int(n_bins) != n_bins or n_bins < 1:
            raise ValueError(f"n_bins must be a positive integer, not {n_bins}.")

        # Integration range: the response band, cut to the SED's wavelength range.
        band_low, band_high = self.band
        low = max(band_low, sed_wavelength[0])
        high = min(band_high, sed_wavelength[-1])
        if high <= low:
            raise ValueError(
                f"The SED ({sed_wavelength[0]:g}-{sed_wavelength[-1]:g} nm) does not"
                f" overlap the {self.source} band ({band_low:g}-{band_high:g} nm)."
            )
        if (low, high) != (band_low, band_high):
            warnings.warn(
                f"An SED does not cover the {self.source} band"
                f" ({band_low:g}-{band_high:g} nm); its wavelength bins span only"
                " the overlap.",
                stacklevel=2,
            )

        # Nodes: every SED sample, response sample and bin edge in the range, so
        # that the SED and the response are both linear between two nodes.
        edges = np.linspace(low, high, int(n_bins) + 1)
        nodes = np.unique(np.concatenate([sed_wavelength, self.wavelength, edges]))
        nodes = nodes[(nodes >= low) & (nodes <= high)]
        integrand = np.interp(nodes, sed_wavelength, sed_values) * np.interp(
            nodes, self.wavelength, self.response
        )

        # Trapezoidal rule: the integral from `low` to each node. The bin edges
        # are nodes, so each bin integral is a difference of two of its values.
        integral = cumulative_trapezoid(integrand, nodes, initial=0.0)
        weights = np.diff(np.interp(edges, nodes, integral))
        total = weights.sum()
        if not (np.isfinite(total) and total > 0):
            raise ValueError(
                f"The SED times the {self.source} response has no positive flux"
                f" in {low:g}-{high:g} nm."
            )

        midpoints = 0.5 * (edges[:-1] + edges[1:])
        return np.column_stack([midpoints, weights / total])

    @classmethod
    def euclid_svo_public(
        cls, min_fraction: float = DEFAULT_MIN_FRACTION
    ) -> SEDResponse:
        """Load the public Euclid VIS response shipped with wf-psf.

        Parameters
        ----------
        min_fraction : float, optional
            Threshold of the integration band, as a fraction of the peak.

        Returns
        -------
        SEDResponse
            The SVO ``Euclid/VIS.vis`` full response (PLM transmission x
            detector QE).
        """
        resource = files("wf_psf.instrument").joinpath("data", _EUCLID_SVO_PUBLIC_FILE)
        with as_file(resource) as path:
            wavelength, response = read_response_table(path)
        return cls(
            wavelength,
            response,
            source=EUCLID_SVO_PUBLIC,
            description=_EUCLID_SVO_PUBLIC_DESCRIPTION,
            min_fraction=min_fraction,
        )

    @classmethod
    def euclid_mdb(
        cls,
        plm_transmission_path: PathLike,
        quantum_efficiency_path: PathLike,
        field_point: str = DEFAULT_PLM_FIELD_POINT,
        min_fraction: float = DEFAULT_MIN_FRACTION,
    ) -> SEDResponse:
        """Build the response from the Euclid MDB tables: PLM transmission x CCD QE.

        Both tables are linear between their samples. The product is sampled
        on the union of their wavelengths, over the range both cover.

        Parameters
        ----------
        plm_transmission_path : str or pathlib.Path
            PLM transmission table (``PLMTransmissionVISNominalEOLCBE_*.csv``),
            one column per field point (``F1`` to ``F9``).
        quantum_efficiency_path : str or pathlib.Path
            CCD QE table (``VISCBEMeanDetectorQuantumEfficiencyNominalEOL_*.csv``),
            column ``QE``.
        field_point : str, optional
            Column of the PLM table to use. Default ``"F2"``, as SHE_PSFToolkit.
        min_fraction : float, optional
            Threshold of the integration band, as a fraction of the peak.

        Returns
        -------
        SEDResponse
            The product response.
        """
        plm_wavelength, plm = read_response_table(plm_transmission_path, field_point)
        qe_wavelength, qe = read_response_table(quantum_efficiency_path, QE_COLUMN)
        low = max(plm_wavelength[0], qe_wavelength[0])
        high = min(plm_wavelength[-1], qe_wavelength[-1])
        wavelength = np.union1d(plm_wavelength, qe_wavelength)
        wavelength = wavelength[(wavelength >= low) & (wavelength <= high)]
        response = np.interp(wavelength, plm_wavelength, plm) * np.interp(
            wavelength, qe_wavelength, qe
        )
        return cls(
            wavelength,
            response,
            source=EUCLID_MDB,
            description=(
                f"Euclid VIS PLM transmission ({Path(plm_transmission_path).name},"
                f" {field_point}) x CCD QE ({Path(quantum_efficiency_path).name})"
            ),
            min_fraction=min_fraction,
        )

    @classmethod
    def from_model_params(cls, model_params: Any) -> SEDResponse | None:
        """Build the response configured in ``model_params.sed_response``.

        Expected keys of ``sed_response``: ``enabled`` (bool), ``source``
        (``euclid_svo_public`` or ``euclid_mdb``), ``min_fraction`` (optional,
        default 0.01) and, for ``euclid_mdb``, ``plm_transmission_aux_path``,
        ``quantum_efficiency_aux_path`` and ``plm_field_point`` (optional,
        default ``F2``).

        Parameters
        ----------
        model_params : RecursiveNamespace
            Model parameters of the training configuration.

        Returns
        -------
        SEDResponse or None
            ``None`` when the block is missing or disabled: the SEDs are then
            binned over their own range, as before.

        Raises
        ------
        ValueError
            If the source is missing or unknown, or a table is malformed.

        Notes
        -----
        With ``euclid_mdb``, a table path that is not set or does not point to
        a file logs a warning and falls back to ``euclid_svo_public``.
        """
        config = getattr(model_params, "sed_response", None)
        if config is None or not getattr(config, "enabled", False):
            return None

        source = getattr(config, "source", None)
        min_fraction = getattr(config, "min_fraction", None)
        if min_fraction is None:
            min_fraction = DEFAULT_MIN_FRACTION

        if source == EUCLID_SVO_PUBLIC:
            response = cls.euclid_svo_public(min_fraction)
        elif source == EUCLID_MDB:
            tables = {
                "plm_transmission_aux_path": getattr(
                    config, "plm_transmission_aux_path", None
                ),
                "quantum_efficiency_aux_path": getattr(
                    config, "quantum_efficiency_aux_path", None
                ),
            }
            missing = [
                f"{key}={value}"
                for key, value in tables.items()
                if value is None or not Path(value).is_file()
            ]
            if missing:
                logger.warning(
                    "sed_response: Euclid MDB table(s) not found (%s); falling back"
                    " to %s.",
                    ", ".join(missing),
                    EUCLID_SVO_PUBLIC,
                )
                response = cls.euclid_svo_public(min_fraction)
            else:
                field_point = getattr(config, "plm_field_point", None)
                response = cls.euclid_mdb(
                    tables["plm_transmission_aux_path"],
                    tables["quantum_efficiency_aux_path"],
                    field_point=field_point or DEFAULT_PLM_FIELD_POINT,
                    min_fraction=min_fraction,
                )
        else:
            raise ValueError(
                f"Unknown sed_response source {source!r}; expected one of"
                f" {SED_RESPONSE_SOURCES}."
            )

        band_low, band_high = response.band
        logger.info(
            "SED response: %s, band %.1f-%.1f nm (response >= %g of its peak).",
            response.description,
            band_low,
            band_high,
            response.min_fraction,
        )
        return response
