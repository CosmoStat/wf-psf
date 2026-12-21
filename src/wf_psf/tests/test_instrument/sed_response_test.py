"""Tests of wf_psf.instrument.sed_response.

The Euclid MDB tables are not public: these tests use synthetic tables in the
same layout. The public SVO curve shipped with wf-psf is tested directly.
"""

import logging

import numpy as np
import pytest

from wf_psf.instrument.sed_response import (
    DEFAULT_MIN_FRACTION,
    EUCLID_MDB,
    EUCLID_SVO_PUBLIC,
    SEDResponse,
    read_response_table,
)
from wf_psf.psf_models import psf_models
from wf_psf.sims.psf_simulator import PSFSimulator
from wf_psf.utils.read_config import RecursiveNamespace


def write_table(path, names, units, rows, bom=False):
    """Write a table in the Euclid MDB CSV layout."""
    lines = [
        f"#{len(rows)} rows {len(names)} columns",
        "#" + " ".join(names),
        "#units " + " ".join(units),
    ]
    lines += [",".join(f"{value:.10g}" for value in row) for row in rows]
    path.write_text(("﻿" if bom else "") + "\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def mdb_tables(tmp_path):
    """Synthetic PLM (F1, F2; 1 nm, with a byte-order mark) and QE (10 nm) tables."""
    lam = np.arange(400.0, 1001.0, 1.0)
    f1 = np.where((lam >= 500) & (lam <= 900), 0.8, 0.0)
    f2 = np.where((lam >= 520) & (lam <= 880), 0.9, 0.0)
    plm = write_table(
        tmp_path / "plm.csv",
        ["lambdaVIS", "F1", "F2"],
        [":nm", "NA", "NA"],
        np.column_stack([lam, f1, f2]),
        bom=True,
    )
    lam_qe = np.arange(300.0, 1101.0, 10.0)
    qe = write_table(
        tmp_path / "qe.csv",
        ["lambda", "QE"],
        [":nm", "%"],
        np.column_stack([lam_qe, 1.0 - (lam_qe - 300.0) / 1000.0]),
    )
    return plm, qe


def flat_response(low=400.0, high=1000.0):
    """Response equal to one on [low, high]."""
    return SEDResponse([low, high], [1.0, 1.0], source="flat", min_fraction=0.5)


def linear_sed(wavelength):
    """Linear SED, f = 2 + 0.01 lambda."""
    wavelength = np.asarray(wavelength, dtype=float)
    return np.column_stack([wavelength, 2.0 + 0.01 * wavelength])


def reference_bins(sed, response, edges, step=1e-3):
    """Brute-force integral of the piecewise-linear SED x response over the bins."""
    fine = np.arange(edges[0], edges[-1] + step / 2, step)
    g = np.interp(fine, sed[:, 0], sed[:, 1]) * np.interp(
        fine, response.wavelength, response.response, left=0.0, right=0.0
    )
    cumulative = np.concatenate(([0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * step)))
    weights = np.diff(np.interp(edges, fine, cumulative))
    return weights / weights.sum()


def model_params(sed_response=None):
    """Minimal model parameters for psf_models.simPSF."""
    params = dict(
        param_hparams=RecursiveNamespace(n_zernikes=3),
        pupil_diameter=64,
        output_dim=16,
        oversampling_rate=3,
        output_Q=1,
        sed_interp_pts_per_bin=0,
        sed_extrapolate=True,
        sed_interp_kind="linear",
        sed_sigma=0,
        pix_sampling=12,
        tel_diameter=1.2,
        tel_focal_length=24.5,
        euclid_obsc=True,
        LP_filter_length=3,
    )
    if sed_response is not None:
        params["sed_response"] = RecursiveNamespace(**sed_response)
    return RecursiveNamespace(**params)


# ----------------------------------------------------------------- tables
def test_read_response_table_selects_named_column(mdb_tables):
    plm, qe = mdb_tables
    lam, f2 = read_response_table(plm, "F2")
    assert lam[0] == 400.0 and lam[-1] == 1000.0
    assert f2[lam == 700.0] == pytest.approx(0.9)
    assert f2[lam == 510.0] == 0.0
    lam_qe, values = read_response_table(qe)  # two columns: the second one
    assert values[lam_qe == 700.0] == pytest.approx(0.6)


def test_read_response_table_rejects_bad_tables(tmp_path, mdb_tables):
    plm, _ = mdb_tables
    with pytest.raises(ValueError, match="no column 'F7'"):
        read_response_table(plm, "F7")
    with pytest.raises(ValueError, match="name the column"):
        read_response_table(plm)
    rows = np.array([[0.5, 1.0], [0.6, 1.0]])
    microns = write_table(tmp_path / "um.csv", ["lambda", "T"], [":um", "NA"], rows)
    with pytest.raises(ValueError, match="must be nm"):
        read_response_table(microns)
    no_units = tmp_path / "no_units.csv"
    no_units.write_text("#lambda T\n500,1\n600,1\n")
    with pytest.raises(ValueError, match="#units"):
        read_response_table(no_units)
    rows = np.array([[600.0, 1.0], [500.0, 1.0]])
    decreasing = write_table(tmp_path / "dec.csv", ["lambda", "T"], [":nm", "NA"], rows)
    with pytest.raises(ValueError, match="strictly increasing"):
        read_response_table(decreasing)


def test_euclid_svo_public_curve():
    response = SEDResponse.euclid_svo_public()
    assert response.source == EUCLID_SVO_PUBLIC
    assert response.min_fraction == DEFAULT_MIN_FRACTION
    assert response.wavelength[0] == pytest.approx(436.919)
    assert response.wavelength[-1] == pytest.approx(986.596)
    assert response.wavelength[response.response.argmax()] == pytest.approx(640.8)
    assert response.response.max() == pytest.approx(0.7598, abs=1e-4)
    low, high = response.band
    assert 490.0 < low < 500.0 and 925.0 < high < 935.0


def test_euclid_mdb_product(mdb_tables):
    plm, qe = mdb_tables
    response = SEDResponse.euclid_mdb(plm, qe)  # field point F2 by default
    assert response.source == EUCLID_MDB
    assert response.wavelength[0] == 400.0 and response.wavelength[-1] == 1000.0
    at_700 = np.interp(700.0, response.wavelength, response.response)
    assert at_700 == pytest.approx(0.9 * 0.6)
    assert response.band == (520.0, 880.0)
    assert SEDResponse.euclid_mdb(plm, qe, field_point="F1").band == (500.0, 900.0)


def test_sed_response_validation():
    with pytest.raises(ValueError, match="non-negative"):
        SEDResponse([500.0, 600.0], [1.0, -0.1], source="bad")
    with pytest.raises(ValueError, match="strictly increasing"):
        SEDResponse([600.0, 500.0], [1.0, 1.0], source="bad")
    with pytest.raises(ValueError, match="min_fraction"):
        SEDResponse([500.0, 600.0], [1.0, 1.0], source="bad", min_fraction=0.0)


# ----------------------------------------------------------------- binning
def test_bin_sed_linear_sed_flat_response_is_exact():
    sed = linear_sed(np.arange(300.0, 1101.0, 10.0))
    binned = flat_response().bin_sed(sed, 6)
    edges = np.linspace(400.0, 1000.0, 7)
    midpoints = 0.5 * (edges[:-1] + edges[1:])
    # Integral of a linear function over a bin: width x value at the midpoint.
    expected = (2.0 + 0.01 * midpoints) / np.sum(2.0 + 0.01 * midpoints)
    np.testing.assert_allclose(binned[:, 0], midpoints)
    np.testing.assert_allclose(binned[:, 1], expected, rtol=1e-12)


def test_bin_sed_does_not_depend_on_the_sed_sampling():
    rng = np.random.default_rng(0)
    irregular = np.concatenate(([300.0], 300.0 + np.cumsum(rng.uniform(3, 17, 120))))
    irregular = np.append(irregular[irregular < 1100.0], 1100.0)
    grids = [np.arange(300.0, 1101.0, step) for step in (1.0, 10.0, 25.0)]
    response = flat_response()
    reference = response.bin_sed(linear_sed(grids[0]), 20)
    for grid in grids[1:] + [irregular]:
        np.testing.assert_allclose(
            response.bin_sed(linear_sed(grid), 20), reference, rtol=1e-12, atol=1e-15
        )


def test_bin_sed_matches_a_fine_integral():
    lam = np.arange(450.0, 951.0, 1.0)
    shape = np.clip(np.sin(np.pi * (lam - 450.0) / 500.0), 0.0, None)
    response = SEDResponse(lam, 0.8 * shape * (1.0 - 0.0004 * (lam - 450.0)), "test")
    sed_lam = np.arange(400.0, 1001.0, 10.0)
    sed = np.column_stack([sed_lam, 1.0 + 0.5 * np.cos(sed_lam / 37.0)])
    binned = response.bin_sed(sed, 20)
    low, high = response.band
    reference = reference_bins(sed, response, np.linspace(low, high, 21))
    np.testing.assert_allclose(binned[:, 1].sum(), 1.0)
    assert np.max(np.abs(binned[:, 1] - reference)) < 1e-4 * reference.max()


def test_bin_sed_partial_overlap_warns():
    sed = linear_sed(np.arange(550.0, 901.0, 10.0))
    with pytest.warns(UserWarning, match="does not cover"):
        binned = flat_response().bin_sed(sed, 7)
    np.testing.assert_allclose(binned[:, 0], np.arange(575.0, 900.0, 50.0))


def test_bin_sed_rejects_invalid_seds():
    response = flat_response()
    with pytest.raises(ValueError, match="does not overlap"):
        response.bin_sed(linear_sed([1100.0, 1200.0]), 4)
    with pytest.raises(ValueError, match="strictly increasing"):
        response.bin_sed(linear_sed([600.0, 500.0, 700.0]), 4)
    with pytest.raises(ValueError, match="shape"):
        response.bin_sed(np.ones(10), 4)
    with pytest.raises(ValueError, match="no positive flux"):
        response.bin_sed(np.column_stack([[300.0, 1100.0], [0.0, 0.0]]), 4)
    with pytest.raises(ValueError, match="positive integer"):
        response.bin_sed(linear_sed([300.0, 1100.0]), 0)


# ----------------------------------------------------------------- configuration
def test_from_model_params_disabled_or_missing():
    assert SEDResponse.from_model_params(model_params()) is None
    disabled = model_params({"enabled": False, "source": EUCLID_SVO_PUBLIC})
    assert SEDResponse.from_model_params(disabled) is None


def test_from_model_params_svo_public():
    params = model_params(
        {"enabled": True, "source": EUCLID_SVO_PUBLIC, "min_fraction": 0.05}
    )
    response = SEDResponse.from_model_params(params)
    assert response.source == EUCLID_SVO_PUBLIC
    assert response.min_fraction == 0.05


def test_from_model_params_euclid_mdb(mdb_tables):
    plm, qe = mdb_tables
    config = {
        "enabled": True,
        "source": EUCLID_MDB,
        "plm_transmission_aux_path": str(plm),
        "quantum_efficiency_aux_path": qe,  # pathlib.Path, as she_psf_wavediff resolves it
    }
    response = SEDResponse.from_model_params(model_params(config))
    assert response.source == EUCLID_MDB and response.band == (520.0, 880.0)
    config["plm_field_point"] = "F1"
    assert SEDResponse.from_model_params(model_params(config)).band == (500.0, 900.0)
    config["plm_field_point"] = "F7"
    with pytest.raises(ValueError, match="no column 'F7'"):  # no fallback
        SEDResponse.from_model_params(model_params(config))


@pytest.mark.parametrize("missing", ["absent_file", "unset"])
def test_from_model_params_euclid_mdb_falls_back(mdb_tables, tmp_path, caplog, missing):
    plm, qe = mdb_tables
    config = {
        "enabled": True,
        "source": EUCLID_MDB,
        "plm_transmission_aux_path": str(plm),
        "quantum_efficiency_aux_path": str(tmp_path / "absent.csv"),
    }
    if missing == "unset":
        del config["quantum_efficiency_aux_path"]
    with caplog.at_level(logging.WARNING, logger="wf_psf.instrument.sed_response"):
        response = SEDResponse.from_model_params(model_params(config))
    assert response.source == EUCLID_SVO_PUBLIC
    assert "falling back to euclid_svo_public" in caplog.text
    assert "quantum_efficiency_aux_path" in caplog.text


def test_from_model_params_rejects_unknown_sources():
    with pytest.raises(ValueError, match="Unknown sed_response source"):
        SEDResponse.from_model_params(model_params({"enabled": True, "source": "vis"}))
    with pytest.raises(ValueError, match="Unknown sed_response source"):
        SEDResponse.from_model_params(model_params({"enabled": True}))


# ----------------------------------------------------------------- simulator
def small_simulator(sed_response=None):
    return PSFSimulator(
        max_order=3, pupil_diameter=64, output_dim=16, sed_response=sed_response
    )


def test_psf_simulator_without_response_bins_the_sed_range():
    sed = linear_sed(np.arange(455.0, 996.0, 10.0))
    wavelength, _, _ = small_simulator().gen_SED_sampler(sed, 20)
    np.testing.assert_allclose(wavelength, PSFSimulator.filter_SED(sed, 20)[:, 0])


def test_psf_simulator_with_response_bins_sed_times_response():
    response = SEDResponse.euclid_svo_public()
    simulator = small_simulator(response)
    sed = linear_sed(np.arange(455.0, 996.0, 10.0))
    wavelength, _, _ = simulator.gen_SED_sampler(sed, 20)
    np.testing.assert_allclose(wavelength, response.bin_sed(sed, 20)[:, 0])
    feasible_wv, weights = simulator.calc_SED_wave_values(sed, 20)
    low, high = response.band
    assert np.all(feasible_wv * 1e3 > low) and np.all(feasible_wv * 1e3 < high)
    assert weights.sum() == pytest.approx(1.0)


def test_simpsf_reads_the_sed_response_block():
    assert psf_models.simPSF(model_params()).sed_response is None
    params = model_params({"enabled": True, "source": EUCLID_SVO_PUBLIC})
    simulator = psf_models.simPSF(params)
    assert isinstance(simulator.sed_response, SEDResponse)
    assert simulator.sed_response.source == EUCLID_SVO_PUBLIC
