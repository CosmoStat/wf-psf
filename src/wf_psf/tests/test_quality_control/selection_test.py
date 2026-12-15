"""Unit tests for the robust star selection (mask gates, robust tails, labels).

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

import numpy as np
import pytest
import yaml

from wf_psf.inference.star_matching import MatchingResult
from wf_psf.quality_control.config import QualityControlConfig, QualityMetricConfig
from wf_psf.quality_control.metrics.matched_goodness_of_fit import DEFAULT_RESOURCE
from wf_psf.quality_control.pipeline import QualityControlPipeline
from wf_psf.quality_control.selection import (
    DROP,
    KEEP,
    REVIEW,
    SelectionConfig,
    select_stars,
)
from wf_psf.tests.test_quality_control.test_utils import PSFDataset

RECIPE = {
    "gates": {
        "mask_core": {"diagnostic": "pixel_mask.aperture_masked_fraction", "max": 0.5},
        "mask_model_flux": {
            "diagnostic": "matched_goodness_of_fit.model_flux_masked_fraction",
            "max": 0.2,
        },
        "mask_global": {"diagnostic": "pixel_mask.total_masked_fraction", "max": 0.5},
    },
    "tails": {
        "chi2_tail": {
            "diagnostic": "matched_goodness_of_fit.reduced_chi2",
            "drop_z": 5.0,
            "review_z": 3.0,
        }
    },
    "min_reference": 20,
}
CONFIG = SelectionConfig.from_dict(RECIPE)


def _metrics(n=200, seed=0):
    """Diagnostics of a clean population: log10 chi2 ~ N(1, 0.2), small masks."""
    rng = np.random.default_rng(seed)
    return {
        "pixel_mask": {
            "aperture_masked_fraction": np.zeros(n),
            "total_masked_fraction": np.full(n, 0.02),
        },
        "matched_goodness_of_fit": {
            "model_flux_masked_fraction": np.full(n, 0.01),
            "reduced_chi2": 10 ** rng.normal(1.0, 0.2, n),
        },
    }


def _robust(x):
    """Median and 1.4826 MAD."""
    location = np.median(x)
    return location, 1.4826 * np.median(np.abs(x - location))


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
def test_config_from_dict():
    assert [g.name for g in CONFIG.gates] == [
        "mask_core",
        "mask_model_flux",
        "mask_global",
    ]
    assert CONFIG.gates[0].diagnostic == "pixel_mask.aperture_masked_fraction"
    assert CONFIG.gates[0].max == 0.5
    (tail,) = CONFIG.tails
    assert tail.diagnostic == "matched_goodness_of_fit.reduced_chi2"
    assert (tail.drop_z, tail.review_z, tail.log10) == (5.0, 3.0, True)
    assert CONFIG.min_reference == 20


def _with(path, value):
    """RECIPE with the entry at ``path`` (tuple of keys) replaced or removed."""
    cfg = yaml.safe_load(yaml.safe_dump(RECIPE, sort_keys=False))
    node = cfg
    for key in path[:-1]:
        node = node[key]
    if value is _REMOVE:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return cfg


_REMOVE = object()


@pytest.mark.parametrize(
    ("path", "value", "match"),
    [
        (("extra",), 1, "unknown key"),
        (("gates", "mask_core", "operator"), "<", "unknown key"),
        (("gates", "mask_core", "max"), _REMOVE, "missing key"),
        (("tails", "chi2_tail", "drop_z"), _REMOVE, "missing key"),
        (("gates", "mask_core", "diagnostic"), "pixel_mask", "<metric>"),
        (("tails", "chi2_tail", "review_z"), 5.0, "smaller than"),
        (
            ("gates", "chi2_tail"),
            {"diagnostic": "pixel_mask.total_masked_fraction", "max": 1.0},
            "distinct names",
        ),
    ],
)
def test_config_rejects_invalid_entries(path, value, match):
    with pytest.raises(ValueError, match=match):
        SelectionConfig.from_dict(_with(path, value))


def test_from_yaml_reads_the_selection_section(tmp_path):
    path = tmp_path / "qc.yaml"
    path.write_text(
        yaml.safe_dump({"metrics": {}, "selection": RECIPE}, sort_keys=False)
    )
    assert SelectionConfig.from_yaml(path) == CONFIG
    path.write_text(yaml.safe_dump({"metrics": {}}, sort_keys=False))
    assert SelectionConfig.from_yaml(path) is None


def test_validate_against_the_pipeline_configuration():
    cfg = CONFIG
    metrics = {
        "pixel_mask": QualityMetricConfig(enabled=True),
        "matched_goodness_of_fit": QualityMetricConfig(enabled=True),
    }
    cfg.validate(QualityControlConfig(metrics=metrics))
    with pytest.raises(ValueError, match="not enabled"):
        cfg.validate(
            QualityControlConfig(metrics={"pixel_mask": metrics["pixel_mask"]})
        )
    disabled = {**metrics, "pixel_mask": QualityMetricConfig(enabled=False)}
    with pytest.raises(ValueError, match="not enabled"):
        cfg.validate(QualityControlConfig(metrics=disabled))
    typo = _with(("gates", "mask_core", "diagnostic"), "pixel_mask.core_fraction")
    with pytest.raises(ValueError, match="does not provide"):
        SelectionConfig.from_dict(typo).validate(QualityControlConfig(metrics=metrics))


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def test_clean_population_is_kept():
    sel = select_stars(_metrics(), CONFIG)
    assert set(sel.labels) <= {KEEP, REVIEW}
    assert sel.reference.all() and sel.selected.all()
    assert sel.counts()[DROP] == 0


def test_gates_drop_with_one_reason_each():
    m = _metrics()
    m["pixel_mask"]["aperture_masked_fraction"][[0, 1]] = [0.75, 0.5]  # 0.5 passes
    m["matched_goodness_of_fit"]["model_flux_masked_fraction"][[0, 2]] = 0.3
    m["pixel_mask"]["total_masked_fraction"][3] = np.nan  # undefined: fails
    sel = select_stars(m, CONFIG)
    np.testing.assert_array_equal(sel.labels[:5], [DROP, KEEP, DROP, DROP, KEEP])
    assert sel.reason_strings()[0] == "mask_core;mask_model_flux"
    assert sel.reason_strings()[2] == "mask_model_flux"
    assert sel.reason_strings()[3] == "mask_global"
    np.testing.assert_array_equal(sel.reference[:5], [False, True, False, False, True])


def test_baseline_uses_only_the_stars_that_passed_the_gates():
    m = _metrics()
    chi2 = m["matched_goodness_of_fit"]["reduced_chi2"]
    gated = np.arange(60)  # 30 % of the stars: masked cores with a huge chi2
    m["pixel_mask"]["aperture_masked_fraction"][gated] = 1.0
    chi2[gated] = 1e6
    sel = select_stars(m, CONFIG)
    base = sel.baselines["chi2_tail"]
    location, scale = _robust(np.log10(chi2[60:]))
    assert base.n_reference == 140
    np.testing.assert_allclose([base.location, base.scale], [location, scale])
    # Against all stars, the gated ones would shift the baseline.
    assert abs(_robust(np.log10(chi2))[0] - location) > 0.1
    # Gated stars are scored for reporting, but carry only their gate reason.
    assert np.all(sel.scores["chi2_tail"][gated] > 5)
    assert not sel.reasons["chi2_tail"][gated].any()


def test_tail_thresholds_and_review_tier():
    m = _metrics()
    chi2 = m["matched_goodness_of_fit"]["reduced_chi2"]
    location, scale = _robust(np.log10(chi2))
    chi2[0] = 10 ** (
        location + 6 * scale
    )  # beyond drop_z: shifts the baseline a little
    sel = select_stars(m, CONFIG)
    base = sel.baselines["chi2_tail"]
    z = sel.scores["chi2_tail"]
    np.testing.assert_allclose(z, (np.log10(chi2) - base.location) / base.scale)
    np.testing.assert_allclose(
        base.drop_threshold, 10 ** (base.location + 5 * base.scale)
    )
    np.testing.assert_allclose(
        base.review_threshold, 10 ** (base.location + 3 * base.scale)
    )
    np.testing.assert_array_equal(sel.labels == DROP, z > 5)
    np.testing.assert_array_equal(sel.labels == REVIEW, (z > 3) & (z <= 5))
    assert sel.labels[0] == DROP and sel.reason_strings()[0] == "chi2_tail"
    elevated = np.flatnonzero(sel.labels == REVIEW)
    assert all(sel.reason_strings()[i] == "chi2_tail_elevated" for i in elevated)
    # The tail is one-sided: very good fits are kept.
    assert np.all(sel.labels[z < -3] == KEEP)


def test_undefined_statistic_is_reviewed_not_dropped():
    m = _metrics()
    chi2 = m["matched_goodness_of_fit"]["reduced_chi2"]
    chi2[[0, 1]] = np.nan  # no noise model
    m["pixel_mask"]["aperture_masked_fraction"][1] = 1.0  # and a masked core
    chi2[2] = -1.0  # log10 undefined
    sel = select_stars(m, CONFIG)
    np.testing.assert_array_equal(sel.labels[:3], [REVIEW, DROP, REVIEW])
    assert sel.reason_strings()[0] == "chi2_tail_unavailable"
    assert sel.reason_strings()[1] == "mask_core"
    np.testing.assert_array_equal(sel.selected[:3], [True, False, True])
    assert np.isnan(sel.scores["chi2_tail"][:3]).all()


def test_zero_statistic_is_the_best_score_on_a_log_scale():
    """A zero statistic (e.g. a residual consistent with noise) scores -inf."""
    m = _metrics()
    chi2 = m["matched_goodness_of_fit"]["reduced_chi2"]
    chi2[:3] = 0.0
    sel = select_stars(m, CONFIG)
    assert np.all(sel.labels[:3] == KEEP)
    assert np.all(sel.scores["chi2_tail"][:3] == -np.inf)
    # The zeros count as the lowest reference values.
    x = np.log10(np.where(chi2 > 0, chi2, 1e-300))
    location, scale = _robust(x)
    assert sel.baselines["chi2_tail"].location == pytest.approx(location)
    assert sel.baselines["chi2_tail"].scale == pytest.approx(scale)
    assert sel.baselines["chi2_tail"].n_reference == 200


def test_linear_tail_without_review_tier():
    cfg = _with(("tails", "chi2_tail", "log10"), False)
    del cfg["tails"]["chi2_tail"]["review_z"]
    m = _metrics()
    chi2 = m["matched_goodness_of_fit"]["reduced_chi2"]
    sel = select_stars(m, SelectionConfig.from_dict(cfg))
    location, scale = _robust(chi2)
    np.testing.assert_allclose(sel.scores["chi2_tail"], (chi2 - location) / scale)
    assert sel.baselines["chi2_tail"].review_threshold is None
    assert not sel.reasons["chi2_tail_elevated"].any()


def test_outputs():
    m = _metrics()
    m["pixel_mask"]["aperture_masked_fraction"][0] = 1.0
    sel = select_stars(m, CONFIG)
    counts = sel.counts()
    assert counts[KEEP] + counts[REVIEW] + counts[DROP] == len(sel.labels) == 200
    assert counts["mask_core"] == 1
    assert list(sel.reasons) == [
        "mask_core",
        "mask_model_flux",
        "mask_global",
        "chi2_tail",
        "chi2_tail_elevated",
        "chi2_tail_unavailable",
    ]
    out = sel.to_dict()
    assert out["label"][0] == DROP and not out["selected"][0]
    assert {"reason__mask_core", "robust_z__chi2_tail"} <= set(out)
    assert float(out["baseline__chi2_tail__n_reference"]) == 199


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"min_reference": 250}, "reference stars"),
        ({"constant": True}, "no spread"),
        ({"mostly_zero": True}, "median is not finite"),
        ({"drop": "matched_goodness_of_fit"}, "enable metric"),
    ],
)
def test_selection_errors(change, match):
    m = _metrics()
    cfg = yaml.safe_load(yaml.safe_dump(RECIPE, sort_keys=False))
    if "min_reference" in change:
        cfg["min_reference"] = change["min_reference"]
    if change.get("constant"):
        m["matched_goodness_of_fit"]["reduced_chi2"][:] = 2.0
    if change.get("mostly_zero"):
        m["matched_goodness_of_fit"]["reduced_chi2"][:150] = 0.0
    if "drop" in change:
        del m[change["drop"]]
    with pytest.raises(ValueError, match=match):
        select_stars(m, SelectionConfig.from_dict(cfg))


def test_empty_configuration_raises():
    with pytest.raises(ValueError, match="no gate and no tail"):
        SelectionConfig.from_dict({})


# --------------------------------------------------------------------------- #
# With the quality-control pipeline
# --------------------------------------------------------------------------- #
def test_pipeline_ignores_the_section_and_feeds_the_selection(tmp_path):
    """The pipeline loads a YAML with a `selection` section; its metrics feed it."""
    n = 30
    rng = np.random.default_rng(1)
    yy, xx = np.indices((32, 32))
    core = np.exp(-((yy - 15.5) ** 2 + (xx - 15.5) ** 2) / 4.0)
    stamps = np.repeat((core / core.sum())[None], n, axis=0)
    reduced = 10 ** rng.normal(0.5, 0.1, n)
    reduced[1] = 1e3  # a bad fit
    dof = np.full(n, 1021)
    result = MatchingResult(
        stamps=stamps,
        flux=np.ones(n),
        zeta=np.zeros((n, 2)),
        zeta_init=np.zeros((n, 2)),
        chi2=reduced * dof,
        n_valid=dof + 3,
        dof=dof,
        reduced_chi2=reduced,
        p_value=np.full(n, 0.5),
        sigma=np.full((n, 3), 0.01),
        n_iter=np.full(n, 3),
        converged=np.ones(n, dtype=bool),
        fitted=np.ones(n, dtype=bool),
        noise_model=np.ones(n, dtype=bool),
        method="exact",
    )
    dataset = PSFDataset(n_src=n)
    dataset.masks[0, 14:18, 14:18] = True  # masked core
    config = {
        "resources": {"star_matching": {"default": {}}},
        "metrics": {
            "pixel_mask": {
                "enabled": True,
                "params": {
                    "aperture": {
                        "type": "circular",
                        "centre": "stamp_centre",
                        "radius": 2.0,
                        "unit": "pixel",
                    }
                },
            },
            "matched_goodness_of_fit": {
                "enabled": True,
                "required_resources": ["star_matching.default"],
                "params": {},
            },
        },
        "selection": {**RECIPE, "min_reference": 10},
    }
    path = tmp_path / "qc.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    pipeline = QualityControlPipeline(path)
    selection_config = SelectionConfig.from_yaml(path)
    selection_config.validate(pipeline.config)
    qc = pipeline.run(dataset, provided_resources={DEFAULT_RESOURCE: result})
    assert qc.valid_mask.all()  # no rejection policy configured
    sel = select_stars(qc.metrics, selection_config)
    assert sel.labels[0] == DROP
    assert sel.reason_strings()[0] == "mask_core;mask_model_flux"
    assert sel.labels[1] == DROP and sel.reason_strings()[1] == "chi2_tail"
    assert sel.counts()[DROP] == 2 and sel.baselines["chi2_tail"].n_reference == n - 1
