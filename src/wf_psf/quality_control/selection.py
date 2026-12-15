r"""Star selection: label every star ``keep``, ``review`` or ``drop``.

The selection runs after the quality-control pipeline, on the diagnostics the
pipeline computed (``QualityControlResult.metrics``). It has two stages.

1. **Gates.** A gate drops every star whose diagnostic is above ``max``, or
   is NaN. Gates decide whether a star can be judged at all. For example, a
   star whose core is masked was barely compared with the model, so a low
   chi-square says nothing about it.
2. **Tails.** A tail flags the stars whose statistic is much worse than that
   of the other stars. The stars that passed every gate form the reference
   population. Each star gets the robust z-score

   .. math::

       z = \frac{x - \operatorname{median}(x_{\rm ref})}
                {1.4826\,\operatorname{MAD}(x_{\rm ref})} ,

   where :math:`x` is the log10 of the statistic, and MAD is the median
   absolute deviation over the reference stars. :math:`z` counts robust
   standard deviations above the typical star.

   - A star with :math:`z >` ``drop_z`` is dropped.
   - A star with :math:`z >` ``review_z`` is marked for review.
   - A star whose statistic is undefined (NaN, e.g. no noise model) is also
     marked for review.

   The test is one-sided: a star better than typical is always kept.

A star is ``drop`` if a gate or a tail drops it. Otherwise it is ``review`` if
a tail flags it, and ``keep`` if nothing does. ``review`` stars are kept for
training (:attr:`StarSelection.selected`), and listed for inspection.

Each star also carries the codes of the rules it broke (its *reasons*):

- the name of a gate that dropped it;
- the name of a tail that dropped it;
- ``<tail>_elevated``, marked for review by a tail;
- ``<tail>_unavailable``, statistic undefined.

A tail should score a statistic that does not depend on the brightness of the
star, such as ``matched_goodness_of_fit.relative_model_error``. When the model
error is proportional to the signal, the reduced chi-square grows as the
square of the S/N, so a tail on it would rank the stars by brightness.

The configuration is the ``selection`` section of the quality-control YAML
file. The pipeline ignores this section. A diagnostic is named
``<metric>.<diagnostic>``::

    selection:
      gates:
        mask_core:                  # masked fraction of the core
          diagnostic: pixel_mask.aperture_masked_fraction
          max: 0.5
      tails:
        model_error:
          diagnostic: matched_goodness_of_fit.relative_model_error
          log10: true               # score the log10 of the statistic (default)
          drop_z: 5.0
          review_z: 3.0             # optional
      min_reference: 20             # fewest reference stars a tail accepts

Usage::

    pipeline = QualityControlPipeline(path)
    config = SelectionConfig.from_yaml(path)  # None without a selection section
    config.validate(pipeline.config)          # the pipeline computes every diagnostic
    result = pipeline.run(dataset, provided_resources)
    selection = select_stars(result.metrics, config)
    selection.labels, selection.selected, selection.reason_strings()

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from wf_psf.quality_control.metrics.registry import build_metrics_registry
from wf_psf.utils.read_config import read_yaml

logger = logging.getLogger(__name__)

KEEP, REVIEW, DROP = "keep", "review", "drop"

#: Turns a median absolute deviation into a standard deviation, for normally
#: distributed values.
MAD_TO_SIGMA = 1.4826


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class Gate:
    """Drop every star whose diagnostic is above ``max``, or is NaN.

    Attributes
    ----------
    name : str
        Name of the gate, also the reason code of the stars it drops.
    diagnostic : str
        The diagnostic it reads, as ``"<metric>.<diagnostic>"``.
    max : float
        Largest accepted value.
    """

    name: str
    diagnostic: str
    max: float


@dataclass
class Tail:
    """Flag the stars whose statistic is far above that of the other stars.

    Attributes
    ----------
    name : str
        Name of the tail, also the reason code of the stars it drops.
    diagnostic : str
        The statistic it reads, as ``"<metric>.<diagnostic>"``.
    drop_z : float
        Drop a star whose robust z-score is above this value.
    review_z : float or None
        Mark a star for review above this value. None: no review tier.
    log10 : bool
        Score the log10 of the statistic (True) or the statistic itself.
    """

    name: str
    diagnostic: str
    drop_z: float
    review_z: float | None = None
    log10: bool = True


@dataclass
class SelectionConfig:
    """The ``selection`` section of a quality-control configuration file.

    Attributes
    ----------
    gates : list of Gate
        Applied first. Each gate drops the stars that fail it.
    tails : list of Tail
        Robust z-scores against the stars that passed every gate.
    min_reference : int
        Fewest reference stars a tail accepts.
    """

    gates: list[Gate]
    tails: list[Tail]
    min_reference: int = 20

    @classmethod
    def from_dict(cls, section: dict) -> SelectionConfig:
        """Build the configuration from the ``selection`` section, as read from YAML.

        Raises
        ------
        ValueError
            If a key is unknown or missing, a diagnostic is not named
            ``<metric>.<diagnostic>``, ``review_z`` is not below ``drop_z``,
            two rules have the same name, or there is no rule at all.
        """
        _check_keys(section, {"gates", "tails", "min_reference"}, set(), "selection")

        gates = []
        for name, entry in (section.get("gates") or {}).items():
            where = f"selection gate '{name}'"
            _check_keys(entry, {"diagnostic", "max"}, {"diagnostic", "max"}, where)
            _check_diagnostic_name(entry["diagnostic"], where)
            gates.append(Gate(name, entry["diagnostic"], float(entry["max"])))

        tails = []
        for name, entry in (section.get("tails") or {}).items():
            where = f"selection tail '{name}'"
            allowed = {"diagnostic", "drop_z", "review_z", "log10"}
            _check_keys(entry, allowed, {"diagnostic", "drop_z"}, where)
            _check_diagnostic_name(entry["diagnostic"], where)
            review_z = entry.get("review_z")
            tail = Tail(
                name,
                entry["diagnostic"],
                drop_z=float(entry["drop_z"]),
                review_z=None if review_z is None else float(review_z),
                log10=entry.get("log10", True),
            )
            if tail.review_z is not None and tail.review_z >= tail.drop_z:
                raise ValueError(f"{where}: `review_z` must be smaller than `drop_z`.")
            tails.append(tail)

        names = [rule.name for rule in gates + tails]
        if not names:
            raise ValueError("The selection section has no gate and no tail.")
        if len(set(names)) < len(names):
            raise ValueError(f"Selection gates and tails need distinct names: {names}.")

        return cls(gates, tails, int(section.get("min_reference", 20)))

    @classmethod
    def from_yaml(cls, path: str | Path) -> SelectionConfig | None:
        """Read the ``selection`` section of a quality-control YAML file.

        Return None if the file has no ``selection`` section.
        """
        section = (read_yaml(path) or {}).get("selection")
        return None if section is None else cls.from_dict(section)

    def validate(self, qc_config) -> None:
        """Check that the pipeline computes every diagnostic the selection reads.

        Parameters
        ----------
        qc_config : QualityControlConfig
            The pipeline configuration, loaded from the same file
            (``QualityControlPipeline.config``).

        Raises
        ------
        ValueError
            If a metric is not enabled, or does not provide the diagnostic.
        """
        registry = build_metrics_registry()
        for rule in self.gates + self.tails:
            metric, diagnostic = rule.diagnostic.split(".")
            metric_config = qc_config.metrics.get(metric)
            if metric_config is None or not metric_config.enabled:
                raise ValueError(
                    f"The selection reads '{rule.diagnostic}', but metric '{metric}' "
                    "is not enabled in the quality-control configuration."
                )
            available = registry.get(metric).diagnostics
            if diagnostic not in available:
                raise ValueError(
                    f"Metric '{metric}' does not provide diagnostic '{diagnostic}' "
                    f"(available: {sorted(available)})."
                )


def _check_keys(entry: dict, allowed: set, required: set, where: str) -> None:
    """Raise a ValueError if ``entry`` has an unknown key or lacks a required one."""
    unknown = set(entry) - allowed
    if unknown:
        raise ValueError(
            f"{where}: unknown key(s) {sorted(unknown)}; allowed: {sorted(allowed)}."
        )
    missing = required - set(entry)
    if missing:
        raise ValueError(f"{where}: missing key(s) {sorted(missing)}.")


def _check_diagnostic_name(name: str, where: str) -> None:
    """Raise a ValueError if ``name`` is not ``"<metric>.<diagnostic>"``."""
    parts = str(name).split(".")
    if len(parts) != 2 or "" in parts:
        raise ValueError(
            f"{where}: the diagnostic must be named '<metric>.<diagnostic>', "
            f"got {name!r}."
        )


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class TailBaseline:
    """Typical value and spread of a tail's statistic over the reference stars.

    Attributes
    ----------
    location : float
        Median of the scored statistic (of its log10 if the tail sets ``log10``).
    scale : float
        1.4826 times its median absolute deviation: a robust standard deviation.
    n_reference : int
        Number of reference stars: they passed every gate, and their statistic
        is defined.
    drop_threshold : float
        Value of the statistic, in its own units, above which a star is dropped.
    review_threshold : float or None
        Value of the statistic above which a star is marked for review.
    """

    location: float
    scale: float
    n_reference: int
    drop_threshold: float
    review_threshold: float | None


@dataclass
class StarSelection:
    """Result of :func:`select_stars`. Every array has one entry per star.

    Attributes
    ----------
    labels : np.ndarray
        ``"keep"``, ``"review"`` or ``"drop"``.
    reasons : dict[str, np.ndarray]
        For each reason code, True for the stars it applies to.
    scores : dict[str, np.ndarray]
        Robust z-score of each tail; NaN where the statistic is undefined.
        The stars dropped by a gate are scored too, for reporting, but the
        tail does not label them.
    baselines : dict[str, TailBaseline]
        Median, spread and thresholds of each tail.
    reference : np.ndarray
        True for the stars that passed every gate.
    """

    labels: np.ndarray
    reasons: dict[str, np.ndarray]
    scores: dict[str, np.ndarray]
    baselines: dict[str, TailBaseline]
    reference: np.ndarray

    @property
    def selected(self) -> np.ndarray:
        """True for the stars to train on: ``keep`` and ``review``."""
        return self.labels != DROP

    def reason_strings(self) -> np.ndarray:
        """Return the reason codes of each star, joined by ``;`` (empty if none)."""
        strings = []
        for star in range(len(self.labels)):
            codes = [code for code, applies in self.reasons.items() if applies[star]]
            strings.append(";".join(codes))
        return np.array(strings, dtype=object)

    def counts(self) -> dict[str, int]:
        """Return the number of stars per label, then per reason code."""
        counts = {
            label: int(np.sum(self.labels == label)) for label in (KEEP, REVIEW, DROP)
        }
        for code, applies in self.reasons.items():
            counts[code] = int(np.sum(applies))
        return counts

    def to_dict(self) -> dict[str, np.ndarray]:
        """Return the result as flat arrays, for example for ``np.savez``.

        The keys are ``label``, ``selected``, ``reference``, ``reason__<code>``,
        ``robust_z__<tail>`` and ``baseline__<tail>__<field>``.
        """
        out = {
            "label": np.asarray(self.labels, dtype=str),
            "selected": self.selected,
            "reference": self.reference,
        }
        for code, applies in self.reasons.items():
            out[f"reason__{code}"] = applies
        for tail_name, z in self.scores.items():
            out[f"robust_z__{tail_name}"] = z
        for tail_name, baseline in self.baselines.items():
            for field_name, value in asdict(baseline).items():
                out[f"baseline__{tail_name}__{field_name}"] = np.asarray(
                    np.nan if value is None else value
                )
        return out


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def select_stars(
    metrics: dict[str, dict[str, np.ndarray]], config: SelectionConfig
) -> StarSelection:
    """Label every star ``keep``, ``review`` or ``drop``.

    The rules are described in the module docstring.

    Parameters
    ----------
    metrics : dict[str, dict[str, np.ndarray]]
        Diagnostics by metric name and diagnostic name, one value per star
        (``QualityControlResult.metrics``).
    config : SelectionConfig
        The selection configuration.

    Returns
    -------
    StarSelection
        Labels, reasons, robust z-scores and baselines.

    Raises
    ------
    ValueError
        If a diagnostic is missing from ``metrics``, or if a tail has fewer than
        ``config.min_reference`` reference stars or no spread among them.
    """
    # Number of stars, from the first diagnostic the selection reads.
    first_rule = (config.gates + config.tails)[0]
    n_stars = len(_get_diagnostic(metrics, first_rule.diagnostic))
    reasons = {}
    dropped = np.zeros(n_stars, dtype=bool)
    review = np.zeros(n_stars, dtype=bool)

    # 1. Gates. A NaN value fails too, because `NaN <= max` is False.
    for gate in config.gates:
        value = _get_diagnostic(metrics, gate.diagnostic)
        reasons[gate.name] = ~(value <= gate.max)
        dropped |= reasons[gate.name]
    reference = ~dropped  # the stars that passed every gate

    # 2. Tails: robust z-score against the reference stars.
    scores, baselines = {}, {}
    for tail in config.tails:
        x = _get_diagnostic(metrics, tail.diagnostic)
        if tail.log10:
            # log10(0) = -inf: the best possible score, the star is kept.
            # log10 of a negative value is NaN: undefined.
            with np.errstate(divide="ignore", invalid="ignore"):
                x = np.log10(x)
        defined = ~np.isnan(x)
        reference_values = x[reference & defined]
        location, scale = _median_and_robust_sigma(
            reference_values, tail.name, config.min_reference
        )
        z = (x - location) / scale

        too_high = reference & (z > tail.drop_z)
        if tail.review_z is None:
            elevated = np.zeros(n_stars, dtype=bool)
        else:
            elevated = reference & (z > tail.review_z) & ~too_high
        unavailable = reference & ~defined

        reasons[tail.name] = too_high
        reasons[f"{tail.name}_elevated"] = elevated
        reasons[f"{tail.name}_unavailable"] = unavailable
        dropped |= too_high
        review |= elevated | unavailable

        scores[tail.name] = z
        baselines[tail.name] = TailBaseline(
            location=location,
            scale=scale,
            n_reference=len(reference_values),
            drop_threshold=_threshold(tail.drop_z, location, scale, tail.log10),
            review_threshold=(
                None
                if tail.review_z is None
                else _threshold(tail.review_z, location, scale, tail.log10)
            ),
        )

    # 3. Labels: drop wins over review, review over keep.
    labels = np.where(dropped, DROP, np.where(review, REVIEW, KEEP))
    selection = StarSelection(labels, reasons, scores, baselines, reference)
    counts = selection.counts()
    logger.info("Star selection: %s.", ", ".join(f"{k} {v}" for k, v in counts.items()))
    return selection


def _get_diagnostic(metrics: dict, name: str) -> np.ndarray:
    """Return the diagnostic ``"<metric>.<diagnostic>"`` as a float array."""
    metric, diagnostic = name.split(".")
    if diagnostic not in metrics.get(metric, {}):
        raise ValueError(
            f"The selection reads '{name}', which the quality-control result does "
            f"not contain: enable metric '{metric}'."
        )
    return np.asarray(metrics[metric][diagnostic], dtype=float)


def _median_and_robust_sigma(
    values: np.ndarray, tail_name: str, min_reference: int
) -> tuple[float, float]:
    """Return the median and 1.4826 times the median absolute deviation.

    ``values`` may hold ``-inf`` (a zero statistic on a log scale). It then
    counts as the lowest value.
    """
    if len(values) < min_reference:
        raise ValueError(
            f"Selection tail '{tail_name}': {len(values)} reference stars (passed "
            f"every gate, statistic defined); at least {min_reference} are needed "
            "(`min_reference`)."
        )
    location = np.median(values)
    if not np.isfinite(location):
        raise ValueError(
            f"Selection tail '{tail_name}': the median is not finite (most "
            "reference stars have a zero statistic on a log scale)."
        )
    scale = MAD_TO_SIGMA * np.median(np.abs(values - location))
    if not scale > 0:
        raise ValueError(
            f"Selection tail '{tail_name}': the reference stars have no spread "
            "(most of them have the same value)."
        )
    return float(location), float(scale)


def _threshold(z: float, location: float, scale: float, log10: bool) -> float:
    """Return the value of the statistic, in its own units, at robust z-score ``z``."""
    value = location + z * scale
    return float(10**value) if log10 else float(value)
