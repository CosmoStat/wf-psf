r"""Saved models of a training run: weights, per-star tip/tilt and choice.

A training run saves model weights in two directories:

- ``psf_model/psf_model_<model><id>_cycle<n>``: the model at the end of cycle
  ``n`` (every cycle with ``save_all_cycles``, otherwise the last one only);
- ``checkpoint/checkpoint_callback_<model><id>_cycle<n>``: the model at the
  epoch of cycle ``n`` with the lowest value of ``training_hparams.monitor``,
  over the parametric and non-parametric parts of the cycle
  (:class:`BestModelCheckpoint`).

The weights do not hold each star's tip/tilt. A ``physical_poly`` model keeps
it in its physical layer: it is first computed from the data (moment-based
centroids), then updated by the centroid refinement between cycles. So, next
to every weights file, a ``model_state_<model><id>_cycle<n>.npz`` file
(:class:`ModelState`) records the per-star tip/tilt that goes with those
weights, the star positions, and when the weights were saved.

To use a saved model later, a :class:`SavedModelSelection` says which one
(``model_save_path`` and ``saved_training_cycle``, the names used by the
metrics configuration), :func:`saved_model_paths` gives its two files, and
:func:`load_saved_model` loads both into a model built on the same stars.

:Authors: Tobias Liaudat <tobias.liaudat@cea.fr>
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os

import numpy as np
import tensorflow as tf

from wf_psf.utils.read_config import read_section

logger = logging.getLogger(__name__)

#: Weights file prefix in each saved-model directory (``model_save_path``).
WEIGHTS_PREFIX = {"psf_model": "psf_model_", "checkpoint": "checkpoint_callback_"}

#: :attr:`ModelState.part` of the weights saved at the end of a cycle.
END_OF_CYCLE = "end_of_cycle"


# --------------------------------------------------------------------------- #
# Files and per-star tip/tilt
# --------------------------------------------------------------------------- #
def saved_model_paths(
    directory, model_save_path: str, model_name: str, id_name: str, cycle: int
) -> tuple[str, str]:
    """Return the two files of a saved model: its weights and its model state.

    Parameters
    ----------
    directory : str or path-like
        The saved-model directory (``<run>/psf_model`` or ``<run>/checkpoint``).
    model_save_path : {"psf_model", "checkpoint"}
        Which kind of saved model; sets the weights file prefix.
    model_name, id_name : str
        ``model_params.model_name`` and ``id_name`` of the training config.
    cycle : int
        The training cycle (1-based).

    Returns
    -------
    weights_path : str
        Weights prefix, for ``save_weights`` and ``load_weights``, e.g.
        ``<directory>/psf_model_physical_poly_run1_cycle2``.
    state_path : str
        The :class:`ModelState` file, e.g.
        ``<directory>/model_state_physical_poly_run1_cycle2.npz``. Its name
        does not start with a weights prefix, so the patterns that find
        weights files (``psf_model*_<model>*<id>_cycle<n>*``) never match it.

    Raises
    ------
    ValueError
        If ``model_save_path`` is unknown.
    """
    if model_save_path not in WEIGHTS_PREFIX:
        raise ValueError(
            f"Unknown model_save_path '{model_save_path}'; "
            f"options: {sorted(WEIGHTS_PREFIX)}."
        )
    name = f"{model_name}{id_name}_cycle{cycle}"
    directory = os.fspath(directory)
    weights_path = os.path.join(directory, WEIGHTS_PREFIX[model_save_path] + name)
    state_path = os.path.join(directory, f"model_state_{name}.npz")
    return weights_path, state_path


def per_star_tip_tilt(psf_model) -> np.ndarray | None:
    """Return the model's per-star tip/tilt, or None if it has none.

    Parameters
    ----------
    psf_model : tf.keras.Model
        A PSF model; only ``physical_poly`` models with a per-star
        contribution (``correct_centroids``, prior or CCD misalignments) have
        one.

    Returns
    -------
    np.ndarray or None
        Tip/tilt in microns, shape ``(n_stars, 2)``, rows aligned with
        ``psf_model.positions``.
    """
    if not hasattr(type(psf_model), "tip_tilt_prior"):
        return None
    try:
        return np.asarray(psf_model.tip_tilt_prior, dtype=np.float64)
    except ValueError:  # a physical_poly model without per-star contribution
        return None


@dataclass
class ModelState:
    """What goes with a saved weights file: per-star tip/tilt and provenance.

    Attributes
    ----------
    cycle : int
        The training cycle.
    part : str
        ``"parametric"`` or ``"non-parametric"`` for a checkpoint (the part of
        the cycle that was training), :data:`END_OF_CYCLE` for the weights
        saved at the end of a cycle.
    epoch : int
        Epoch of that part (1-based); 0 at the end of a cycle.
    monitor : str
        The monitored quantity (empty at the end of a cycle).
    value : float
        Its value at that epoch (NaN at the end of a cycle).
    positions : np.ndarray
        Positions of the model's stars, shape ``(n, 2)`` (empty if the model
        has none).
    tip_tilt : np.ndarray or None
        Per-star tip/tilt in microns, shape ``(n, 2)``; None if the model has
        none.
    """

    cycle: int
    part: str
    epoch: int
    monitor: str
    value: float
    positions: np.ndarray
    tip_tilt: np.ndarray | None = None

    @classmethod
    def capture(
        cls,
        psf_model,
        cycle: int,
        part: str = END_OF_CYCLE,
        epoch: int = 0,
        monitor: str = "",
        value: float = float("nan"),
    ) -> ModelState:
        """Record the current per-star tip/tilt of a model.

        The defaults describe the weights saved at the end of a cycle.

        Parameters
        ----------
        psf_model : tf.keras.Model
            The model being saved.
        cycle : int
            The training cycle.
        part : str, optional
            The part of the cycle.
        epoch : int, optional
            The epoch of that part (1-based).
        monitor : str, optional
            The monitored quantity.
        value : float, optional
            Its value.

        Returns
        -------
        ModelState
            The state.
        """
        positions = getattr(psf_model, "positions", None)
        if positions is None:  # a model without per-star terms
            positions = np.zeros((0, 2))
        return cls(
            cycle=cycle,
            part=part,
            epoch=epoch,
            monitor=monitor,
            value=value,
            positions=np.asarray(positions, dtype=np.float32),
            tip_tilt=per_star_tip_tilt(psf_model),
        )

    def save(self, path) -> None:
        """Save the state as an ``.npz`` file (no pickled objects).

        Parameters
        ----------
        path : str or path-like
            Output file.
        """
        arrays = {
            "cycle": self.cycle,
            "part": self.part,
            "epoch": self.epoch,
            "monitor": self.monitor,
            "value": self.value,
            "positions": self.positions,
        }
        if self.tip_tilt is not None:
            arrays["tip_tilt"] = self.tip_tilt
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path) -> ModelState:
        """Read a state saved by :meth:`save`.

        Parameters
        ----------
        path : str or path-like
            The ``.npz`` file.

        Returns
        -------
        ModelState
            The state.
        """
        with np.load(path, allow_pickle=False) as data:
            return cls(
                cycle=int(data["cycle"]),
                part=str(data["part"]),
                epoch=int(data["epoch"]),
                monitor=str(data["monitor"]),
                value=float(data["value"]),
                positions=np.asarray(data["positions"]),
                tip_tilt=(
                    np.asarray(data["tip_tilt"], dtype=np.float64)
                    if "tip_tilt" in data
                    else None
                ),
            )

    def apply(self, psf_model) -> None:
        """Set the model's per-star tip/tilt to the recorded one.

        Parameters
        ----------
        psf_model : tf.keras.Model
            A model built on the same stars, in the same order.

        Raises
        ------
        ValueError
            If the model's stars are not the recorded ones, or if the state
            has a per-star tip/tilt and the model none.
        """
        if self.tip_tilt is None:
            return
        if per_star_tip_tilt(psf_model) is None:
            raise ValueError(
                "The saved model has a per-star tip/tilt but the model it is "
                "loaded into has none."
            )
        positions = np.asarray(psf_model.positions, dtype=np.float32)
        if not np.array_equal(positions, self.positions):
            raise ValueError(
                "The model was built on other stars (or another order) than "
                "the saved model: its per-star tip/tilt cannot be applied."
            )
        psf_model.set_tip_tilt_prior(self.tip_tilt)

    def describe(self) -> str:
        """Return a one-line description, for logs.

        Returns
        -------
        str
            The cycle, part, epoch and monitored value.
        """
        if self.part == END_OF_CYCLE:
            return f"end of cycle {self.cycle}"
        return (
            f"cycle {self.cycle}, {self.part} epoch {self.epoch}, "
            f"{self.monitor} = {self.value:.10g}"
        )


# --------------------------------------------------------------------------- #
# Saving during training
# --------------------------------------------------------------------------- #
def save_model(psf_model, directory, model_name: str, id_name: str, cycle: int):
    """Save the model at the end of a cycle: its weights and its model state.

    Writes the two files of :func:`saved_model_paths` (kind ``psf_model``)
    in ``directory``.

    Parameters
    ----------
    psf_model : tf.keras.Model
        The model.
    directory : str or path-like
        Output directory (the run's ``psf_model`` directory).
    model_name, id_name : str
        ``model_params.model_name`` and ``id_name`` of the training config.
    cycle : int
        The training cycle.
    """
    weights_path, state_path = saved_model_paths(
        directory, "psf_model", model_name, id_name, cycle
    )
    psf_model.save_weights(weights_path)
    ModelState.capture(psf_model, cycle).save(state_path)


class BestModelCheckpoint(tf.keras.callbacks.Callback):
    """Save the weights and per-star tip/tilt of the best epoch of a cycle.

    One instance per cycle. It tracks the lowest value of ``monitor`` over
    both parts of the cycle (parametric, then non-parametric) and, at every
    improvement, overwrites the weights at ``weights_path`` and the
    :class:`ModelState` at ``state_path``.

    Two differences with ``tf.keras.callbacks.ModelCheckpoint``: a monitored
    quantity missing from the epoch logs is an error (Keras only warns, and
    then never saves), and a non-finite value is never saved.

    Keras passes the same epoch logs to the callbacks of a list, in order, so
    a callback that adds the monitored quantity to the logs (such as
    :class:`~wf_psf.training.validation_metrics.ValidationGoodnessOfFit`)
    must come before this one.

    Parameters
    ----------
    weights_path : str
        Weights file prefix (TensorFlow checkpoint format).
    state_path : str
        The :class:`ModelState` file.
    monitor : str
        Quantity of the epoch logs to minimise (e.g. ``loss``, ``val_loss``,
        ``val_relative_model_error``).
    cycle : int
        The training cycle.

    Attributes
    ----------
    best : float
        Lowest value seen so far (``inf`` before the first epoch).
    best_state : ModelState or None
        State of the last saved epoch.
    part : str
        The part of the cycle in progress, set by the callbacks of
        :meth:`part_marker`.
    """

    def __init__(self, weights_path: str, state_path: str, monitor: str, cycle: int):
        super().__init__()
        if not monitor:
            raise ValueError(
                "The checkpoint monitor (training_hparams.monitor) is not set."
            )
        self.weights_path = weights_path
        self.state_path = state_path
        self.monitor = monitor
        self.cycle = cycle
        self.best = np.inf
        self.best_state = None
        self.part = "unknown"

    def part_marker(self, part: str) -> tf.keras.callbacks.Callback:
        """Return a callback that tells this one which part of the cycle starts.

        Keras numbers the epochs of each part from 1, so the part is needed to
        know which epoch was saved. Put the marker in the callbacks of that
        part only (``param_callback`` or ``non_param_callback`` of
        :func:`~wf_psf.training.train_utils.general_train_cycle`).

        Parameters
        ----------
        part : str
            ``"parametric"`` or ``"non-parametric"``.

        Returns
        -------
        tf.keras.callbacks.Callback
            The marker.
        """

        def start_part(logs=None):
            self.part = part

        return tf.keras.callbacks.LambdaCallback(on_train_begin=start_part)

    def on_epoch_end(self, epoch, logs=None):
        """Save the model if the monitored quantity improved.

        Parameters
        ----------
        epoch : int
            Epoch index (0-based) of the current part.
        logs : dict
            The epoch logs.

        Raises
        ------
        KeyError
            If the monitored quantity is not in the logs.
        """
        logs = logs or {}
        if self.monitor not in logs:
            raise KeyError(
                f"The checkpoint monitor '{self.monitor}' is not in the epoch "
                f"logs {sorted(logs)}."
            )
        value = float(logs[self.monitor])
        where = f"Cycle {self.cycle}, {self.part} epoch {epoch + 1}"
        if not np.isfinite(value):
            logger.warning("%s: %s = %s, not saved.", where, self.monitor, value)
            return
        if value >= self.best:
            return
        logger.info(
            "%s: %s improved from %.10g to %.10g; saving the model to %s",
            where,
            self.monitor,
            self.best,
            value,
            self.weights_path,
        )
        self.best = value
        self.model.save_weights(self.weights_path, overwrite=True)
        self.best_state = ModelState.capture(
            self.model,
            self.cycle,
            part=self.part,
            epoch=epoch + 1,
            monitor=self.monitor,
            value=value,
        )
        self.best_state.save(self.state_path)


# --------------------------------------------------------------------------- #
# Choosing and loading a saved model
# --------------------------------------------------------------------------- #
@dataclass
class SavedModelSelection:
    """Which saved model to use, e.g. for the evaluation after training.

    Attributes
    ----------
    model_save_path : {"psf_model", "checkpoint"}
        ``psf_model``: the model at the end of a cycle. ``checkpoint``: the
        model at the best epoch of a cycle (lowest ``training_hparams.monitor``).
    saved_training_cycle : int or None
        The cycle; None means the last one.
    """

    model_save_path: str = "psf_model"
    saved_training_cycle: int | None = None

    def __post_init__(self):
        """Check the values."""
        if self.model_save_path not in WEIGHTS_PREFIX:
            raise ValueError(
                f"Unknown model_save_path '{self.model_save_path}'; "
                f"options: {sorted(WEIGHTS_PREFIX)}."
            )
        cycle = self.saved_training_cycle
        # In Python a bool is an int: `true` and `false` are refused explicitly.
        if cycle is not None and (
            isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 1
        ):
            raise ValueError(
                f"saved_training_cycle must be a cycle number >= 1 or empty "
                f"(the last cycle), got {cycle!r}."
            )

    @classmethod
    def from_section(cls, section) -> SavedModelSelection:
        """Build the selection from a configuration section.

        Parameters
        ----------
        section : RecursiveNamespace, dict or None
            The section (e.g. ``evaluation``), as read from the YAML file,
            with ``model_save_path`` and ``saved_training_cycle``. Missing
            keys take their default; ``None`` (no section) selects the
            ``psf_model`` of the last cycle.

        Returns
        -------
        SavedModelSelection
            The selection.

        Raises
        ------
        ValueError
            If a key is unknown or a value is invalid.
        """
        return cls(**read_section(section, cls, "evaluation"))

    def resolve_cycle(self, total_cycles: int, save_all_cycles: bool) -> int:
        """Return the cycle, checking that the training run saves it.

        Parameters
        ----------
        total_cycles : int
            ``multi_cycle_params.total_cycles``.
        save_all_cycles : bool
            ``multi_cycle_params.save_all_cycles``.

        Returns
        -------
        int
            The cycle (1-based).

        Raises
        ------
        ValueError
            If the cycle is beyond the last one, or if it is an earlier
            ``psf_model`` cycle and ``save_all_cycles`` is off (only the last
            cycle is then saved there).
        """
        cycle = self.saved_training_cycle
        if cycle is None:
            cycle = total_cycles
        if cycle > total_cycles:
            raise ValueError(
                f"saved_training_cycle {cycle} is beyond the last cycle "
                f"({total_cycles})."
            )
        if (
            self.model_save_path == "psf_model"
            and cycle < total_cycles
            and not save_all_cycles
        ):
            raise ValueError(
                f"psf_model holds only the last cycle ({total_cycles}) unless "
                f"save_all_cycles is set; cycle {cycle} is not saved there "
                "(use model_save_path: checkpoint, or set save_all_cycles)."
            )
        return cycle


def load_saved_model(psf_model, weights_path: str, state_path: str) -> ModelState:
    """Load a saved model, weights and per-star tip/tilt, into a model.

    Parameters
    ----------
    psf_model : tf.keras.Model
        A model built on the stars of the training run, in the same order.
    weights_path, state_path : str
        The two files of the saved model (:func:`saved_model_paths`).

    Returns
    -------
    ModelState
        The state saved with the weights, now applied to the model.

    Raises
    ------
    FileNotFoundError
        If either file is missing.
    ValueError
        If the model was not built on the stars of the saved model.
    """
    if not os.path.exists(weights_path + ".index"):
        raise FileNotFoundError(f"No saved weights at {weights_path}.")
    if not os.path.exists(state_path):
        raise FileNotFoundError(
            f"No model state at {state_path}: the per-star tip/tilt that goes "
            f"with the weights {weights_path} is unknown."
        )
    psf_model.load_weights(weights_path).expect_partial()
    state = ModelState.load(state_path)
    state.apply(psf_model)
    logger.info("Loaded %s (%s).", weights_path, state.describe())
    return state
