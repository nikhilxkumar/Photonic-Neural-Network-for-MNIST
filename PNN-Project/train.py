"""Train, save and load PNN runs.

A run is a folder with three files: ``config.json`` (the RunConfig), ``history.csv`` (one row per epoch)
and ``best.weights.h5`` (weights at the best validation accuracy). Models trained with ``train`` and the
trained models shipped in ``experiments/`` have exactly this layout, and ``load`` reads both.
"""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
from tensorflow import keras

import pnn

EXPERIMENTS = pnn.ROOT / "experiments"  # trained models that ship with the project (read only)
RUNS = pnn.ROOT / "runs"  # models trained from the notebook
CONFIG_FILE, HISTORY_FILE, WEIGHTS_FILE = "config.json", "history.csv", "best.weights.h5"


@dataclass
class Run:
    """A trained model with everything needed to analyse it."""

    path: Path
    cfg: pnn.RunConfig
    history: dict[str, list[float]]  # Keras history; epochs are 1, 2, ...
    model: keras.Sequential  # PNN with the best weights loaded
    observables: keras.Model  # x -> (q, P_plane), shares the layers of ``model``
    trainer: keras.Model  # compiled object used for training; ``trainer.evaluate`` gives the training loss
    detector: np.ndarray  # (10, N, N) detector regions
    params: dict  # derived geometry (see pnn.optical_parameters)

    @property
    def best_epoch(self) -> int:
        """1-based epoch with the highest validation accuracy (the epoch of the saved weights)."""
        return int(np.argmax(self.history["val_accuracy"])) + 1

    @property
    def best_val_accuracy(self) -> float:
        """Highest validation accuracy reached during training."""
        return float(max(self.history["val_accuracy"]))


def write_run(path: Path, cfg: pnn.RunConfig, history: dict[str, list[float]]) -> None:
    """Write ``config.json`` and ``history.csv`` (the weights are saved during training)."""
    path.mkdir(parents=True, exist_ok=True)
    (path / CONFIG_FILE).write_text(json.dumps(asdict(cfg), indent=2) + "\n", encoding="utf-8")
    with (path / HISTORY_FILE).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", *history])
        for epoch, row in enumerate(zip(*history.values()), start=1):
            writer.writerow([epoch, *row])


def read_history(path: Path) -> dict[str, list[float]]:
    """History of a run folder as ``{metric: [value per epoch]}`` (without the epoch column)."""
    with (Path(path) / HISTORY_FILE).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {key: [float(row[key]) for row in rows] for key in rows[0] if key != "epoch"}


def new_run_dir(cfg: pnn.RunConfig, root: Path = RUNS) -> Path:
    """``<root>/<name>_<timestamp>``; the timestamp keeps trainings of the same configuration apart."""
    return Path(root) / f"{cfg.name}_{datetime.now():%Y%m%d-%H%M%S}"


def _build(cfg: pnn.RunConfig):
    """Untrained model plus its compiled trainer: ``(model, trainer, observables, detector, params)``."""
    model, detector, params = pnn.build_model(cfg)
    trainer, observables = pnn.build_trainer(cfg, model, detector, params["delta_rho"])
    return model, trainer, observables, detector, params


def train(cfg: pnn.RunConfig, out_dir: Path | None = None, verbose: int = 1) -> Run:
    """Train one model, save it in ``out_dir`` (default: a new folder in ``runs/``) and return it.

    The best weights (by validation accuracy) are saved during training and restored at the end.

    Args:
        cfg: Model and training configuration.
        out_dir: Empty or missing folder for the run files.
        verbose: Keras verbosity (0 silent, 1 progress bar, 2 one line per epoch).

    Raises:
        FileExistsError: If ``out_dir`` already contains files.
        RuntimeError: If no finite validation accuracy was recorded (e.g. the training diverged).
    """
    out_dir = Path(out_dir) if out_dir is not None else new_run_dir(cfg)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Run folder is not empty: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    keras.backend.clear_session()  # drop layers of earlier models so names and memory do not accumulate
    pnn.set_seeds(cfg.seed)
    model, trainer, observables, detector, params = _build(cfg)
    data = pnn.load_mnist(cfg.data_mode, cfg.seed)

    best = pnn.SaveBestBaseWeights(model, out_dir / WEIGHTS_FILE)
    history = trainer.fit(
        *data["train"],
        validation_data=data["val"],
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        shuffle=True,
        callbacks=[best, keras.callbacks.TerminateOnNaN()],
        verbose=verbose,
    ).history
    if best.best_epoch is None:
        raise RuntimeError("No finite validation accuracy was recorded; no weights were saved.")
    history = {key: [float(value) for value in values] for key, values in history.items()}  # plain floats
    write_run(out_dir, cfg, history)
    model.load_weights(out_dir / WEIGHTS_FILE)  # go back from the last epoch to the best one
    return Run(out_dir, cfg, history, model, observables, trainer, detector, params)


def read_config(path: Path | str) -> pnn.RunConfig:
    """The RunConfig stored in a run folder."""
    return pnn.RunConfig(**json.loads((Path(path) / CONFIG_FILE).read_text(encoding="utf-8")))


def load(path: Path | str) -> Run:
    """Rebuild a trained model from its run folder."""
    path = Path(path)
    cfg = read_config(path)
    keras.backend.clear_session()
    model, detector, params = pnn.build_model(cfg)
    model.load_weights(path / WEIGHTS_FILE)  # before compiling: the file also holds optimizer state
    trainer, observables = pnn.build_trainer(cfg, model, detector, params["delta_rho"])
    return Run(path, cfg, read_history(path), model, observables, trainer, detector, params)


def list_runs(*roots: Path) -> list[Path]:
    """Complete run folders found in ``roots`` (default: ``experiments/`` and ``runs/``).

    A folder counts as complete only if it has the config, history and weights files.
    """
    found = []
    for root in roots or (EXPERIMENTS, RUNS):
        for path in sorted(Path(root).iterdir()) if Path(root).is_dir() else []:
            if all((path / name).is_file() for name in (CONFIG_FILE, HISTORY_FILE, WEIGHTS_FILE)):
                found.append(path)
    return found
