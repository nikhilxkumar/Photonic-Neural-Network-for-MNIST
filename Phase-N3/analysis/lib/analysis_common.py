"""Reusable, test-safe run analysis for photonic neural networks.

Responsibilities:
- Read and validate completed runs without importing TensorFlow.
- Select Group 01 and 02 checkpoints from *validation* results only.
- Identify the predeclared alpha=0.20 reference for Group 03.
- Calculate classification statistics from raw detector argmax decisions.
- Run optical inference on full MNIST Test with the unchanged pnn.py adapter.
- Cache test observables keyed on checkpoint/config/detector fingerprints and NUMERICS_VERSION.
- Produce optical statistics and matrices using optical_metrics.py.

No test metric enters any checkpoint/model selection method. Training outputs
are never changed. TensorFlow is imported lazily, only on a cache miss.

Use from the project root:
    from analysis.lib.analysis_common import load_group_runs, select_group01
    from analysis.lib.analysis_common import evaluate_run_test

Run one evaluation (requires TensorFlow and real trained checkpoints):
    python -m analysis.lib.analysis_common --run experiments/01_pixel-size_x_layers/px1_L3

Run a complete group in isolated Python subprocesses (releases GPU memory):
    python -m analysis.lib.analysis_common --group 03_focus-alpha_sweep

Rebuild every test cache the analysis notebooks read (selected 01/02 runs, all of 03):
    python -m analysis.lib.analysis_common --notebook-runs
"""

from __future__ import annotations

import argparse
import ast
import csv
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import optical_metrics as om

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTS_ROOT = PROJECT_ROOT / "experiments"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "analysis" / "outputs" / "test_cache"
MNIST_CACHE = Path.home() / ".keras" / "datasets" / "mnist.npz"

GROUP_01 = "01_pixel-size_x_layers"
GROUP_02 = "02_mask-pixels_sweep"
GROUP_03 = "03_focus-alpha_sweep"
GROUP_04 = "04_ring-detector"
GROUPS = (GROUP_01, GROUP_02, GROUP_03, GROUP_04)
EXPECTED_GROUP_RUN_COUNTS = {GROUP_01: 8, GROUP_02: 10, GROUP_03: 10, GROUP_04: 2}
REFERENCE_ALPHA = 0.20
TEST_SIZE_FULL = 10_000
CACHE_SCHEMA_VERSION = 2
TEST_OBSERVABLES_FILE = "test_observables.npz"
TEST_SUMMARY_FILE = "test_summary.json"
CLASSIFICATION_BY_CLASS_FILE = "classification_by_class.csv"
CONFUSION_COUNTS_FILE = "confusion_matrix_counts.csv"
CONFUSION_NORMALIZED_FILE = "confusion_matrix_normalized.csv"


@dataclass(frozen=True)
class RunRecord:
    """On-disk training outputs, read without constructing the optical model."""

    run_dir: Path
    config: dict[str, Any]
    derived: dict[str, Any]
    environment: dict[str, Any]
    summary: dict[str, Any]
    history: dict[str, np.ndarray]

    @property
    def run_id(self) -> str:
        return str(self.config["run_id"])

    @property
    def group(self) -> str:
        return str(self.config["group"])

    @property
    def name(self) -> str:
        return f"{self.group}/{self.run_id}"

    @property
    def phase_parameters(self) -> int:
        return int(self.derived["trainable_phase_parameters"])

    @property
    def mask_pixels(self) -> int:
        return int(self.derived["mask_pixels"])

    @property
    def best_val_accuracy(self) -> float:
        return float(self.summary["best_val_accuracy"])

    @property
    def average_epoch_seconds(self) -> float:
        return float(np.mean(self.history["epoch_seconds"]))


@dataclass(frozen=True)
class Group02Selection:
    """Validation-only accuracy-tolerance selection for the resolution sweep."""

    selected: RunRecord
    maximum_val_accuracy: float
    threshold_val_accuracy: float
    tolerance_percentage_points: float
    eligible: tuple[RunRecord, ...]
    accuracy_time_pareto: tuple[RunRecord, ...]


@dataclass(frozen=True)
class ClassificationReport:
    """MNIST classification measures from discrete raw detector argmax labels."""

    n_samples: int
    n_correct: int
    n_errors: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_precision: float
    weighted_recall: float
    weighted_f1: float
    confusion_counts: np.ndarray  # [true, predicted], shape 10x10
    confusion_normalized: np.ndarray  # row-normalized; absent true classes are NaN
    per_class_precision: np.ndarray
    per_class_recall: np.ndarray
    per_class_f1: np.ndarray
    per_class_support: np.ndarray
    per_class_predicted: np.ndarray

    def summary_dict(self) -> dict[str, int | float]:
        return {
            "n_samples": self.n_samples,
            "n_correct": self.n_correct,
            "n_errors": self.n_errors,
            "accuracy": self.accuracy,
            "macro_precision": self.macro_precision,
            "macro_recall": self.macro_recall,
            "macro_f1": self.macro_f1,
            "weighted_precision": self.weighted_precision,
            "weighted_recall": self.weighted_recall,
            "weighted_f1": self.weighted_f1,
        }

    def per_class_rows(self) -> list[dict[str, int | float]]:
        return [
            {
                "class": cls,
                "precision": float(self.per_class_precision[cls]),
                "recall": float(self.per_class_recall[cls]),
                "f1": float(self.per_class_f1[cls]),
                "support": int(self.per_class_support[cls]),
                "predicted": int(self.per_class_predicted[cls]),
            }
            for cls in range(om.NUM_CLASSES)
        ]


@dataclass(frozen=True)
class TestEvaluation:
    """All computed test outputs for one independently selected checkpoint."""

    run: RunRecord
    observables: dict[str, np.ndarray]
    classification: ClassificationReport
    optical_metrics: dict[str, np.ndarray]
    optical_summary: dict[str, om.MetricSummary]
    optical_by_class: dict[str, om.ClasswiseMetricSummary]
    optical_by_outcome: dict[str, dict[str, om.MetricSummary]]
    optical_matrices: dict[str, om.OpticalMatrix]
    optical_accounting: dict[str, int | float]
    optical_checks: dict[str, int]
    cache_path: Path
    from_cache: bool

    def comparison_row(self) -> dict[str, Any]:
        """Flat test metrics for a Group 03 alpha sweep or other comparison."""
        row = {
            "group": self.run.group,
            "run_id": self.run.run_id,
            "alpha_focus": self.run.config.get("alpha_focus"),
            **self.classification.summary_dict(),
        }
        for metric in om.METRIC_NAMES:
            row[metric] = self.optical_summary[metric].mean
            row[f"{metric}_n_valid"] = self.optical_summary[metric].n_valid
        return row


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return data


def _read_history(path: Path) -> dict[str, np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Empty training history: {path}")
    expected = {"epoch", "loss", "accuracy", "val_loss", "val_accuracy", "epoch_seconds"}
    missing = expected - rows[0].keys()
    if missing:
        raise ValueError(f"Missing history columns in {path}: {sorted(missing)}")
    columns: dict[str, np.ndarray] = {}
    for key in rows[0]:
        try:
            columns[key] = np.asarray(
                [int(row[key]) for row in rows] if key == "epoch" else [float(row[key]) for row in rows],
                dtype=np.int64 if key == "epoch" else np.float64,
            )
        except (ValueError, TypeError) as exc:
            raise ValueError(f"Invalid {key!r} history values in {path}") from exc
    if not np.array_equal(columns["epoch"], np.arange(1, len(rows) + 1)):
        raise ValueError(f"History epochs must be consecutive and 1-based: {path}")
    for name, values in columns.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Non-finite {name!r} history values: {path}")
    if np.any(columns["epoch_seconds"] <= 0):
        raise ValueError(f"Non-positive epoch duration: {path}")
    for name in ("accuracy", "val_accuracy"):
        if np.any((columns[name] < 0) | (columns[name] > 1)):
            raise ValueError(f"Accuracy values must lie in [0,1]: {path}")
    return columns


def load_run_record(run_dir: str | Path) -> RunRecord:
    """Read a completed run, verify its checkpoint and validate saved history.

    Metadata-only: safe on a laptop without TensorFlow or a GPU. Does not
    inspect test data or read validation predictions to select models.
    """
    path = Path(run_dir).expanduser().resolve()
    stored = _read_json(path / "config.json")
    cfg = stored.get("run")
    if not isinstance(cfg, dict):
        raise ValueError(f"Missing 'run' configuration in {path / 'config.json'}")
    if cfg.get("group") != path.parent.name or cfg.get("run_id") != path.name:
        raise ValueError(f"Run identity does not match its directory: {path}")
    summary = _read_json(path / "summary.json")
    if summary.get("status") != "completed":
        raise ValueError(f"Run not completed: {path} (status={summary.get('status')!r})")
    if not (path / "best.weights.h5").is_file():
        raise FileNotFoundError(f"Missing best weights: {path / 'best.weights.h5'}")
    history = _read_history(path / "history.csv")
    derived = stored.get("derived", {})
    if not isinstance(derived, dict):
        raise ValueError(f"Invalid derived configuration: {path}")
    if "mask_pixels" not in derived or "trainable_phase_parameters" not in derived:
        raise ValueError(f"Missing phase resolution / parameter count: {path}")
    layers, m = int(cfg["num_phase_layers"]), int(derived["mask_pixels"])
    if layers < 1 or m < 1 or int(derived["trainable_phase_parameters"]) != layers * m * m:
        raise ValueError(f"Inconsistent trainable parameter count: {path}")
    if len(history["epoch"]) != int(summary["epochs_completed"]):
        raise ValueError(f"Epoch count differs between history and summary: {path}")
    if len(history["epoch"]) > int(cfg["epochs"]):
        raise ValueError(f"History exceeds planned epochs: {path}")
    best_epoch = int(summary["best_epoch"])
    if not 1 <= best_epoch <= len(history["epoch"]):
        raise ValueError(f"Best epoch is out of range: {path}")
    expected_epoch = int(np.argmax(history["val_accuracy"])) + 1
    if best_epoch != expected_epoch:
        raise ValueError(f"Best epoch is not first max(val_accuracy): {path}")
    if not np.isclose(
        float(summary["best_val_accuracy"]), float(history["val_accuracy"][best_epoch - 1]), rtol=0, atol=1e-5
    ):
        raise ValueError(f"Best validation accuracy disagrees with history: {path}")
    for field in ("best_val_accuracy", "restored_val_accuracy", "optical_val_accuracy"):
        score = float(summary[field])
        if not math.isfinite(score) or not (0 <= score <= 1):
            raise ValueError(f"Invalid {field} in summary: {path}")
    if float(summary["elapsed_seconds"]) <= 0:
        raise ValueError(f"Invalid fit duration in summary: {path}")
    if cfg.get("loss_mode") == "focus" and not {"cls_loss", "focus_loss", "val_cls_loss", "val_focus_loss"}.issubset(
        history
    ):
        raise ValueError(f"Focus run has incomplete component histories: {path}")
    return RunRecord(
        run_dir=path,
        config=dict(cfg),
        derived=dict(derived),
        environment=dict(stored.get("environment") or {}),
        summary=summary,
        history=history,
    )


def load_group_runs(
    group: str,
    experiments_root: str | Path | None = None,
    *,
    require_complete: bool = True,
    data_mode: str = "full",
) -> list[RunRecord]:
    """Read one campaign group and check planned run count when requested.

    Group metadata (group.json) is preferred as the source of expected run IDs.
    If it is absent, the fixed campaign sizes from train.py are used.
    For exploratory work on a partial campaign use require_complete=False.
    """
    if group not in GROUPS:
        raise ValueError(f"Unknown group {group!r}; choose from {GROUPS}.")
    root = Path(experiments_root or DEFAULT_EXPERIMENTS_ROOT).expanduser().resolve()
    group_dir = root / group
    if not group_dir.is_dir():
        raise FileNotFoundError(f"Missing experiment group: {group_dir}")
    group_config = group_dir / "group.json"
    expected_ids: list[str] | None = None
    if group_config.is_file():
        metadata = _read_json(group_config)
        if metadata.get("group") != group:
            raise ValueError(f"Group identity mismatch in {group_config}")
        expected_ids = [str(record["run_id"]) for record in metadata["runs"]]
        if len(expected_ids) != len(set(expected_ids)):
            raise ValueError(f"Duplicate run IDs in {group_config}")
    children = sorted(child for child in group_dir.iterdir() if child.is_dir())
    records = []
    for child in children:
        try:
            records.append(load_run_record(child))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if require_complete:
                raise
            warnings.warn(f"Skipping incomplete or invalid run {child}: {exc}", stacklevel=2)
    if any(record.config.get("data_mode") != data_mode for record in records):
        raise ValueError(f"Mixed data modes in {group_dir}; expected {data_mode!r}.")
    observed_ids = {record.run_id for record in records}
    if expected_ids is not None:
        unexpected = observed_ids - set(expected_ids)
        if unexpected:
            raise ValueError(f"Unknown run IDs in {group_dir}: {sorted(unexpected)}")
        if require_complete and observed_ids != set(expected_ids):
            raise ValueError(f"Missing runs in {group_dir}: {sorted(set(expected_ids) - observed_ids)}")
    elif require_complete and len(records) != EXPECTED_GROUP_RUN_COUNTS[group]:
        raise ValueError(
            f"Expected {EXPECTED_GROUP_RUN_COUNTS[group]} completed runs for {group}, "
            f"found {len(records)}. Use require_complete=False for partial analysis."
        )
    if not records:
        raise ValueError(f"No completed runs found in {group_dir}")
    if group == GROUP_01:
        records.sort(key=lambda r: (float(r.config["phase_pixel_lambda"]), int(r.config["num_phase_layers"])))
    elif group == GROUP_02:
        records.sort(key=lambda r: r.mask_pixels)
    elif group == GROUP_03:
        records.sort(key=lambda r: float(r.config["alpha_focus"]))
    else:
        records.sort(key=lambda r: r.run_id)
    return records


def select_group01(records: Sequence[RunRecord]) -> RunRecord:
    """Highest val_accuracy; exact ties: lower epoch time, fewer parameters."""
    available = tuple(records)
    if not available or any(r.group != GROUP_01 for r in available):
        raise ValueError("select_group01 expects a nonempty Group 01 run collection.")
    return min(
        available,
        key=lambda r: (-r.best_val_accuracy, r.average_epoch_seconds, r.phase_parameters, r.run_id),
    )


def accuracy_time_pareto_front(records: Sequence[RunRecord]) -> tuple[RunRecord, ...]:
    """Non-dominated runs: maximize validation accuracy, minimize mean epoch time.

    This is descriptive, not a model-selection procedure based on test results.
    """
    available = tuple(records)
    if any(not np.isfinite(r.average_epoch_seconds) for r in available):
        raise ValueError("All runs need finite mean epoch durations.")
    front = []
    for current in available:
        dominated = any(
            other is not current
            and other.best_val_accuracy >= current.best_val_accuracy
            and other.average_epoch_seconds <= current.average_epoch_seconds
            and (
                other.best_val_accuracy > current.best_val_accuracy
                or other.average_epoch_seconds < current.average_epoch_seconds
            )
            for other in available
        )
        if not dominated:
            front.append(current)
    return tuple(front)


def select_group02(records: Sequence[RunRecord], *, tolerance_percentage_points: float = 0.5) -> Group02Selection:
    """Minimum M within delta percentage points of maximum validation accuracy.

    Delta is specified in *percentage points*: 0.5 means accuracy fraction
    0.005, never 50% relative error. Pareto remains a separate descriptive
    accuracy-versus-time analysis; it does not override the approved M rule.
    """
    available = tuple(records)
    if not available or any(r.group != GROUP_02 for r in available):
        raise ValueError("select_group02 expects a nonempty Group 02 run collection.")
    if not math.isfinite(tolerance_percentage_points) or tolerance_percentage_points < 0:
        raise ValueError("tolerance_percentage_points must be finite and >= 0.")
    best = max(r.best_val_accuracy for r in available)
    cutoff = best - tolerance_percentage_points / 100.0
    eligible = tuple(r for r in available if r.best_val_accuracy >= cutoff - 1e-12)
    chosen = min(eligible, key=lambda r: (r.mask_pixels, r.average_epoch_seconds, r.run_id))
    return Group02Selection(
        selected=chosen,
        maximum_val_accuracy=best,
        threshold_val_accuracy=cutoff,
        tolerance_percentage_points=tolerance_percentage_points,
        eligible=tuple(sorted(eligible, key=lambda r: r.mask_pixels)),
        accuracy_time_pareto=accuracy_time_pareto_front(available),
    )


def select_group03_reference(records: Sequence[RunRecord], *, alpha: float = REFERENCE_ALPHA) -> RunRecord:
    """Find the predetermined alpha case study; do NOT optimize using test."""
    available = tuple(records)
    if not available or any(r.group != GROUP_03 for r in available):
        raise ValueError("select_group03_reference expects Group 03 runs.")
    matches = [
        r for r in available if math.isclose(float(r.config["alpha_focus"]), float(alpha), rel_tol=0, abs_tol=1e-12)
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one Group 03 run at alpha={alpha}; got {len(matches)}.")
    return matches[0]


def _integer_digits(values: Any, name: str) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim != 1 or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must be a 1-D integer array.")
    if np.any((arr < 0) | (arr >= om.NUM_CLASSES)):
        raise ValueError(f"{name} values must lie in 0..9.")
    return arr.astype(np.int64, copy=False)


def compute_classification_report(true_labels: Any, predicted_labels: Any) -> ClassificationReport:
    """Compute counts, normalized confusion matrix, per-class P/R/F1 and macro/weighted averages.

    In undefined precision/recall cases the class metric is zero, matching
    sklearn's zero_division=0 convention. A class with no true examples has
    an all-NaN row in the *normalized confusion matrix*, not a fake zero row.
    """
    true = _integer_digits(true_labels, "true_labels")
    predicted = _integer_digits(predicted_labels, "predicted_labels")
    if len(true) != len(predicted) or not len(true):
        raise ValueError("Predictions and labels must have matching, nonempty lengths.")
    counts = np.bincount(true * om.NUM_CLASSES + predicted, minlength=om.NUM_CLASSES**2).reshape(
        om.NUM_CLASSES, om.NUM_CLASSES
    )
    support = counts.sum(axis=1)
    predicted_count = counts.sum(axis=0)
    tp = np.diag(counts)
    precision = np.divide(tp, predicted_count, out=np.zeros(om.NUM_CLASSES), where=predicted_count > 0)
    recall = np.divide(tp, support, out=np.zeros(om.NUM_CLASSES), where=support > 0)
    f1 = np.divide(
        2 * precision * recall, precision + recall, out=np.zeros(om.NUM_CLASSES), where=precision + recall > 0
    )
    normalized = np.divide(
        counts, support[:, None], out=np.full((om.NUM_CLASSES, om.NUM_CLASSES), np.nan), where=support[:, None] > 0
    )
    n = len(true)
    return ClassificationReport(
        n_samples=n,
        n_correct=int(tp.sum()),
        n_errors=int(n - tp.sum()),
        accuracy=float(tp.sum() / n),
        macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        macro_f1=float(f1.mean()),
        weighted_precision=float(np.average(precision, weights=support)),
        weighted_recall=float(np.average(recall, weights=support)),
        weighted_f1=float(np.average(f1, weights=support)),
        confusion_counts=counts.astype(np.int64),
        confusion_normalized=normalized,
        per_class_precision=precision,
        per_class_recall=recall,
        per_class_f1=f1,
        per_class_support=support.astype(np.int64),
        per_class_predicted=predicted_count.astype(np.int64),
    )


def _hash_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_mnist_test_images() -> dict[str, np.ndarray]:
    """Canonical MNIST Test images (uint8) and labels, read from the Keras download cache.

    The full-mode test split of pnn.py is exactly this set, in this order. TensorFlow is
    imported only if MNIST has never been downloaded on this machine.
    """
    if MNIST_CACHE.is_file():
        with np.load(MNIST_CACHE, allow_pickle=False) as data:
            return {"images": data["x_test"], "labels": data["y_test"].astype(np.int64)}
    from tensorflow import keras

    (_, _), (images, labels) = keras.datasets.mnist.load_data()
    return {"images": images, "labels": labels.astype(np.int64)}


def _hash_array(array: np.ndarray) -> str:
    arr = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(arr.dtype.str.encode("ascii"))
    digest.update(str(arr.shape).encode("ascii"))
    digest.update(arr.tobytes())
    return digest.hexdigest()


def cache_path_for_run(run: RunRecord, cache_root: str | Path | None = None) -> Path:
    """The cache is outside the training tree; checkpoints remain untouched."""
    base = Path(cache_root or DEFAULT_OUTPUT_ROOT).expanduser().resolve()
    return base / run.group / run.run_id / TEST_OBSERVABLES_FILE


def numerics_version(source: str | Path | None = None) -> int:
    """NUMERICS_VERSION declared in pnn.py, read from the source without importing TensorFlow."""
    path = Path(source or PROJECT_ROOT / "pnn.py")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Place analysis/ (with lib/) beside pnn.py in the project root.")
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and getattr(node.targets[0], "id", None) == "NUMERICS_VERSION"
        ):
            return int(ast.literal_eval(node.value))
    raise ValueError(f"{path} does not define NUMERICS_VERSION.")


def training_numerics_version(run: RunRecord) -> int:
    """Numerics version a run was trained with (runs older than the field used version 1)."""
    return int(run.environment.get("numerics_version", 1))


def _cache_provenance(run: RunRecord, expected_test_size: int) -> dict[str, Any]:
    """Identity of a test cache: the trained model, its test set and the numerics version.

    The source of pnn.py is deliberately NOT part of it: refactors keep the cache valid,
    and only an increase of NUMERICS_VERSION (a real numerical change) invalidates it.
    """
    detector = run.run_dir / "detector_masks.npz"
    if not detector.is_file():
        raise FileNotFoundError(f"Missing saved detector masks: {detector}")
    return {
        "schema_version": CACHE_SCHEMA_VERSION,
        "dataset": "MNIST-standard-test",
        "dataset_mode": "full",
        "expected_test_samples": int(expected_test_size),
        "split_seed": int(run.config["seed"]),
        "run_name": run.name,
        "checkpoint_name": "best.weights.h5",
        "weights_sha256": _hash_file(run.run_dir / "best.weights.h5"),
        "config_sha256": _hash_file(run.run_dir / "config.json"),
        "detector_sha256": _hash_file(detector),
        "numerics_version": numerics_version(),
    }


def _cache_record(path: Path, expected: Mapping[str, Any]) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as stored:
            metadata = json.loads(str(stored["metadata_json"].item()))
            if not isinstance(metadata, dict) or any(metadata.get(k) != v for k, v in expected.items()):
                return None
            obs = {k: stored[k] for k in ("sample_index", "true_label", "predicted_label", "q", "p_input", "p_plane")}
        data = om.validate_optical_observables(obs)
        n = int(expected["expected_test_samples"])
        if len(data["true_label"]) != n or not np.array_equal(data["sample_index"], np.arange(n, dtype=np.int64)):
            return None
        # Detect accidentally modified/truncated arrays without needing TensorFlow.
        for key in ("sample_index", "true_label", "predicted_label", "q", "p_input", "p_plane"):
            if _hash_array(data[key]) != metadata["array_sha256"][key]:
                return None
        return data
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError, IndexError) as exc:
        warnings.warn(f"Invalid test cache at {path}; recalculating ({exc}).", stacklevel=2)
        return None


def _atomic_save_npz(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, prefix=".test_observables_", suffix=".npz", delete=False
        ) as handle:
            temp_name = handle.name
            np.savez_compressed(handle, **data)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".report_", suffix=".tmp", delete=False
        ) as handle:
            temp_name = handle.name
            handle.write(text)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def _write_csv(path: Path, columns: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", newline="", encoding="utf-8", dir=path.parent, prefix=".table_", suffix=".tmp", delete=False
        ) as handle:
            temp_name = handle.name
            writer = csv.writer(handle)
            writer.writerow(list(columns))
            writer.writerows(rows)
        os.replace(temp_name, path)
    finally:
        if temp_name is not None and os.path.exists(temp_name):
            os.unlink(temp_name)


def _clean_json(value: Any) -> Any:
    """JSON encoder that converts undefined NaN/Inf to strict JSON null."""
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        scalar = float(value)
        return scalar if math.isfinite(scalar) else None
    return value


def _write_evaluation_report(evaluation: TestEvaluation, provenance: Mapping[str, Any]) -> None:
    folder = evaluation.cache_path.parent
    result = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "run_name": evaluation.run.name,
        "evaluation_split": "test",
        "selection_note": (
            "Group 01/02 checkpoints must be chosen using validation only; "
            "Group 03 alpha=0.20 is a predeclared case study, not an optimal alpha."
        ),
        "classification": evaluation.classification.summary_dict(),
        "optical_summary": {name: item.as_dict() for name, item in evaluation.optical_summary.items()},
        "optical_accounting": evaluation.optical_accounting,
        "optical_verification": evaluation.optical_checks,
        "provenance": dict(provenance),
    }
    _atomic_write_text(folder / TEST_SUMMARY_FILE, json.dumps(_clean_json(result), indent=2, allow_nan=False) + "\n")
    rows = evaluation.classification.per_class_rows()
    columns = ("class", "precision", "recall", "f1", "support", "predicted")
    _write_csv(folder / CLASSIFICATION_BY_CLASS_FILE, columns, [[row[key] for key in columns] for row in rows])
    labels = ["true\\predicted", *range(om.NUM_CLASSES)]
    _write_csv(
        folder / CONFUSION_COUNTS_FILE,
        labels,
        [[i, *evaluation.classification.confusion_counts[i]] for i in range(om.NUM_CLASSES)],
    )
    _write_csv(
        folder / CONFUSION_NORMALIZED_FILE,
        labels,
        [[i, *evaluation.classification.confusion_normalized[i]] for i in range(om.NUM_CLASSES)],
    )


def _get_pnn():
    """Delay the TensorFlow import until genuine inference is necessary."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    try:
        import pnn
    except (ImportError, ModuleNotFoundError) as exc:
        raise ImportError(
            "Running an uncached evaluation requires TensorFlow, pnn.py and "
            "the packages used for PNN training. Metadata and saved-cache "
            "analysis work without TensorFlow."
        ) from exc
    return pnn


def _fresh_test_observables(
    run: RunRecord, *, batch_size: int | None, expected_test_size: int
) -> tuple[dict[str, np.ndarray], str, str]:
    """Reconstruct stored best weights and call pnn.collect_observables on MNIST Test."""
    pnn = _get_pnn()
    x_test = y_test = None
    artifacts = None
    try:
        artifacts = pnn.load_run(run.run_dir)
        # The split seed affects training/validation composition but not the
        # canonical MNIST Test examples or their original order.
        _, _, _, _, x_test, y_test = pnn.load_mnist_splits("full", seed=int(run.config["seed"]))
        if len(x_test) != expected_test_size or len(y_test) != expected_test_size:
            raise ValueError(
                f"Expected {expected_test_size} full test examples, "
                f"received {len(x_test)} images and {len(y_test)} labels."
            )
        x_test = np.asarray(x_test)
        y_test = _integer_digits(y_test, "MNIST test labels")
        if x_test.shape != (expected_test_size, 28, 28):
            raise ValueError(f"Unexpected MNIST Test image array shape: {x_test.shape}")
        if not np.issubdtype(x_test.dtype, np.floating) or not np.all(np.isfinite(x_test)):
            raise ValueError("MNIST Test images must be finite floating-point amplitudes.")
        if np.any((x_test < 0) | (x_test > 1)):
            raise ValueError("MNIST Test amplitude encoding must lie in [0, 1].")
        delta_rho = float(artifacts.params["delta_rho"])
        size = int(run.config["batch_size"] if batch_size is None else batch_size)
        if size < 1:
            raise ValueError("batch_size must be a positive integer.")
        raw = pnn.collect_observables(artifacts.observables, x_test, y_test, delta_rho, size)
        data = om.validate_optical_observables(raw)
        if not np.array_equal(data["sample_index"], np.arange(expected_test_size)):
            raise ValueError("Optical test sample indices are not in canonical MNIST order.")
        if not np.array_equal(data["true_label"], y_test):
            raise ValueError("Optical predictions are not aligned with MNIST Test labels.")
        return data, _hash_array(x_test), _hash_array(y_test)
    finally:
        del artifacts, x_test, y_test
        gc.collect()
        # When executing repeated direct calls, release Keras graphs where
        # possible. The CLI's group mode additionally uses isolated processes.
        if "tensorflow" in sys.modules:
            from tensorflow import keras

            keras.backend.clear_session()


def _assemble_test_evaluation(
    run: RunRecord, data: Mapping[str, Any], cache_path: Path, *, from_cache: bool
) -> TestEvaluation:
    verified = om.validate_optical_observables(data)
    cls = compute_classification_report(verified["true_label"], verified["predicted_label"])
    metrics = om.compute_optical_metrics(verified)
    optical_summary = om.summarize_optical_metrics(metrics)
    matrices = om.compute_all_optical_matrices(verified)
    classwise = om.compute_classwise_optical_metrics(verified, metrics)
    conditional = om.compute_conditional_optical_metrics(verified, metrics)
    identity_checks = om.verify_optical_identities(verified, metrics, matrices)
    accounting = om.validate_optical_accounting(verified)
    return TestEvaluation(
        run=run,
        observables=verified,
        classification=cls,
        optical_metrics=metrics,
        optical_summary=optical_summary,
        optical_by_class=classwise,
        optical_by_outcome=conditional,
        optical_matrices=matrices,
        optical_accounting=accounting,
        optical_checks=identity_checks,
        cache_path=cache_path,
        from_cache=from_cache,
    )


def evaluate_run_test(
    run: RunRecord | str | Path,
    *,
    cache_root: str | Path | None = None,
    batch_size: int | None = None,
    recompute: bool = False,
    expected_test_size: int = TEST_SIZE_FULL,
) -> TestEvaluation:
    """Evaluate one fixed, completed full-data checkpoint on canonical MNIST Test.

    Cache hits work without TensorFlow. A different checkpoint, configuration, detector
    or NUMERICS_VERSION invalidates the cache, causing fresh inference; editing pnn.py
    without changing its numerics does not. The optical report is always computed by
    optical_metrics.py.

    `expected_test_size` is configurable solely to allow tiny synthetic
    integration tests. Scientific notebook evaluations MUST use 10,000.
    """
    if not isinstance(run, RunRecord):
        run = load_run_record(run)
    if run.config.get("data_mode") != "full":
        raise ValueError("Final scientific evaluation requires data_mode='full', not 'demo'.")
    if not isinstance(expected_test_size, int) or expected_test_size < 1:
        raise ValueError("expected_test_size must be a positive integer.")
    path = cache_path_for_run(run, cache_root)
    expected = _cache_provenance(run, expected_test_size)
    data = None if recompute else _cache_record(path, expected)
    if data is None:
        if training_numerics_version(run) != expected["numerics_version"]:
            warnings.warn(
                f"{run.name} was trained with NUMERICS_VERSION {training_numerics_version(run)}, "
                f"but pnn.py now declares {expected['numerics_version']}. Review numerical "
                "equivalence before interpreting the test metrics.",
                stacklevel=2,
            )
        data, image_hash, label_hash = _fresh_test_observables(
            run, batch_size=batch_size, expected_test_size=expected_test_size
        )
        metadata = {
            **expected,
            "test_images_sha256": image_hash,
            "test_labels_sha256": label_hash,
            "array_sha256": {
                key: _hash_array(data[key])
                for key in ("sample_index", "true_label", "predicted_label", "q", "p_input", "p_plane")
            },
        }
        # Assemble and validate *before* writing a cache that could be re-used.
        evaluation = _assemble_test_evaluation(run, data, path, from_cache=False)
        _atomic_save_npz(path, {**data, "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True))})
    else:
        evaluation = _assemble_test_evaluation(run, data, path, from_cache=True)
    with np.load(path, allow_pickle=False) as saved:
        provenance = json.loads(str(saved["metadata_json"].item()))
    _write_evaluation_report(evaluation, provenance)
    return evaluation


def load_cached_test_evaluation(
    run: RunRecord | str | Path,
    *,
    cache_root: str | Path | None = None,
    expected_test_size: int = TEST_SIZE_FULL,
) -> TestEvaluation:
    """Load an existing, valid test cache; NEVER start inference or import TensorFlow.

    Useful in notebooks once the CLI precomputed all test observables.
    A different checkpoint, detector, configuration or NUMERICS_VERSION invalidates
    the cache and produces an explicit error rather than silently recomputing.
    """
    if not isinstance(run, RunRecord):
        run = load_run_record(run)
    if run.config.get("data_mode") != "full":
        raise ValueError("Final scientific evaluation requires data_mode='full'.")
    path = cache_path_for_run(run, cache_root)
    if not path.is_file():
        raise FileNotFoundError(f"Test cache missing for {run.name}: {path}")
    expected = _cache_provenance(run, expected_test_size)
    data = _cache_record(path, expected)
    if data is None:
        raise ValueError(f"Test cache for {run.name} is invalid or stale: {path}")
    return _assemble_test_evaluation(run, data, path, from_cache=True)


def cached_group_test_rows(
    records: Sequence[RunRecord],
    *,
    cache_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Aggregate already-evaluated models for the Group 03 alpha trade-off.

    Never evaluates missing models, allowing inspection without TensorFlow.
    This function reports all models, and does not choose a test-set winner.
    """
    return [load_cached_test_evaluation(record, cache_root=cache_root).comparison_row() for record in records]


def export_cached_group_test_csv(
    records: Sequence[RunRecord],
    *,
    cache_root: str | Path | None = None,
) -> Path:
    """Write one test comparison CSV after all requested models were cached."""
    available = tuple(records)
    if not available:
        raise ValueError("No runs were supplied for the group test comparison.")
    groups = {record.group for record in available}
    if len(groups) != 1:
        raise ValueError("Use one experiment group per test comparison CSV.")
    rows = cached_group_test_rows(available, cache_root=cache_root)
    keys = list(rows[0])
    output = Path(cache_root or DEFAULT_OUTPUT_ROOT).expanduser().resolve() / available[0].group / "test_comparison.csv"
    _write_csv(output, keys, [[row[key] for key in keys] for row in rows])
    return output


def notebook_test_runs(experiments_root: str | Path | None = None) -> list[RunRecord]:
    """Runs whose test cache the analysis notebooks read.

    Same validation-only rules as notebooks 01 and 02 (one selected run each),
    plus every run of the predeclared Group 03 alpha sweep.
    """
    group01 = load_group_runs(GROUP_01, experiments_root)
    group02 = load_group_runs(GROUP_02, experiments_root)
    group03 = load_group_runs(GROUP_03, experiments_root)
    return [select_group01(group01), select_group02(group02).selected, *group03]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Read and evaluate PNN Phase III runs on MNIST Test")
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument("--run", type=Path, help="Run directory (contains config.json and weights).")
    options.add_argument("--group", choices=GROUPS, help="Evaluate every run in this group.")
    options.add_argument(
        "--notebook-runs",
        action="store_true",
        help="Evaluate every run the analysis notebooks need (selected 01/02, all of 03).",
    )
    parser.add_argument("--experiments-root", type=Path, default=DEFAULT_EXPERIMENTS_ROOT)
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("--allow-incomplete", action="store_true", help="Allow a partial group.")
    parser.add_argument("--dry-run", action="store_true", help="Show selected run paths without inference.")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.run is not None:
        run = load_run_record(args.run)
        if args.dry_run:
            print(f"Would evaluate {run.name} on MNIST Test; cache={cache_path_for_run(run, args.cache_root)}")
            return 0
        result = evaluate_run_test(
            run, cache_root=args.cache_root, recompute=args.recompute, batch_size=args.batch_size
        )
        print(
            f"{run.name} | Test Accuracy={result.classification.accuracy:.4%} "
            f"| Macro F1={result.classification.macro_f1:.4f} "
            f"| cache={'hit' if result.from_cache else 'generated'}"
        )
        print(f"Outputs: {result.cache_path.parent}")
        return 0
    if args.notebook_runs:
        records = notebook_test_runs(args.experiments_root)
    else:
        records = load_group_runs(args.group, args.experiments_root, require_complete=not args.allow_incomplete)
    if args.dry_run:
        for run in records:
            print(f"Would evaluate {run.name} -> {cache_path_for_run(run, args.cache_root)}")
        return 0
    failures = []
    for position, run in enumerate(records, start=1):
        print(f"[{position}/{len(records)}] {run.name}", flush=True)
        command = [
            sys.executable,
            "-m",
            "analysis.lib.analysis_common",
            "--run",
            str(run.run_dir),
            "--cache-root",
            str(args.cache_root),
        ]
        if args.batch_size is not None:
            command.extend(["--batch-size", str(args.batch_size)])
        if args.recompute:
            command.append("--recompute")
        outcome = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
        if outcome.returncode:
            failures.append(run.name)
    if failures:
        print(f"Test evaluation failed for: {', '.join(failures)}", file=sys.stderr)
        return 1
    print(f"Completed {len(records)} test evaluations.")
    # Only fully evaluated groups get a comparison table (01/02 contribute one selected run).
    compared_group = GROUP_03 if args.notebook_runs else args.group
    comparison_path = export_cached_group_test_csv(
        [run for run in records if run.group == compared_group], cache_root=args.cache_root
    )
    print(f"Comparison table: {comparison_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "GROUP_01",
    "GROUP_02",
    "GROUP_03",
    "GROUP_04",
    "GROUPS",
    "REFERENCE_ALPHA",
    "RunRecord",
    "Group02Selection",
    "ClassificationReport",
    "TestEvaluation",
    "load_run_record",
    "load_group_runs",
    "select_group01",
    "select_group02",
    "select_group03_reference",
    "accuracy_time_pareto_front",
    "compute_classification_report",
    "cache_path_for_run",
    "evaluate_run_test",
    "load_cached_test_evaluation",
    "cached_group_test_rows",
    "export_cached_group_test_csv",
    "notebook_test_runs",
    "load_mnist_test_images",
    "numerics_version",
    "training_numerics_version",
]
