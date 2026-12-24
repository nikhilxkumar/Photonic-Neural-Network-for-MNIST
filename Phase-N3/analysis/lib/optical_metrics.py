"""Reusable, NumPy-only optical analysis for Phase III photonic neural networks.

Input is a mapping with per-sample arrays, as produced by pnn.collect_observables:
    q                 (N, 10): detector-patch powers
    p_input           (N,): input power
    p_plane           (N,): power in the sampled final detector plane
    true_label        (N,): ground-truth digits 0..9
    predicted_label   (N,): argmax(q), for conditioned matrices
    sample_index      (N,): optional index within the evaluated dataset

All optical powers are *relative* powers, not calibrated watts. Each ratio is
computed separately for each sample. A zero denominator produces NaN; such
samples are excluded from the corresponding mean and counted explicitly.
Nothing is clipped to [0, 1].
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

import numpy as np

NUM_CLASSES = 10
POWER_ACCOUNTING_RTOL = 1e-5
POWER_ACCOUNTING_FLOOR = 1e-12

PRIMARY_METRICS = (
    "window_throughput",
    "eta_patches_plane",
    "true_class_selectivity",
)
DERIVED_METRICS = (
    "eta_patches_input",
    "eta_correct_plane",
    "eta_correct_input",
)
METRIC_NAMES = PRIMARY_METRICS + DERIVED_METRICS

MATRIX_NAMES = (
    "optical_power_matrix_selectivity",
    "optical_power_matrix_plane",
    "optical_power_matrix_input",
    "optical_power_matrix_selectivity_correct",
    "optical_power_matrix_selectivity_errors",
    "optical_power_matrix_plane_correct",
    "optical_power_matrix_plane_errors",
)


@dataclass(frozen=True)
class MetricSummary:
    """Summary of valid sample-level ratios; undefined entries are not zeros."""

    n_selected: int
    n_valid: int
    n_undefined: int
    mean: float
    std: float
    median: float
    minimum: float
    maximum: float
    p05: float
    p25: float
    p75: float
    p95: float

    def as_dict(self) -> dict[str, int | float]:
        """Return scalar columns suitable for DataFrame or JSON conversion."""
        return asdict(self)


@dataclass(frozen=True)
class ClasswiseMetricSummary:
    """Statistics for each true class, with NaN for absent/undefined classes."""

    selected_counts: np.ndarray  # (10,)
    valid_counts: np.ndarray  # (10,)
    mean: np.ndarray  # (10,)
    std: np.ndarray  # (10,)
    median: np.ndarray  # (10,)
    p05: np.ndarray  # (10,)
    p95: np.ndarray  # (10,)


@dataclass(frozen=True)
class OpticalMatrix:
    """Class-conditioned mean of per-sample normalized detector powers.

    ``values[y, k]`` is the mean normalized patch power in detector k for
    samples with true label y, restricted to ``subset``. Rows without any
    valid denominators are entirely NaN.
    """

    name: str
    normalization: str  # 'selectivity', 'plane', or 'input'
    subset: str  # 'all', 'correct', or 'errors'
    values: np.ndarray  # (10, 10)
    selected_counts: np.ndarray  # (10,), including zero-denominator samples
    valid_counts: np.ndarray  # (10,), only positive denominators

    @property
    def diagonal(self) -> np.ndarray:
        """Mean true-detector fraction for each class."""
        return np.diag(self.values).copy()


def physical_ratio(numerator: Any, denominator: Any) -> np.ndarray:
    """Elementwise numerator / denominator; return NaN for denominator <= 0.

    Numerator and denominator follow NumPy broadcasting rules. For a (N, 10)
    patch-power array, pass a (N, 1) denominator, not a (N,) vector.
    This matches the offline ``physical_ratio``.
    """
    num, den = np.broadcast_arrays(
        np.asarray(numerator, dtype=np.float64),
        np.asarray(denominator, dtype=np.float64),
    )
    out = np.full(num.shape, np.nan, dtype=np.float64)
    return np.divide(num, den, out=out, where=den > 0)


def _integer_labels(values: Any, name: str, n: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (n,) or arr.dtype.kind not in "iu":
        raise ValueError(f"{name} must have shape ({n},) and integer dtype.")
    if np.any((arr < 0) | (arr >= NUM_CLASSES)):
        raise ValueError(f"{name} must contain only labels from 0 to {NUM_CLASSES - 1}.")
    return arr.astype(np.int64, copy=False)


def _selection_mask(selection: Any | None, n: int) -> np.ndarray:
    if selection is None:
        return np.ones(n, dtype=bool)
    arr = np.asarray(selection)
    if arr.shape != (n,) or arr.dtype.kind != "b":
        raise ValueError(f"selection must be a boolean array of shape ({n},).")
    return arr


def validate_optical_observables(
    observables: Mapping[str, Any], *, check_predictions: bool = True
) -> dict[str, np.ndarray]:
    """Validate and normalize the per-sample record returned by pnn.py.

    Checks shape, finite/nonnegative powers, labels, detector predictions and
    that sum(q_k) does not exceed P_plane beyond Beta3's tolerance. Does NOT
    require P_plane <= P_input: the numerical propagation may not satisfy an
    exact finite-window power-conservation equality. Such cases are reported
    separately by ``validate_optical_accounting``.

    Extra keys (e.g. metadata_json) are ignored. The optional sample_index is
    preserved when present.
    """
    required = ("q", "p_input", "p_plane", "true_label", "predicted_label")
    missing = [name for name in required if name not in observables]
    if missing:
        raise ValueError(f"Missing optical observables: {missing}.")

    q = np.asarray(observables["q"], dtype=np.float64)
    if q.ndim != 2 or q.shape[1] != NUM_CLASSES:
        raise ValueError(f"q must have shape (N, {NUM_CLASSES}), got {q.shape}.")
    n = q.shape[0]
    p_input = np.asarray(observables["p_input"], dtype=np.float64)
    p_plane = np.asarray(observables["p_plane"], dtype=np.float64)
    if p_input.shape != (n,) or p_plane.shape != (n,):
        raise ValueError("p_input and p_plane must each have shape (N,).")

    for name, values in (("q", q), ("p_input", p_input), ("p_plane", p_plane)):
        if not np.all(np.isfinite(values)):
            raise ValueError(f"{name} contains non-finite optical powers.")
        if np.any(values < 0):
            raise ValueError(f"{name} contains negative optical powers.")

    labels = _integer_labels(observables["true_label"], "true_label", n)
    predictions = _integer_labels(observables["predicted_label"], "predicted_label", n)
    if check_predictions and not np.array_equal(predictions, np.argmax(q, axis=1)):
        raise ValueError("predicted_label must equal argmax(q, axis=1).")

    captured = q.sum(axis=1)
    tolerance = POWER_ACCOUNTING_RTOL * np.maximum(p_plane, POWER_ACCOUNTING_FLOOR)
    if np.any(captured > p_plane + tolerance):
        raise ValueError("Detector-patch power exceeds detector-plane power.")

    result = {
        "q": q,
        "p_input": p_input,
        "p_plane": p_plane,
        "true_label": labels,
        "predicted_label": predictions,
    }
    if "sample_index" in observables:
        sample_index = np.asarray(observables["sample_index"])
        if sample_index.shape != (n,) or sample_index.dtype.kind not in "iu":
            raise ValueError("sample_index must be an integer array of shape (N,).")
        result["sample_index"] = sample_index.astype(np.int64, copy=False)
    return result


def compute_optical_metrics(observables: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Calculate the six exact per-sample optical fractions from the framework.

    Primary: T=P_plane/P_input; C=Q/P_plane; S=q_y/Q.
    Derived: Q/P_input; q_y/P_plane; q_y/P_input, with Q=sum_k q_k.
    Returns a dictionary of six (N,) arrays, in documented metric order.
    """
    data = validate_optical_observables(observables)
    q, labels = data["q"], data["true_label"]
    n = len(labels)
    captured = q.sum(axis=1)
    true_power = q[np.arange(n), labels]
    return {
        "window_throughput": physical_ratio(data["p_plane"], data["p_input"]),
        "eta_patches_plane": physical_ratio(captured, data["p_plane"]),
        "true_class_selectivity": physical_ratio(true_power, captured),
        "eta_patches_input": physical_ratio(captured, data["p_input"]),
        "eta_correct_plane": physical_ratio(true_power, data["p_plane"]),
        "eta_correct_input": physical_ratio(true_power, data["p_input"]),
    }


def summarize_metric_values(values: Any, selection: Any | None = None) -> MetricSummary:
    """Summarize finite 1-D ratios, counting but excluding undefined NaNs."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or np.any(np.isinf(arr)):
        raise ValueError("values must be a 1-D array containing finite numbers or NaN.")
    selected = _selection_mask(selection, len(arr))
    valid = arr[selected & np.isfinite(arr)]
    n_selected = int(np.count_nonzero(selected))
    n_valid = len(valid)
    if n_valid == 0:
        return MetricSummary(n_selected, 0, n_selected, *([float("nan")] * 9))
    p05, p25, p75, p95 = np.percentile(valid, [5, 25, 75, 95])
    return MetricSummary(
        n_selected=n_selected,
        n_valid=n_valid,
        n_undefined=n_selected - n_valid,
        mean=float(np.mean(valid)),
        std=float(np.std(valid, ddof=0)),
        median=float(np.median(valid)),
        minimum=float(np.min(valid)),
        maximum=float(np.max(valid)),
        p05=float(p05),
        p25=float(p25),
        p75=float(p75),
        p95=float(p95),
    )


def summarize_optical_metrics(metrics: Mapping[str, Any], selection: Any | None = None) -> dict[str, MetricSummary]:
    """Summarize all six per-sample metrics (never ratios of sums)."""
    missing = [key for key in METRIC_NAMES if key not in metrics]
    if missing:
        raise ValueError(f"Missing metrics: {missing}.")
    result = {name: summarize_metric_values(metrics[name], selection) for name in METRIC_NAMES}
    n = {item.n_selected for item in result.values()}
    if len(n) != 1:
        raise ValueError("Metric arrays must have identical lengths.")
    return result


def compute_classwise_optical_metrics(
    observables: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
    selection: Any | None = None,
) -> dict[str, ClasswiseMetricSummary]:
    """Compute all six metrics per true class, with explicit valid counts."""
    data = validate_optical_observables(observables)
    labels = data["true_label"]
    selected = _selection_mask(selection, len(labels))
    calculated = compute_optical_metrics(data) if metrics is None else metrics
    missing = [key for key in METRIC_NAMES if key not in calculated]
    if missing:
        raise ValueError(f"Missing metrics: {missing}.")
    result = {}
    for name in METRIC_NAMES:
        arr = np.asarray(calculated[name], dtype=np.float64)
        if arr.shape != (len(labels),):
            raise ValueError(f"{name} must have shape ({len(labels)},).")
        summaries = [summarize_metric_values(arr, selected & (labels == cls)) for cls in range(NUM_CLASSES)]
        result[name] = ClasswiseMetricSummary(
            selected_counts=np.array([s.n_selected for s in summaries], dtype=np.int64),
            valid_counts=np.array([s.n_valid for s in summaries], dtype=np.int64),
            mean=np.array([s.mean for s in summaries]),
            std=np.array([s.std for s in summaries]),
            median=np.array([s.median for s in summaries]),
            p05=np.array([s.p05 for s in summaries]),
            p95=np.array([s.p95 for s in summaries]),
        )
    return result


def compute_conditional_optical_metrics(
    observables: Mapping[str, Any], metrics: Mapping[str, Any] | None = None
) -> dict[str, dict[str, MetricSummary]]:
    """Global metric summaries on correct predictions and errors separately."""
    data = validate_optical_observables(observables)
    calculated = compute_optical_metrics(data) if metrics is None else metrics
    correct = data["true_label"] == data["predicted_label"]
    return {
        "correct": summarize_optical_metrics(calculated, correct),
        "errors": summarize_optical_metrics(calculated, ~correct),
    }


def compute_optical_matrix(
    q: Any,
    true_label: Any,
    denominator: Any,
    selection: Any | None = None,
    *,
    name: str = "custom_optical_power_matrix",
    normalization: str = "custom",
    subset: str = "all",
) -> OpticalMatrix:
    """Mean per-sample q_k / denominator, conditioned on true class.

    Rows are true input classes, columns are detector channels. ``selected_counts``
    includes all selected samples; ``valid_counts`` counts positive denominators.
    A class with zero valid samples has an all-NaN row (never an all-zero row).
    """
    powers = np.asarray(q, dtype=np.float64)
    if powers.ndim != 2 or powers.shape[1] != NUM_CLASSES:
        raise ValueError(f"q must have shape (N, {NUM_CLASSES}).")
    n = len(powers)
    labels = _integer_labels(true_label, "true_label", n)
    den = np.asarray(denominator, dtype=np.float64)
    if den.shape != (n,):
        raise ValueError("denominator must have shape (N,).")
    if not np.all(np.isfinite(powers)) or np.any(powers < 0) or not np.all(np.isfinite(den)) or np.any(den < 0):
        raise ValueError("Powers and denominators must be finite and nonnegative.")
    selected = _selection_mask(selection, n)
    fractions = physical_ratio(powers, den[:, None])
    matrix = np.full((NUM_CLASSES, NUM_CLASSES), np.nan, dtype=np.float64)
    total_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    valid_counts = np.zeros(NUM_CLASSES, dtype=np.int64)
    for cls in range(NUM_CLASSES):
        chosen = selected & (labels == cls)
        valid = chosen & (den > 0)
        total_counts[cls] = int(np.count_nonzero(chosen))
        valid_counts[cls] = int(np.count_nonzero(valid))
        if valid_counts[cls] > 0:
            matrix[cls] = np.mean(fractions[valid], axis=0)
    return OpticalMatrix(
        name=name,
        normalization=normalization,
        subset=subset,
        values=matrix,
        selected_counts=total_counts,
        valid_counts=valid_counts,
    )


def compute_all_optical_matrices(observables: Mapping[str, Any]) -> dict[str, OpticalMatrix]:
    """Return exactly the seven matrices defined by the October 2026 framework.

    Three all-sample matrices (S, P, I), followed by four conditioned matrices
    (S_correct, S_errors, P_correct, P_errors). Input-normalized conditioned
    matrices are intentionally excluded in accordance with the framework.
    """
    data = validate_optical_observables(observables)
    q, labels = data["q"], data["true_label"]
    captured = q.sum(axis=1)
    correct = labels == data["predicted_label"]
    definitions = (
        (MATRIX_NAMES[0], "selectivity", "all", captured, None),
        (MATRIX_NAMES[1], "plane", "all", data["p_plane"], None),
        (MATRIX_NAMES[2], "input", "all", data["p_input"], None),
        (MATRIX_NAMES[3], "selectivity", "correct", captured, correct),
        (MATRIX_NAMES[4], "selectivity", "errors", captured, ~correct),
        (MATRIX_NAMES[5], "plane", "correct", data["p_plane"], correct),
        (MATRIX_NAMES[6], "plane", "errors", data["p_plane"], ~correct),
    )
    return {
        name: compute_optical_matrix(
            q,
            labels,
            denominator,
            selection,
            name=name,
            normalization=normalization,
            subset=subset,
        )
        for name, normalization, subset, denominator, selection in definitions
    }


def difference_optical_matrices(
    target: Mapping[str, OpticalMatrix],
    reference: Mapping[str, OpticalMatrix],
    names: tuple[str, ...] | None = None,
) -> dict[str, np.ndarray]:
    """Return target - reference matrices, retaining NaNs in undefined rows.

    Intended for the predefined alpha=0.20 vs alpha=0 comparison in Group 03.
    Both matrices must refer to the same normalization and population subset;
    class rows undefined in either experiment remain NaN in the difference.
    """
    selected_names = tuple(target) if names is None else names
    differences: dict[str, np.ndarray] = {}
    for name in selected_names:
        if name not in target or name not in reference:
            raise KeyError(f"Matrix {name!r} is missing from target or reference.")
        a, b = target[name], reference[name]
        if a.normalization != b.normalization or a.subset != b.subset or a.values.shape != b.values.shape:
            raise ValueError(f"Incompatible matrices for {name!r}.")
        differences[name] = a.values - b.values
    return differences


def validate_optical_accounting(observables: Mapping[str, Any]) -> dict[str, int | float]:
    """Report physical/numerical diagnostics without altering measured ratios.

    A throughput above 1 is reported, not clamped or automatically assumed to
    be physically impossible: interpretation requires inspecting propagation,
    discretization, boundary conditions and power conventions.
    """
    data = validate_optical_observables(observables)
    qsum = data["q"].sum(axis=1)
    metrics = compute_optical_metrics(data)
    t = metrics["window_throughput"]
    c = metrics["eta_patches_plane"]
    return {
        "n_samples": int(len(qsum)),
        "n_positive_input": int(np.count_nonzero(data["p_input"] > 0)),
        "n_positive_plane": int(np.count_nonzero(data["p_plane"] > 0)),
        "n_positive_capture": int(np.count_nonzero(qsum > 0)),
        "n_window_throughput_above_one": int(np.count_nonzero(t > 1 + POWER_ACCOUNTING_RTOL)),
        "n_capture_efficiency_above_one": int(np.count_nonzero(c > 1 + POWER_ACCOUNTING_RTOL)),
        "max_window_throughput": float(np.nanmax(t)) if np.any(np.isfinite(t)) else float("nan"),
        "max_capture_efficiency": float(np.nanmax(c)) if np.any(np.isfinite(c)) else float("nan"),
    }


def verify_optical_identities(
    observables: Mapping[str, Any],
    metrics: Mapping[str, Any] | None = None,
    matrices: Mapping[str, OpticalMatrix] | None = None,
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> dict[str, int]:
    """Assert sample-wise power identities and the matrix diagonal/row rules.

    Raises AssertionError on inconsistent results. For all seven matrices,
    checks selected/valid counts, undefined rows, and each defined row against
    means of independently calculated per-sample fractions. Also checks the
    documented diagonal and row-sum links to class-specific scalar metrics.
    """
    data = validate_optical_observables(observables)
    measured = compute_optical_metrics(data) if metrics is None else metrics
    calculated = compute_all_optical_matrices(data) if matrices is None else matrices
    if any(name not in measured for name in METRIC_NAMES):
        raise ValueError("Incomplete optical metrics supplied for verification.")
    if any(name not in calculated for name in MATRIX_NAMES):
        raise ValueError("Incomplete optical matrices supplied for verification.")

    q, labels = data["q"], data["true_label"]
    captured = q.sum(axis=1)
    valid_chain = (data["p_input"] > 0) & (data["p_plane"] > 0) & (captured > 0)
    t = np.asarray(measured["window_throughput"])
    c = np.asarray(measured["eta_patches_plane"])
    s = np.asarray(measured["true_class_selectivity"])
    np.testing.assert_allclose(
        (t * c)[valid_chain],
        np.asarray(measured["eta_patches_input"])[valid_chain],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        (c * s)[valid_chain],
        np.asarray(measured["eta_correct_plane"])[valid_chain],
        rtol=rtol,
        atol=atol,
    )
    np.testing.assert_allclose(
        (t * c * s)[valid_chain],
        np.asarray(measured["eta_correct_input"])[valid_chain],
        rtol=rtol,
        atol=atol,
    )

    correct = labels == data["predicted_label"]
    n_rows_checked = 0
    for name in MATRIX_NAMES:
        matrix = calculated[name]
        if matrix.name != name:
            raise AssertionError(f"Matrix name mismatch: {name}.")
        denominator = {
            "selectivity": captured,
            "plane": data["p_plane"],
            "input": data["p_input"],
        }[matrix.normalization]
        subset = {
            "all": np.ones(len(labels), dtype=bool),
            "correct": correct,
            "errors": ~correct,
        }[matrix.subset]
        for cls in range(NUM_CLASSES):
            chosen = subset & (labels == cls)
            valid = chosen & (denominator > 0)
            assert matrix.selected_counts[cls] == np.count_nonzero(chosen)
            assert matrix.valid_counts[cls] == np.count_nonzero(valid)
            row = matrix.values[cls]
            if not np.any(valid):
                assert np.all(np.isnan(row)), f"Undefined row {cls} in {name} is not NaN."
                continue
            expected = np.mean(q[valid] / denominator[valid, None], axis=0)
            np.testing.assert_allclose(row, expected, rtol=rtol, atol=atol)
            if matrix.normalization == "selectivity":
                np.testing.assert_allclose(row.sum(), 1.0, rtol=rtol, atol=atol)
            elif matrix.normalization == "plane":
                np.testing.assert_allclose(
                    row.sum(),
                    np.mean(np.asarray(measured["eta_patches_plane"])[valid]),
                    rtol=rtol,
                    atol=atol,
                )
            else:
                np.testing.assert_allclose(
                    row.sum(),
                    np.mean(np.asarray(measured["eta_patches_input"])[valid]),
                    rtol=rtol,
                    atol=atol,
                )
            if matrix.normalization == "selectivity":
                metric_name = "true_class_selectivity"
            elif matrix.normalization == "plane":
                metric_name = "eta_correct_plane"
            else:
                metric_name = "eta_correct_input"
            np.testing.assert_allclose(
                row[cls],
                np.mean(np.asarray(measured[metric_name])[valid]),
                rtol=rtol,
                atol=atol,
            )
            n_rows_checked += 1
    return {
        "n_samples": len(labels),
        "n_positive_chain": int(np.count_nonzero(valid_chain)),
        "n_matrices_checked": len(MATRIX_NAMES),
        "n_defined_matrix_rows_checked": n_rows_checked,
    }


__all__ = [
    "NUM_CLASSES",
    "PRIMARY_METRICS",
    "DERIVED_METRICS",
    "METRIC_NAMES",
    "MATRIX_NAMES",
    "MetricSummary",
    "ClasswiseMetricSummary",
    "OpticalMatrix",
    "physical_ratio",
    "validate_optical_observables",
    "validate_optical_accounting",
    "compute_optical_metrics",
    "summarize_metric_values",
    "summarize_optical_metrics",
    "compute_classwise_optical_metrics",
    "compute_conditional_optical_metrics",
    "compute_optical_matrix",
    "compute_all_optical_matrices",
    "difference_optical_matrices",
    "verify_optical_identities",
]
