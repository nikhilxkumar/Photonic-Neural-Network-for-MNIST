"""Classification and optical metrics from per-sample detector powers.

Input ``obs`` is the dictionary returned by ``pnn.collect_observables``: ``q`` (N, 10) powers captured by
the ten detector regions, ``p_input`` and ``p_plane`` (N,) powers of the input and of the detector plane,
``true_label`` and ``predicted_label`` (N,). Powers are relative, not calibrated watts. Every ratio is
computed per sample; a zero denominator gives NaN, which the summaries exclude and count.
"""

import numpy as np

NUM_CLASSES = 10
OPTICAL_METRICS = (
    "window_throughput",  # P_plane / P_input: light still inside the window at the detector plane
    "eta_patches_plane",  # Q / P_plane: share of the plane captured by the ten regions (Q = sum_k q_k)
    "true_class_selectivity",  # q_true / Q: share of the captured light that lands on the correct region
    "eta_patches_input",  # Q / P_input
    "eta_correct_plane",  # q_true / P_plane
    "eta_correct_input",  # q_true / P_input
)
NORMALIZATIONS = ("selectivity", "plane", "input")  # denominators of the optical matrices: Q, P_plane, P_input
SUBSETS = ("all", "correct", "errors")


def ratio(numerator, denominator) -> np.ndarray:
    """Elementwise ``numerator / denominator``; NaN where the denominator is not positive."""
    num, den = np.broadcast_arrays(np.asarray(numerator, dtype=np.float64), np.asarray(denominator, dtype=np.float64))
    return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)


def classification(y_true, y_pred) -> dict:
    """Accuracy, confusion matrix (rows: true digit) and per-digit precision, recall, F1 and support."""
    y_true, y_pred = np.asarray(y_true, dtype=np.int64), np.asarray(y_pred, dtype=np.int64)
    confusion = np.bincount(y_true * NUM_CLASSES + y_pred, minlength=NUM_CLASSES**2).reshape(NUM_CLASSES, NUM_CLASSES)
    hits, support, predicted = np.diag(confusion), confusion.sum(axis=1), confusion.sum(axis=0)
    precision = np.divide(hits, predicted, out=np.zeros(NUM_CLASSES), where=predicted > 0)
    recall = np.divide(hits, support, out=np.zeros(NUM_CLASSES), where=support > 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(NUM_CLASSES), where=precision + recall > 0)
    return {
        "accuracy": float(hits.sum() / len(y_true)),
        "errors": int(len(y_true) - hits.sum()),
        "confusion": confusion,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support,
        "macro_f1": float(f1.mean()),
    }


def optical(obs) -> dict[str, np.ndarray]:
    """The six per-sample optical fractions (see ``OPTICAL_METRICS``)."""
    q, labels = np.asarray(obs["q"], dtype=np.float64), np.asarray(obs["true_label"])
    captured = q.sum(axis=1)
    true_power = q[np.arange(len(labels)), labels]
    return {
        "window_throughput": ratio(obs["p_plane"], obs["p_input"]),
        "eta_patches_plane": ratio(captured, obs["p_plane"]),
        "true_class_selectivity": ratio(true_power, captured),
        "eta_patches_input": ratio(captured, obs["p_input"]),
        "eta_correct_plane": ratio(true_power, obs["p_plane"]),
        "eta_correct_input": ratio(true_power, obs["p_input"]),
    }


def _subset(obs, subset: str) -> np.ndarray:
    """Boolean mask of the samples of a subset: all, correctly classified or misclassified."""
    correct = np.asarray(obs["true_label"]) == np.asarray(obs["predicted_label"])
    return {"all": np.ones_like(correct), "correct": correct, "errors": ~correct}[subset]


def summary(values, mask=None) -> dict:
    """Mean, median, 5th and 95th percentiles of the valid (finite) values, and the number of undefined ones."""
    values = np.asarray(values, dtype=np.float64)
    values = values if mask is None else values[mask]
    valid = values[np.isfinite(values)]
    if not len(valid):
        return {"mean": np.nan, "median": np.nan, "p05": np.nan, "p95": np.nan, "undefined": len(values)}
    p05, p95 = np.percentile(valid, [5, 95])
    return {
        "mean": float(valid.mean()),
        "median": float(np.median(valid)),
        "p05": float(p05),
        "p95": float(p95),
        "undefined": int(len(values) - len(valid)),
    }


def by_class(obs, values) -> np.ndarray:
    """Mean of per-sample ``values`` for each true digit (NaN-aware), shape (10,)."""
    values, labels = np.asarray(values, dtype=np.float64), np.asarray(obs["true_label"])
    return np.array([np.nanmean(values[labels == c]) if np.any(labels == c) else np.nan for c in range(NUM_CLASSES)])


def matrix(obs, normalization: str = "selectivity", subset: str = "all") -> np.ndarray:
    """Mean ``q_k / denominator`` per true digit (rows) and detector channel (columns), shape (10, 10).

    ``normalization``: ``selectivity`` (denominator Q, each row sums to 1), ``plane`` (P_plane) or ``input``
    (P_input). ``subset``: ``all``, ``correct`` or ``errors``. A digit without valid samples is a NaN row.
    """
    q = np.asarray(obs["q"], dtype=np.float64)
    denominator = {"selectivity": q.sum(axis=1), "plane": obs["p_plane"], "input": obs["p_input"]}[normalization]
    fractions, keep = ratio(q, np.asarray(denominator)[:, None]), _subset(obs, subset)
    labels = np.asarray(obs["true_label"])
    result = np.full((NUM_CLASSES, NUM_CLASSES), np.nan)
    for c in range(NUM_CLASSES):
        chosen = keep & (labels == c) & (np.asarray(denominator) > 0)
        if chosen.any():
            result[c] = fractions[chosen].mean(axis=0)
    return result
