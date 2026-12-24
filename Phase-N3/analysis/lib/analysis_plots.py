"""Matplotlib figures for photonic neural network analysis.

Plotting only; numerical metrics and selection are delegated to
analysis_common.py and optical_metrics.py. No TensorFlow imports, no model
retraining, no test-driven checkpoint selection, no bootstrap.

Intended usage:
    from analysis.lib import analysis_plots as ap
    fig, axes = ap.plot_learning_curves(runs01, scale="shared", ncols=4)
    ap.save_figure(fig, "group01_learning_shared")

Scales and methodology:
- Accuracy and optical efficiency are displayed in percent, not fractions.
- Optical undefined values remain NaN and are visibly masked, never zeroed.
- P05-P95 intervals describe sample distributions, not confidence intervals.
- Epoch time includes validation; it is not a gradient-only benchmark.
- Group 03 alpha=0.20 is a predeclared case study and alpha=0 a control.
- The alpha sweep on test is descriptive, not a test-set model selection rule.
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from . import analysis_common as ac
from . import optical_metrics as om

# Color-blind friendly, print-ready palette; styles also use different markers.
NAVY = "#15263F"
BLUE = "#2563B8"
TEAL = "#087F76"
ORANGE = "#DA8319"
PURPLE = "#7256A8"
SLATE = "#64748B"
RED = "#BA4554"
GRID = "#DFE5EC"
PAPER = "#FFFFFF"
SOFT = "#F2F5F9"
PALETTE = (BLUE, TEAL, ORANGE, PURPLE, RED, SLATE)

METRIC_LABELS = {
    "window_throughput": "Window Throughput",
    "eta_patches_plane": "Detector Capture Efficiency",
    "true_class_selectivity": "True-Class Selectivity",
    "eta_patches_input": "End-to-End Detector Capture",
    "eta_correct_plane": "True-Class Plane Efficiency",
    "eta_correct_input": "End-to-End True-Class Efficiency",
}
MATRIX_LABELS = {
    "optical_power_matrix_selectivity": "Selectivity (all predictions)",
    "optical_power_matrix_plane": "Plane efficiency (all predictions)",
    "optical_power_matrix_input": "End-to-end efficiency (all predictions)",
    "optical_power_matrix_selectivity_correct": "Selectivity (correct predictions)",
    "optical_power_matrix_selectivity_errors": "Selectivity (misclassified samples)",
    "optical_power_matrix_plane_correct": "Plane efficiency (correct predictions)",
    "optical_power_matrix_plane_errors": "Plane efficiency (misclassified samples)",
}
NORMALIZATION_LABELS = {
    "selectivity": "Captured detector power (%)",
    "plane": "Detector-plane power (%)",
    "input": "Input power (%)",
}

RC = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",  # DejaVu Sans has no semibold face
    "axes.labelsize": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": NAVY,
    "text.color": NAVY,
    "xtick.color": SLATE,
    "ytick.color": SLATE,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": GRID,
    "grid.alpha": 0.65,
    "grid.linewidth": 0.7,
    "lines.linewidth": 2.0,
    "lines.markersize": 5,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "savefig.transparent": False,
    "svg.fonttype": "none",  # Keep text editable/searchable in SVG.
    "pdf.fonttype": 42,
}


@contextmanager
def academic_style():
    """Temporarily apply consistent academic figure styling, without global side effects."""
    with mpl.rc_context(rc=RC):
        yield


def _axes_style(ax: Any, *, grid_axis: str = "y") -> None:
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


# Vertical padding (inches) that keeps the figure title clear of panel titles at any DPI.
_TITLE_H_PAD = 0.1


def figure_title(fig: mpl.figure.Figure, text: str, *, fontsize: float = 14) -> None:
    fig.suptitle(text, fontsize=fontsize, weight="bold")
    engine = fig.get_layout_engine()
    if engine is not None and hasattr(engine, "set"):
        engine.set(h_pad=_TITLE_H_PAD)


_LABEL_BOX = dict(boxstyle="round,pad=0.12", facecolor=PAPER, edgecolor="none", alpha=0.85)
_LABEL_OFFSETS = ((6, 5), (6, -5), (-6, 5), (-6, -5), (6, 15), (6, -15), (-6, 15), (-6, -15))


def _annotate_points(
    ax: Any, xs: Sequence[float], ys: Sequence[float], labels: Sequence[str], *, fontsize: float = 8
) -> None:
    """Label points, trying several offsets so labels avoid each other and the markers."""
    fig = ax.figure
    try:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
    except (AttributeError, NotImplementedError):
        renderer = None
    points = [ax.transData.transform((x, y)) for x, y in zip(xs, ys)]
    marker_boxes = [mpl.transforms.Bbox.from_extents(px - 5, py - 5, px + 5, py + 5) for px, py in points]
    area = ax.bbox
    placed: list[Any] = []
    for (x, y), label in zip(zip(xs, ys), labels):
        chosen = None
        for dx, dy in _LABEL_OFFSETS:
            text = ax.annotate(
                label,
                (x, y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=fontsize,
                color=NAVY,
                ha="left" if dx > 0 else "right",
                va="bottom" if dy > 0 else "top",
                bbox=_LABEL_BOX,
            )
            if renderer is None:
                chosen = text
                break
            box = text.get_window_extent(renderer)
            inside = box.x0 >= area.x0 and box.x1 <= area.x1 and box.y0 >= area.y0 and box.y1 <= area.y1
            clear = not any(box.overlaps(other) for other in placed + marker_boxes)
            if inside and clear:
                chosen = text
                placed.append(box)
                break
            text.remove()
        if chosen is None:
            text = ax.annotate(
                label,
                (x, y),
                xytext=_LABEL_OFFSETS[0],
                textcoords="offset points",
                fontsize=fontsize,
                color=NAVY,
                ha="left",
                va="bottom",
                bbox=_LABEL_BOX,
            )
            if renderer is not None:
                placed.append(text.get_window_extent(renderer))


def _valid_runs(records: Sequence[ac.RunRecord], *, group: str | None = None) -> list[ac.RunRecord]:
    runs = list(records)
    if not runs:
        raise ValueError("At least one completed training run is required.")
    if any(not isinstance(item, ac.RunRecord) for item in runs):
        raise TypeError("All runs must be analysis_common.RunRecord objects.")
    if group is not None and any(item.group != group for item in runs):
        raise ValueError(f"Expected only runs from {group}.")
    if len({run.name for run in runs}) != len(runs):
        raise ValueError("Duplicate run identities are not allowed in one figure.")
    return runs


def _run_short_label(run: ac.RunRecord) -> str:
    if run.group == ac.GROUP_01:
        return f"{run.config['phase_pixel_lambda']:g}λ / L{run.config['num_phase_layers']}"
    if run.group == ac.GROUP_02:
        return f"M={run.mask_pixels}"
    if run.group == ac.GROUP_03:
        return f"α={float(run.config['alpha_focus']):g}"
    return run.run_id


def _range_with_padding(
    values: np.ndarray, *, low: float | None = None, high: float | None = None, min_pad: float = 0.4
) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if not len(finite):
        raise ValueError("Cannot scale a plot without finite values.")
    lo, hi = float(finite.min()), float(finite.max())
    pad = max(min_pad, (hi - lo) * 0.12)
    lower = lo - pad if low is None else max(low, lo - pad)
    upper = hi + pad if high is None else min(high, hi + pad)
    if lower >= upper:
        lower, upper = lo - pad, hi + pad
    return lower, upper


def _subplot_grid(count: int, ncols: int, *, panel_w: float = 3.55, panel_h: float = 2.7):
    if ncols < 1:
        raise ValueError("ncols must be a positive integer.")
    ncols = min(ncols, count)
    nrows = math.ceil(count / ncols)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(panel_w * ncols, panel_h * nrows), squeeze=False, layout="constrained"
    )
    for ax in axes.flat[count:]:
        ax.set_visible(False)
    return fig, axes


def plot_learning_curves(
    records: Sequence[ac.RunRecord],
    *,
    scale: str = "shared",
    ncols: int = 4,
    panel_size: tuple[float, float] | None = None,
    y_limits: tuple[float, float] | Mapping[str, tuple[float, float]] | None = None,
    mark_best_epoch: bool = True,
):
    """Train and validation accuracy in percent; exactly two scale modes.

    scale='shared': one common y range across all training runs.
    scale='independent': tight y range individually for each panel.
    panel_size is the (width, height) in inches of one panel; by default a compact panel for many runs.
    y_limits may be a (min_pct, max_pct) for all panels or a mapping keyed by
    run.name or run_id, overriding auto ranges for matching panels.
    """
    runs = _valid_runs(records)
    if scale not in ("shared", "independent"):
        raise ValueError("scale must be 'shared' or 'independent'.")
    if y_limits is not None and not isinstance(y_limits, Mapping):
        if len(y_limits) != 2 or not np.all(np.isfinite(y_limits)) or y_limits[0] >= y_limits[1]:
            raise ValueError("y_limits must be an increasing pair of finite percentages.")
    all_values = np.concatenate([np.r_[r.history["accuracy"], r.history["val_accuracy"]] * 100 for r in runs])
    common_limits = _range_with_padding(all_values, low=0, high=100)
    with academic_style():
        fig, axes = _subplot_grid(len(runs), ncols, **({} if panel_size is None else
                                                      {"panel_w": panel_size[0], "panel_h": panel_size[1]}))
        panel_cols = axes.shape[1]
        for position, (run, ax) in enumerate(zip(runs, axes.flat)):
            epoch = run.history["epoch"]
            train = run.history["accuracy"] * 100
            val = run.history["val_accuracy"] * 100
            ax.plot(epoch, train, color=BLUE, marker="o", markersize=3.5, label="Train accuracy")
            ax.plot(
                epoch,
                val,
                color=ORANGE,
                marker="s",
                markersize=3.5,
                linestyle="--",
                label="Validation accuracy (○ selected checkpoint)",
            )
            if mark_best_epoch:
                idx = int(run.summary["best_epoch"]) - 1
                ax.scatter([epoch[idx]], [val[idx]], s=70, facecolors="none", edgecolors=NAVY, linewidths=1.2, zorder=5)
            ax.set_title(_run_short_label(run), pad=9)
            # Per-panel x label on the last visible row (supxlabel would collide with the legend).
            if position + panel_cols >= len(runs):
                ax.set_xlabel("Epoch")
            if isinstance(y_limits, Mapping):
                limit = y_limits.get(run.name, y_limits.get(run.run_id))
                if limit is None:
                    limit = (
                        common_limits if scale == "shared" else _range_with_padding(np.r_[train, val], low=0, high=100)
                    )
            else:
                limit = (
                    y_limits
                    if y_limits is not None
                    else (
                        common_limits if scale == "shared" else _range_with_padding(np.r_[train, val], low=0, high=100)
                    )
                )
            if len(limit) != 2 or not np.all(np.isfinite(limit)) or limit[0] >= limit[1]:
                raise ValueError(f"Invalid percentage y-limits for {run.name}.")
            ax.set_ylim(*limit)
            ax.set_xlim(0.8, max(2, float(epoch[-1]) + 0.2))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            _axes_style(ax)
        fig.supylabel("Accuracy (%)")
        figure_title(fig, f"Training and validation accuracy | {scale.capitalize()} scale", fontsize=15)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, ncol=2, loc="outside lower center", frameon=False)
    return fig, axes


def plot_accuracy_by_layers(records: Sequence[ac.RunRecord]):
    """Group 01: best validation accuracy and mean epoch time versus L, one line per pixel size."""
    runs = _valid_runs(records, group=ac.GROUP_01)
    px_values = sorted({float(r.config["phase_pixel_lambda"]) for r in runs})
    with academic_style():
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.8), layout="constrained")
        for idx, px in enumerate(px_values):
            subset = sorted(
                (r for r in runs if float(r.config["phase_pixel_lambda"]) == px),
                key=lambda r: int(r.config["num_phase_layers"]),
            )
            x = np.asarray([int(r.config["num_phase_layers"]) for r in subset])
            style = dict(
                marker="o" if idx % 2 == 0 else "s",
                color=PALETTE[idx % len(PALETTE)],
                linestyle="-" if idx % 2 == 0 else "--",
                label=f"Phase pixel {px:g}λ",
            )
            axes[0].plot(x, [100 * r.best_val_accuracy for r in subset], **style)
            axes[1].plot(x, [r.average_epoch_seconds for r in subset], **style)
        axes[0].set_ylabel("Best validation accuracy (%)")
        axes[0].set_title("Classification")
        axes[1].set_ylabel("Mean epoch time (s, incl. validation)")
        axes[1].set_ylim(bottom=0)
        axes[1].set_title("Training cost")
        for ax in axes:
            ax.set_xlabel("Number of phase masks (L)")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            _axes_style(ax)
        axes[0].legend(frameon=False, loc="lower right")
        figure_title(fig, "Group 01 | Accuracy and training cost versus depth")
    return fig, axes


def plot_accuracy_by_resolution(records: Sequence[ac.RunRecord], *, selection: ac.Group02Selection | None = None):
    """Group 02: best validation accuracy, threshold and preselected minimum M."""
    runs = sorted(_valid_runs(records, group=ac.GROUP_02), key=lambda r: r.mask_pixels)
    if selection is not None and selection.selected.name not in {r.name for r in runs}:
        raise ValueError("Selection does not belong to the supplied Group 02 runs.")
    x = [r.mask_pixels for r in runs]
    y = [100 * r.best_val_accuracy for r in runs]
    with academic_style():
        fig, ax = plt.subplots(figsize=(9.6, 5.4), layout="constrained")
        ax.plot(x, y, "o-", color=BLUE)
        if selection is not None:
            cutoff = 100 * selection.threshold_val_accuracy
            ax.axhline(
                cutoff,
                color=ORANGE,
                linestyle="--",
                linewidth=1.5,
                label=f"Within {selection.tolerance_percentage_points:g} pp of maximum",
            )
            chosen = selection.selected
            ax.scatter(
                [chosen.mask_pixels],
                [100 * chosen.best_val_accuracy],
                s=180,
                facecolors="none",
                edgecolors=TEAL,
                linewidths=2.1,
                zorder=4,
                label=f"Selected M={chosen.mask_pixels}",
            )
            ax.legend(frameon=False, loc="lower right")
        # Log spacing keeps the dense low-M samples readable across 10..200.
        ax.set_xscale("log")
        ax.set_xticks(x, [str(m) for m in x])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_xlabel("Trainable phase pixels per mask side (M, log scale)")
        ax.set_ylabel("Best validation accuracy (%)")
        ax.set_ylim(*_range_with_padding(np.asarray(y), low=0, high=100))
        ax.set_title("Group 02 | Accuracy versus phase-mask resolution")
        _axes_style(ax)
    return fig, ax


def _classification_report(item: ac.ClassificationReport | ac.TestEvaluation) -> ac.ClassificationReport:
    if isinstance(item, ac.TestEvaluation):
        return item.classification
    if isinstance(item, ac.ClassificationReport):
        return item
    raise TypeError("Pass a ClassificationReport or a TestEvaluation.")


def _plot_matrix_image(
    ax: Any,
    values: np.ndarray,
    *,
    title: str,
    cmap: str,
    vmin: float,
    vmax: float,
    annotate: bool,
    diverging: bool = False,
    annotation_size: float = 6.7,
    label_decimals: int | None = None,
    x_label: str = "Detector channel",
):
    """Draw a numeric 10x10 matrix, preserving absent/undefined rows in light gray."""
    arr = np.asarray(values, dtype=float)
    if arr.shape != (om.NUM_CLASSES, om.NUM_CLASSES):
        raise ValueError("Heatmap data must have shape (10, 10).")
    if not np.all(np.isfinite(arr) | np.isnan(arr)):
        raise ValueError("Heatmaps cannot contain +/- infinity.")
    color_map = mpl.colormaps[cmap].with_extremes(bad="#E8EAF0")
    masked = np.ma.masked_invalid(arr)
    image = ax.imshow(masked, cmap=color_map, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
    ax.set_xticks(range(om.NUM_CLASSES))
    ax.set_yticks(range(om.NUM_CLASSES))
    ax.set_xticklabels(range(om.NUM_CLASSES), fontsize=8)
    ax.set_yticklabels(range(om.NUM_CLASSES), fontsize=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel("True digit")
    ax.set_title(title, fontsize=10.5, pad=10)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if annotate:
        fraction = max(abs(vmin), abs(vmax))
        decimals = (
            label_decimals
            if label_decimals is not None
            else (3 if fraction < 0.1 else (2 if fraction < 1 else (1 if fraction < 10 else 0)))
        )
        threshold = (vmin + vmax) / 2
        for row in range(om.NUM_CLASSES):
            for col in range(om.NUM_CLASSES):
                v = arr[row, col]
                if np.isnan(v):
                    text = "-"
                    text_color = SLATE
                else:
                    text = f"{v:+.{decimals}f}" if diverging else f"{v:.{decimals}f}"
                    text_color = (
                        PAPER if (abs(v) >= 0.65 * max(abs(vmin), abs(vmax)) if diverging else v >= threshold) else NAVY
                    )
                ax.text(col, row, text, ha="center", va="center", fontsize=annotation_size, color=text_color)
    return image


def plot_confusion_matrices(report: ac.ClassificationReport | ac.TestEvaluation, *, annotate: bool = True):
    """Side-by-side counts and row-normalized test confusion matrices."""
    data = _classification_report(report)
    count = np.asarray(data.confusion_counts, dtype=float)
    pct = np.asarray(data.confusion_normalized, dtype=float) * 100
    with academic_style():
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.9), layout="constrained")
        im1 = _plot_matrix_image(
            axes[0],
            count,
            title="Confusion matrix | Counts",
            cmap="Blues",
            vmin=0,
            vmax=max(1, float(np.nanmax(count))),
            annotate=annotate,
            label_decimals=0,
            x_label="Predicted digit",
        )
        im2 = _plot_matrix_image(
            axes[1],
            pct,
            title="Confusion matrix | Row-normalized (%)",
            cmap="Blues",
            vmin=0,
            vmax=100,
            annotate=annotate,
            label_decimals=1,
            x_label="Predicted digit",
        )
        fig.colorbar(im1, ax=axes[0], shrink=0.76, pad=0.02).set_label("Samples")
        fig.colorbar(im2, ax=axes[1], shrink=0.76, pad=0.02).set_label("Row percentage (%)")
        figure_title(fig, f"MNIST Test | Accuracy {100 * data.accuracy:.2f}%")
    return fig, axes


def plot_per_class_scores(report: ac.ClassificationReport | ac.TestEvaluation):
    """Precision, recall and F1 per MNIST digit (dot plot), plus macro F1 reference."""
    data = _classification_report(report)
    digits = np.arange(om.NUM_CLASSES)
    with academic_style():
        fig, ax = plt.subplots(figsize=(10, 4.8), layout="constrained")
        for offset, (values, name, color, marker) in zip(
            (-0.22, 0.0, 0.22),
            (
                (data.per_class_precision, "Precision", BLUE, "o"),
                (data.per_class_recall, "Recall", TEAL, "s"),
                (data.per_class_f1, "F1 score", ORANGE, "D"),
            ),
        ):
            ax.scatter(digits + offset, 100 * values, marker=marker, color=color, s=42, zorder=3, label=name)
        ax.axhline(
            100 * data.macro_f1,
            color=SLATE,
            linestyle=":",
            linewidth=1.4,
            label=f"Macro F1 = {100 * data.macro_f1:.2f}%",
        )
        for boundary in digits[:-1] + 0.5:
            ax.axvline(boundary, color=GRID, linewidth=0.8, zorder=1)
        ax.set_xticks(digits)
        ax.set_xlim(-0.5, om.NUM_CLASSES - 0.5)
        ax.set_xlabel("True MNIST digit")
        ax.set_ylabel("Score (%)")
        ax.set_ylim(
            *_range_with_padding(
                np.r_[data.per_class_precision, data.per_class_recall, data.per_class_f1] * 100, low=0, high=100
            )
        )
        ax.set_title("Test classification performance by digit")
        fig.legend(*ax.get_legend_handles_labels(), frameon=False, ncols=4, loc="outside lower center")
        _axes_style(ax)
    return fig, ax


def plot_top_confusions(report: ac.ClassificationReport | ac.TestEvaluation, *, n_pairs: int = 7):
    """Most frequent directional misclassification pairs from the test set."""
    data = _classification_report(report)
    if n_pairs < 1:
        raise ValueError("n_pairs must be positive.")
    count = data.confusion_counts.copy()
    np.fill_diagonal(count, 0)
    tuples = [
        (int(count[i, j]), i, j)
        for i in range(om.NUM_CLASSES)
        for j in range(om.NUM_CLASSES)
        if i != j and count[i, j] > 0
    ]
    tuples.sort(key=lambda entry: (-entry[0], entry[1], entry[2]))
    top = tuples[:n_pairs]
    with academic_style():
        fig, ax = plt.subplots(figsize=(9.1, 4.8), layout="constrained")
        if top:
            values = [entry[0] for entry in top][::-1]
            labels = [f"{i} -> {j}" for _, i, j in top][::-1]
            ax.barh(labels, values, color=BLUE, height=0.7)
            for index, v in enumerate(values):
                ax.text(v + max(values) * 0.01, index, str(v), va="center", fontsize=9)
            ax.set_xlim(0, max(values) * 1.16)
        else:
            ax.text(
                0.5, 0.5, "No misclassifications in this test set", transform=ax.transAxes, ha="center", va="center"
            )
            ax.set_xlim(0, 1)
        ax.set_xlabel("Number of misclassified test images")
        ax.set_ylabel("True digit -> predicted digit")
        ax.set_title("Most frequent classification errors")
        _axes_style(ax, grid_axis="x")
    return fig, ax


def _test_evaluation(item: ac.TestEvaluation) -> ac.TestEvaluation:
    if not isinstance(item, ac.TestEvaluation):
        raise TypeError("This plot requires an analysis_common.TestEvaluation.")
    return item


def plot_optical_summary(evaluation: ac.TestEvaluation):
    """Per-image distribution of the six metrics, each on its own percentage scale.

    Thin bar: P05-P95, thick bar: P25-P75 (sample percentiles, not confidence intervals).
    """
    ev = _test_evaluation(evaluation)
    with academic_style():
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 4.4), layout="constrained")
        for ax, name in zip(axes.flat, om.METRIC_NAMES):
            s = ev.optical_summary[name]
            color = BLUE if name in om.PRIMARY_METRICS else TEAL
            if s.n_valid:
                ax.plot(
                    [100 * s.p05, 100 * s.p95],
                    [0, 0],
                    color=color,
                    alpha=0.45,
                    linewidth=2.2,
                    solid_capstyle="butt",
                    label="P05–P95 of test images",
                )
                ax.plot(
                    [100 * s.p25, 100 * s.p75],
                    [0, 0],
                    color=color,
                    alpha=0.85,
                    linewidth=10,
                    solid_capstyle="butt",
                    label="P25–P75",
                )
                ax.scatter([100 * s.median], [0], marker="|", s=340, color=NAVY, zorder=4, label="Median")
                ax.scatter(
                    [100 * s.mean],
                    [0],
                    marker="o",
                    s=52,
                    color=PAPER,
                    edgecolors=NAVY,
                    linewidths=1.6,
                    zorder=5,
                    label="Mean",
                )
                ax.text(100 * s.mean, 0.5, f"mean {100 * s.mean:.3g}%", ha="center", fontsize=8.5)
                if s.n_undefined:
                    ax.text(
                        1,
                        -0.85,
                        f"{s.n_undefined} undefined",
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        fontsize=7.5,
                        color=SLATE,
                    )
            else:
                ax.text(0.5, 0.5, "undefined", transform=ax.transAxes, ha="center", color=SLATE)
            ax.set_ylim(-1, 1)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xlabel("Optical power fraction (%)", fontsize=8.5)
            ax.set_title(METRIC_LABELS[name], fontsize=10.5, color=color)
            _axes_style(ax, grid_axis="x")
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False)
        figure_title(fig, f"Optical metrics on MNIST Test | {ev.run.run_id} | primary (blue) and derived (teal)")
    return fig, axes


def plot_classwise_optical_metrics(evaluation: ac.TestEvaluation, *, metrics: Sequence[str] = om.PRIMARY_METRICS):
    """Per-digit mean optical efficiency (dot plot); dashed line is the all-sample mean."""
    ev = _test_evaluation(evaluation)
    names = tuple(metrics)
    if not names or any(name not in om.METRIC_NAMES for name in names):
        raise ValueError("metrics must contain supported optical metric names.")
    with academic_style():
        fig, axes = plt.subplots(
            1, len(names), figsize=(max(6, 4.3 * len(names)), 4.2), squeeze=False, layout="constrained"
        )
        for i, name in enumerate(names):
            ax = axes[0, i]
            color = PALETTE[i % len(PALETTE)]
            means = ev.optical_by_class[name].mean * 100
            ax.scatter(np.arange(om.NUM_CLASSES), means, marker="o", s=48, color=color, zorder=3)
            ax.axhline(
                100 * ev.optical_summary[name].mean, color=SLATE, linestyle="--", linewidth=1.2, label="All test images"
            )
            ax.set_xticks(np.arange(om.NUM_CLASSES))
            ax.set_xlabel("True digit")
            ax.set_ylabel("Mean fraction (%)")
            ax.set_title(METRIC_LABELS[name], fontsize=10.2)
            _axes_style(ax)
        axes[0, 0].legend(frameon=False, loc="best", fontsize=8)
        figure_title(fig, f"Optical metrics by true digit | {ev.run.run_id}")
    return fig, axes


def _matrix_collection(item: ac.TestEvaluation | Mapping[str, om.OpticalMatrix]) -> Mapping[str, om.OpticalMatrix]:
    matrices = item.optical_matrices if isinstance(item, ac.TestEvaluation) else item
    if not isinstance(matrices, Mapping):
        raise TypeError("Use a TestEvaluation or a mapping of named OpticalMatrix objects.")
    return matrices


def plot_optical_matrix_grid(
    matrices: ac.TestEvaluation | Mapping[str, om.OpticalMatrix],
    *,
    names: Sequence[str] = om.MATRIX_NAMES[:3],
    ncols: int | None = None,
    annotate: bool | None = None,
    scales: Mapping[str, tuple[float, float]] | None = None,
):
    """Heatmaps for the 3 main or 4 conditioned optical matrices.

    `scales`, when supplied, maps normalization to (min,max) as *fractions*;
    values and colorbars are displayed as percentages. Defaults share a
    color scale within a normalization family (correct versus errors). Other
    normalization types get separate scales, avoiding invisible small values.
    """
    collection = _matrix_collection(matrices)
    selected = tuple(names)
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("names must be a nonempty sequence of distinct matrix names.")
    if any(name not in collection for name in selected):
        raise KeyError(f"Missing optical matrices: {set(selected) - set(collection)}")
    for name in selected:
        if not isinstance(collection[name], om.OpticalMatrix):
            raise TypeError(f"{name} must be an OpticalMatrix.")
    if annotate is None:
        annotate = len(selected) <= 4
    ncols = min(len(selected), ncols or (3 if len(selected) == 3 else 2))
    max_by_normalization: dict[str, float] = {}
    for name in selected:
        mat = collection[name]
        finite = mat.values[np.isfinite(mat.values)]
        if len(finite):
            max_by_normalization[mat.normalization] = max(
                max_by_normalization.get(mat.normalization, 0), float(finite.max()) * 100
            )
    with academic_style():
        fig, axes = _subplot_grid(len(selected), ncols, panel_w=5.6, panel_h=5.25)
        for ax, name in zip(axes.flat, selected):
            mat = collection[name]
            if scales and mat.normalization in scales:
                low, high = scales[mat.normalization]
                if not (np.isfinite(low) and np.isfinite(high) and 0 <= low < high):
                    raise ValueError("Optical scales must be increasing nonnegative fractions.")
                vmin, vmax = 100 * low, 100 * high
            else:
                vmin, vmax = 0.0, max(max_by_normalization.get(mat.normalization, 0), 1e-10)
            image = _plot_matrix_image(
                ax,
                mat.values * 100,
                title=MATRIX_LABELS.get(name, name),
                cmap="Blues",
                vmin=vmin,
                vmax=vmax,
                annotate=annotate,
            )
            bar = fig.colorbar(image, ax=ax, shrink=0.73, pad=0.02)
            bar.set_label(NORMALIZATION_LABELS.get(mat.normalization, "Power (%)"), fontsize=8.5)
            if np.any(mat.valid_counts == 0):
                ax.text(
                    0.5,
                    -0.23,
                    "Gray row: no samples with a defined denominator",
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=8,
                    color=SLATE,
                )
        figure_title(fig, "Optical power distribution | MNIST Test", fontsize=15)
    return fig, axes


def plot_optical_control_comparison(
    target: ac.TestEvaluation, control: ac.TestEvaluation, *, normalization: str = "selectivity", annotate: bool = True
):
    """Group 03: alpha=0 control, alpha=0.20 target, and target-minus-control.

    Input matrices are already aggregated on test. Color ranges are identical
    for the two absolute power maps, with a zero-centered diverging delta map.
    Undefined class rows stay NaN in the differences. Do not interpret this
    figure as post-hoc selection of the best test-set alpha.
    """
    target = _test_evaluation(target)
    control = _test_evaluation(control)
    if normalization not in ("selectivity", "plane", "input"):
        raise ValueError("normalization must be 'selectivity', 'plane' or 'input'.")
    if target.run.group != ac.GROUP_03 or control.run.group != ac.GROUP_03:
        raise ValueError("Optical control comparison is defined for Group 03 runs.")
    if not math.isclose(float(target.run.config["alpha_focus"]), ac.REFERENCE_ALPHA, abs_tol=1e-12):
        raise ValueError("The case-study alpha must be 0.20, as predeclared.")
    if not math.isclose(float(control.run.config["alpha_focus"]), 0.0, abs_tol=1e-12):
        raise ValueError("The control alpha must be 0.00.")
    name = {"selectivity": om.MATRIX_NAMES[0], "plane": om.MATRIX_NAMES[1], "input": om.MATRIX_NAMES[2]}[normalization]
    a = target.optical_matrices[name]
    b = control.optical_matrices[name]
    if a.normalization != b.normalization or a.subset != "all" or b.subset != "all":
        raise ValueError("Both matrices need identical all-sample normalizations.")
    delta = (a.values - b.values) * 100
    finite_abs = np.r_[a.values[np.isfinite(a.values)], b.values[np.isfinite(b.values)]] * 100
    vmax = max(1e-9, float(finite_abs.max()) if len(finite_abs) else 0.0)
    finite_delta = np.abs(delta[np.isfinite(delta)])
    max_diff = max(1e-9, float(finite_delta.max()) if len(finite_delta) else 0.0)
    with academic_style():
        fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.8), layout="constrained")
        im0 = _plot_matrix_image(
            axes[0], b.values * 100, title="Control | α = 0.00", cmap="Blues", vmin=0, vmax=vmax, annotate=annotate
        )
        _plot_matrix_image(
            axes[1], a.values * 100, title="Reference | α = 0.20", cmap="Blues", vmin=0, vmax=vmax, annotate=annotate
        )
        im2 = _plot_matrix_image(
            axes[2],
            delta,
            title="Difference | α 0.20 minus 0.00",
            cmap="RdBu_r",
            vmin=-max_diff,
            vmax=max_diff,
            annotate=annotate,
            diverging=True,
        )
        fig.colorbar(im0, ax=axes[:2], fraction=0.019, pad=0.02).set_label(NORMALIZATION_LABELS[normalization])
        fig.colorbar(im2, ax=axes[2], fraction=0.047, pad=0.02).set_label("Percentage-point difference")
        figure_title(fig, f"Optical matrix comparison | {normalization.capitalize()}")
    return fig, axes


def _alpha_sweep(evaluations: Sequence[ac.TestEvaluation]) -> list[ac.TestEvaluation]:
    """Validate supplied cached test evaluations, not select a winning model."""
    data = list(evaluations)
    if not data:
        raise ValueError("Provide at least one Group 03 test evaluation.")
    if any(not isinstance(item, ac.TestEvaluation) or item.run.group != ac.GROUP_03 for item in data):
        raise ValueError("The alpha sweep expects Group 03 TestEvaluation results.")
    alphas = [float(item.run.config["alpha_focus"]) for item in data]
    if not all(math.isfinite(alpha) and alpha >= 0 for alpha in alphas):
        raise ValueError("All focus weights must be nonnegative finite values.")
    if len(set(alphas)) != len(alphas):
        raise ValueError("Alpha values must be unique.")
    return sorted(data, key=lambda item: float(item.run.config["alpha_focus"]))


def _alpha_runs(records: Sequence[ac.RunRecord]) -> list[ac.RunRecord]:
    runs = _valid_runs(records, group=ac.GROUP_03)
    alphas = [float(run.config["alpha_focus"]) for run in runs]
    if len(set(alphas)) != len(alphas):
        raise ValueError("Alpha values must be unique.")
    return sorted(runs, key=lambda run: float(run.config["alpha_focus"]))


def _alpha_text(value: float) -> str:
    return f"{value:g}"


def _alpha_colors(n: int) -> list[Any]:
    cmap = mpl.colormaps["viridis"]
    return [cmap(i / max(1, n - 1)) for i in range(n)]


def _reference_index(alphas: Sequence[float]) -> int | None:
    return next((i for i, a in enumerate(alphas) if math.isclose(a, ac.REFERENCE_ALPHA, abs_tol=1e-12)), None)


def plot_alpha_classification(evaluations: Sequence[ac.TestEvaluation]):
    """Best validation accuracy and descriptive test accuracy versus alpha."""
    data = _alpha_sweep(evaluations)
    x = np.arange(len(data))
    alphas = [float(item.run.config["alpha_focus"]) for item in data]
    with academic_style():
        fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
        ax.plot(
            x,
            [100 * item.run.best_val_accuracy for item in data],
            color=BLUE,
            marker="o",
            label="Best validation accuracy",
        )
        ax.plot(
            x,
            [100 * item.classification.accuracy for item in data],
            color=ORANGE,
            marker="s",
            linestyle="--",
            label="Test accuracy",
        )
        reference = _reference_index(alphas)
        if reference is not None:
            ax.axvline(
                reference,
                color=SLATE,
                alpha=0.5,
                linestyle=":",
                label=f"Reference α={ac.REFERENCE_ALPHA:g}",
            )
        ax.set_xticks(x, [_alpha_text(v) for v in alphas])
        ax.set_xlabel("Focus weight α (ordered configurations)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title("Group 03 | Classification across the focus-weight sweep")
        ax.legend(frameon=False, loc="lower left")
        _axes_style(ax)
    return fig, ax


def plot_focus_loss_components(records: Sequence[ac.RunRecord]):
    """Group 03: validation CE and *unweighted* focus loss at best accuracy epoch.

    Total losses are deliberately not compared across alpha because objective
    weighting changes across configurations.
    """
    runs = _alpha_runs(records)
    x = np.arange(len(runs))
    alphas = [float(run.config["alpha_focus"]) for run in runs]
    ce = [float(run.history["val_cls_loss"][int(run.summary["best_epoch"]) - 1]) for run in runs]
    focus = [float(run.history["val_focus_loss"][int(run.summary["best_epoch"]) - 1]) for run in runs]
    with academic_style():
        fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), layout="constrained")
        axes[0].plot(x, ce, "o-", color=BLUE)
        axes[1].plot(x, focus, "s-", color=TEAL)
        axes[0].set_title("Validation classification loss (CE)")
        axes[1].set_title("Validation focus loss (unweighted)")
        for ax in axes:
            ax.set_xticks(x, [_alpha_text(v) for v in alphas])
            ax.set_xlabel("Focus weight α")
            ax.set_ylabel("Loss at best validation-accuracy epoch")
            _axes_style(ax)
        figure_title(
            fig, "Group 03 | Objective components at the selected checkpoint (not the weighted total loss)", fontsize=13
        )
    return fig, axes


def plot_alpha_optical_metrics(evaluations: Sequence[ac.TestEvaluation], *, metrics: Sequence[str] = om.METRIC_NAMES):
    """Six test optical metric means vs ordered alpha (or any selected subset).

    X positions are CATEGORICAL and evenly spaced: the alpha sweep is highly
    nonuniform and includes zero. No bootstrap intervals are plotted.
    """
    data = _alpha_sweep(evaluations)
    names = tuple(metrics)
    if not names or len(set(names)) != len(names) or any(name not in om.METRIC_NAMES for name in names):
        raise ValueError("Provide distinct supported optical metric names.")
    ncols = 3 if len(names) >= 3 else len(names)
    alphas = [float(item.run.config["alpha_focus"]) for item in data]
    x = np.arange(len(data))
    with academic_style():
        fig, axes = _subplot_grid(len(names), ncols, panel_w=4.5, panel_h=3.6)
        for name, ax in zip(names, axes.flat):
            vals = np.array([100 * item.optical_summary[name].mean for item in data])
            color = BLUE if name in om.PRIMARY_METRICS else TEAL
            ax.plot(x, vals, color=color, marker="o", markersize=5)
            reference_idx = next(
                (i for i, a in enumerate(alphas) if math.isclose(a, ac.REFERENCE_ALPHA, abs_tol=1e-12)), None
            )
            if reference_idx is not None and np.isfinite(vals[reference_idx]):
                ax.scatter(
                    [reference_idx],
                    [vals[reference_idx]],
                    s=90,
                    facecolors="none",
                    edgecolors=ORANGE,
                    linewidths=2,
                    zorder=5,
                )
            ax.set_xticks(x, [_alpha_text(a) for a in alphas], fontsize=8)
            ax.set_ylabel("Mean test optical fraction (%)")
            ax.set_xlabel("Focus weight α")
            ax.set_title(METRIC_LABELS[name], fontsize=10.5)
            _axes_style(ax)
        figure_title(
            fig, f"Group 03 | Optical efficiency on MNIST Test (orange ring: reference α={ac.REFERENCE_ALPHA:g})"
        )
    return fig, axes


def _two_objective_frontier(evaluations: Sequence[ac.TestEvaluation], optical_metric: str) -> list[ac.TestEvaluation]:
    """Descriptive Pareto frontier, maximizing test accuracy and test efficiency.

    NEVER use this method to select the final checkpoint / claim independent
    test-set model selection. Only used for plotting the observed sweep.
    """
    data = _alpha_sweep(evaluations)
    valid = [ev for ev in data if np.isfinite(ev.optical_summary[optical_metric].mean)]
    nondominated = []
    for item in valid:
        ix = float(item.optical_summary[optical_metric].mean)
        iy = float(item.classification.accuracy)
        dominated = any(
            other is not item
            and other.optical_summary[optical_metric].mean >= ix
            and other.classification.accuracy >= iy
            and (other.optical_summary[optical_metric].mean > ix or other.classification.accuracy > iy)
            for other in valid
        )
        if not dominated:
            nondominated.append(item)
    return sorted(nondominated, key=lambda item: item.optical_summary[optical_metric].mean)


def plot_main_alpha_tradeoff(evaluations: Sequence[ac.TestEvaluation], *, show_pareto: bool = True):
    """Main slide: test accuracy versus mean end-to-end true-class efficiency."""
    data = _alpha_sweep(evaluations)
    metric = "eta_correct_input"
    alphas = [float(item.run.config["alpha_focus"]) for item in data]
    cols = _alpha_colors(len(data))
    with academic_style():
        fig, ax = plt.subplots(figsize=(10, 6.2), layout="constrained")
        points = []
        for i, item in enumerate(data):
            xv = 100 * item.optical_summary[metric].mean
            yv = 100 * item.classification.accuracy
            if not (np.isfinite(xv) and np.isfinite(yv)):
                continue
            points.append((xv, yv, f"α={_alpha_text(alphas[i])}"))
            ax.scatter([xv], [yv], color=cols[i], s=105, edgecolors=PAPER, linewidths=1.1, zorder=3)
            if math.isclose(alphas[i], ac.REFERENCE_ALPHA, abs_tol=1e-12):
                ax.scatter(
                    [xv],
                    [yv],
                    s=230,
                    facecolors="none",
                    edgecolors=ORANGE,
                    linewidths=2.2,
                    zorder=5,
                    label=f"Predeclared reference (α={ac.REFERENCE_ALPHA:g})",
                )
        if show_pareto:
            front = _two_objective_frontier(data, metric)
            if len(front) > 1:
                ax.plot(
                    [100 * item.optical_summary[metric].mean for item in front],
                    [100 * item.classification.accuracy for item in front],
                    color=SLATE,
                    linestyle="--",
                    linewidth=1.5,
                    alpha=0.9,
                    label="Observed Pareto frontier (descriptive)",
                )
        ax.set_xlabel("Mean end-to-end true-class efficiency (%)")
        ax.set_ylabel("MNIST Test accuracy (%)")
        ax.set_title("Classification versus physical power efficiency (no test-selected winner)")
        ax.legend(loc="lower left", frameon=False)
        _axes_style(ax)
        if points:
            xs, ys, labels = zip(*points)
            _annotate_points(ax, xs, ys, labels)
    return fig, ax


def plot_alpha_classwise_heatmap(
    evaluations: Sequence[ac.TestEvaluation], *, metric: str = "true_class_selectivity", annotate: bool = True
):
    """Ten true classes versus all alpha values for one optical metric on test.

    Each cell shows its numeric value (percent) unless annotate is False.
    """
    data = _alpha_sweep(evaluations)
    if metric not in om.METRIC_NAMES:
        raise ValueError(f"Unsupported optical metric: {metric}")
    alphas = [float(item.run.config["alpha_focus"]) for item in data]
    vals = np.column_stack([item.optical_by_class[metric].mean * 100 for item in data])
    finite = vals[np.isfinite(vals)]
    vmax = max(1e-9, float(finite.max()) if len(finite) else 0.0)
    with academic_style():
        fig, ax = plt.subplots(figsize=(10.6, 6.1), layout="constrained")
        cmap = mpl.colormaps["Blues"].with_extremes(bad="#E8EAF0")
        im = ax.imshow(
            np.ma.masked_invalid(vals), aspect="auto", interpolation="nearest", vmin=0.0, vmax=vmax, cmap=cmap
        )
        ax.set_xticks(range(len(data)), [_alpha_text(a) for a in alphas])
        ax.set_yticks(range(om.NUM_CLASSES), [str(i) for i in range(om.NUM_CLASSES)])
        ax.set_xlabel("Focus weight α (ordered configurations)")
        ax.set_ylabel("True MNIST digit")
        ax.set_title(f"Class-wise {METRIC_LABELS[metric]} on MNIST Test")
        ax.grid(False)
        if annotate:
            for row in range(om.NUM_CLASSES):
                for col in range(len(data)):
                    if np.isfinite(vals[row, col]):
                        ax.text(
                            col,
                            row,
                            f"{vals[row, col]:.2f}",
                            ha="center",
                            va="center",
                            fontsize=6.5,
                            color=PAPER if vals[row, col] > vmax * 0.58 else NAVY,
                        )
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02).set_label("Mean optical fraction (%)")
    return fig, ax


def save_figure(
    fig: mpl.figure.Figure,
    name: str,
    *,
    output_dir: str | Path | None = None,
    formats: Sequence[str] = ("svg", "pdf", "png"),
    dpi: int = 300,
    overwrite: bool = True,
) -> dict[str, Path]:
    """Export a Matplotlib figure without changing or closing it.

    Save raster PNG at dpi; SVG and PDF remain vector where supported.
    Relative output_dir is interpreted relative to the analysis/ directory.
    Names may contain ASCII letters, digits, underscores, dots and hyphens,
    but no paths or traversal. The function returns verified artifact paths.
    """
    if not isinstance(fig, mpl.figure.Figure):
        raise TypeError("fig must be a Matplotlib Figure.")
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", name) or name in (".", ".."):
        raise ValueError("Figure name must be a safe filename stem, not a path.")
    if not isinstance(dpi, int) or dpi < 72 or dpi > 1200:
        raise ValueError("dpi must be an integer between 72 and 1200.")
    requested = tuple(str(item).lower() for item in formats)
    if (
        not requested
        or len(requested) != len(set(requested))
        or any(item not in ("svg", "pdf", "png") for item in requested)
    ):
        raise ValueError("formats must be unique values among svg, pdf and png.")
    root = Path(__file__).resolve().parents[1]
    folder = (root / "outputs" / "figures") if output_dir is None else Path(output_dir)
    if not folder.is_absolute():
        folder = root / folder
    folder.mkdir(parents=True, exist_ok=True)
    paths = {fmt: folder / f"{name}.{fmt}" for fmt in requested}
    if not overwrite and any(path.exists() for path in paths.values()):
        raise FileExistsError("One or more requested output figure paths already exist.")
    for fmt, path in paths.items():
        fig.savefig(path, format=fmt, dpi=dpi, bbox_inches="tight", facecolor=PAPER)
        if not path.is_file() or path.stat().st_size == 0:
            raise OSError(f"Figure export failed: {path}")
    return paths


__all__ = [
    "academic_style",
    "figure_title",
    "METRIC_LABELS",
    "MATRIX_LABELS",
    "NORMALIZATION_LABELS",
    "plot_learning_curves",
    "plot_accuracy_by_layers",
    "plot_accuracy_by_resolution",
    "plot_confusion_matrices",
    "plot_per_class_scores",
    "plot_top_confusions",
    "plot_optical_summary",
    "plot_classwise_optical_metrics",
    "plot_optical_matrix_grid",
    "plot_optical_control_comparison",
    "plot_alpha_classification",
    "plot_focus_loss_components",
    "plot_alpha_optical_metrics",
    "plot_main_alpha_tradeoff",
    "plot_alpha_classwise_heatmap",
    "save_figure",
]
