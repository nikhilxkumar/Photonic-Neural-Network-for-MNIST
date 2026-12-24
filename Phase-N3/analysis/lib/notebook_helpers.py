"""Shared plumbing for the group analysis notebooks (01, 02 and 03).

The notebooks keep only their scientific content; this module owns the repeated parts:
figure/table export, the training-environment audit, test-cache loading (missing caches are
evaluated in an isolated subprocess) and the standard test report of one fixed checkpoint.

Typical use from a notebook whose kernel runs in pnn_phase3/, analysis/ or analysis/notebooks/:
    nb = GroupNotebook(ac.GROUP_01, test_mode="auto", figure_formats=("png",))
    runs = nb.load_runs()
    nb.figure(plots.plot_accuracy_by_layers(runs), "accuracy_and_cost_vs_layers")
"""

from __future__ import annotations

import json
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

from . import analysis_common as ac
from . import analysis_plots as plots
from . import optical_metrics as om

TEST_MODES = ("auto", "cache_only", "recompute")
FIGURE_FORMATS = ("png", "svg", "pdf")
SELECTIVITY_MATRICES = (
    "optical_power_matrix_selectivity",
    "optical_power_matrix_selectivity_correct",
    "optical_power_matrix_selectivity_errors",
)


def _pct(value: float) -> float:
    return 100.0 * float(value)


class ReportNotebook:
    """Figure/table export and the standard test report of one checkpoint, independent of any group."""

    def __init__(self, *, figure_dir: str | Path, table_dir: str | Path, figure_prefix: str = "",
                 figure_formats: Sequence[str] = ("png",), figure_dpi: int = 200,
                 export_figures: bool = True, export_tables: bool = True,
                 show_figures: bool = True) -> None:
        if isinstance(figure_formats, str):
            raise ValueError("figure_formats must be a tuple such as ('png',), not a string.")
        formats = tuple(str(fmt).lower() for fmt in figure_formats)
        if not formats or len(set(formats)) != len(formats) or any(f not in FIGURE_FORMATS for f in formats):
            raise ValueError(f"figure_formats must be distinct values among {FIGURE_FORMATS}.")
        if not isinstance(figure_dpi, int) or not 72 <= figure_dpi <= 1200:
            raise ValueError("figure_dpi must be an integer between 72 and 1200.")
        self.figure_dir = Path(figure_dir)
        self.table_dir = Path(table_dir)
        self.figure_prefix = figure_prefix
        self.figure_formats = formats
        self.figure_dpi = figure_dpi
        self.export_figures = export_figures
        self.export_tables = export_tables
        self.show_figures = show_figures

    # ------------------------------------------------------------------ outputs

    def figure(self, result: Any, name: str, *, show: bool | None = None) -> None:
        """Export (optionally), display (optionally) and close a plot (fig, axes) result."""
        fig = result[0] if isinstance(result, tuple) else result
        if self.export_figures:
            stem = f"{self.figure_prefix}_{name}" if self.figure_prefix else name
            plots.save_figure(fig, stem, output_dir=self.figure_dir,
                              formats=self.figure_formats, dpi=self.figure_dpi)
        if self.show_figures if show is None else show:
            display(fig)
        plt.close(fig)

    def table(self, frame: pd.DataFrame, name: str, *, show: bool = True,
              decimals: int = 3) -> pd.DataFrame:
        """Display a table rounded for reading and export it unrounded as CSV."""
        if self.export_tables:
            self.table_dir.mkdir(parents=True, exist_ok=True)
            frame.to_csv(self.table_dir / f"{name}.csv", index=False)
        if show:
            display(frame.round(decimals))
        return frame

    def save_json(self, data: Mapping[str, Any], name: str) -> None:
        if self.export_tables:
            self.table_dir.mkdir(parents=True, exist_ok=True)
            (self.table_dir / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def show_summary(self, summary: Mapping[str, Any], *, decimals: int = 3) -> None:
        """Display the key results as a two-column table and export them as summary.json."""
        rounded = {key: round(float(value), decimals) if isinstance(value, (float, np.floating)) else value
                   for key, value in summary.items()}
        self.save_json(rounded, "summary")
        display(pd.Series(rounded, name="value", dtype=object).to_frame())

    # --------------------------------------------------------------------- test

    def test_report(self, evaluation: ac.TestEvaluation, *, prefix: str = "test",
                    top_confusions: int = 7, include_top_confusions: bool = True,
                    include_optical_by_digit: bool = True) -> None:
        """Standard test report of one fixed checkpoint: classification and optics."""
        report = evaluation.classification
        source = "cache reused" if evaluation.from_cache else "evaluated now"
        display(Markdown(f"**{evaluation.run.name}** | {report.n_samples:,} test images | {source}"))
        self.table(pd.DataFrame([{
            "accuracy (%)": _pct(report.accuracy),
            "macro precision (%)": _pct(report.macro_precision),
            "macro recall (%)": _pct(report.macro_recall),
            "macro F1 (%)": _pct(report.macro_f1),
            "weighted F1 (%)": _pct(report.weighted_f1),
            "errors": report.n_errors,
            "samples": report.n_samples,
        }]), f"{prefix}_classification_summary")
        self.table(pd.DataFrame(report.per_class_rows()), f"{prefix}_classification_by_digit",
                   show=False)
        self.figure(plots.plot_confusion_matrices(report), f"{prefix}_confusion_matrices")
        self.figure(plots.plot_per_class_scores(report), f"{prefix}_scores_by_digit")
        if include_top_confusions:
            self.figure(plots.plot_top_confusions(report, n_pairs=top_confusions),
                        f"{prefix}_top_confusions")

        self.table(optical_metrics_table(evaluation), f"{prefix}_optical_metrics")
        self.figure(plots.plot_optical_summary(evaluation), f"{prefix}_optical_metrics")
        if include_optical_by_digit:
            self.figure(plots.plot_classwise_optical_metrics(evaluation, metrics=om.PRIMARY_METRICS),
                        f"{prefix}_optical_by_digit")
        self.figure(plots.plot_optical_matrix_grid(evaluation, names=SELECTIVITY_MATRICES, ncols=3,
                                                   annotate=True),
                    f"{prefix}_selectivity_matrices")
        self.export_optical_matrices(evaluation.optical_matrices, prefix)

    def export_optical_matrices(self, matrices: Mapping[str, om.OpticalMatrix], prefix: str) -> None:
        """All seven matrices as CSV fractions (rows: true digit, columns: detector)."""
        if not self.export_tables:
            return
        self.table_dir.mkdir(parents=True, exist_ok=True)
        for name, matrix in matrices.items():
            frame = pd.DataFrame(matrix.values, index=range(om.NUM_CLASSES), columns=range(om.NUM_CLASSES))
            frame.to_csv(self.table_dir / f"{prefix}_{name}.csv", index_label="true_digit")

    def show_misclassified_examples(self, evaluation: ac.TestEvaluation, *, count: int = 6,
                                    prefix: str = "test", images: np.ndarray | None = None) -> None:
        """First misclassified test digits with their captured-power distribution.

        `images` are the test images aligned with the evaluation; by default the canonical
        10,000 MNIST Test images (full-mode runs).
        """
        observed = evaluation.observables
        if images is None:
            canonical = ac.load_mnist_test_images()
            if not np.array_equal(canonical["labels"], observed["true_label"]):
                raise ValueError("MNIST Test order does not match the cached labels.")
            images = canonical["images"]
        elif len(images) != len(observed["true_label"]):
            raise ValueError("images must be aligned with the evaluated test samples.")
        wrong = np.flatnonzero(observed["true_label"] != observed["predicted_label"])[:count]
        if not len(wrong):
            print("No misclassified test images.")
            return
        with plots.academic_style():
            fig, axes = plt.subplots(len(wrong), 2, figsize=(9, 2.2*len(wrong)),
                                     squeeze=False, layout="constrained",
                                     gridspec_kw={"width_ratios": (1, 3)})
            for row, idx in enumerate(wrong):
                true, pred = int(observed["true_label"][idx]), int(observed["predicted_label"][idx])
                axes[row, 0].imshow(images[idx], cmap="gray")
                axes[row, 0].axis("off")
                axes[row, 0].set_title(f"#{idx}: true {true}, predicted {pred}", fontsize=9)
                q = observed["q"][idx]
                share = 100*q/q.sum() if q.sum() > 0 else np.full(om.NUM_CLASSES, np.nan)
                colors = [plots.ORANGE if d == pred else (plots.TEAL if d == true else plots.BLUE)
                          for d in range(om.NUM_CLASSES)]
                axes[row, 1].bar(np.arange(om.NUM_CLASSES), share, color=colors)
                axes[row, 1].set_xticks(np.arange(om.NUM_CLASSES))
                axes[row, 1].set_ylabel("Captured (%)")
            axes[-1, 1].set_xlabel("Detector channel (teal: true digit, orange: predicted)")
            plots.figure_title(fig, f"Misclassified test digits | {evaluation.run.run_id}")
        self.figure((fig, axes), f"{prefix}_misclassified_examples")


class GroupNotebook(ReportNotebook):
    """Configuration and output helpers for one experiment-group notebook."""

    def __init__(self, group: str, *, test_mode: str = "auto",
                 figure_formats: Sequence[str] = ("png",), figure_dpi: int = 200,
                 export_figures: bool = True, export_tables: bool = True,
                 show_figures: bool = True, curve_widget: bool = True,
                 experiments_root: str | Path | None = None,
                 output_root: str | Path | None = None,
                 cache_root: str | Path | None = None) -> None:
        if group not in ac.GROUPS:
            raise ValueError(f"Unknown group {group!r}; choose from {ac.GROUPS}.")
        if test_mode not in TEST_MODES:
            raise ValueError(f"test_mode must be one of {TEST_MODES}.")
        code = group[:2]
        outputs = Path(output_root or ac.PROJECT_ROOT / "analysis" / "outputs")
        super().__init__(figure_dir=outputs / "figures" / f"group{code}",
                         table_dir=outputs / "tables" / f"group{code}", figure_prefix=f"g{code}",
                         figure_formats=figure_formats, figure_dpi=figure_dpi,
                         export_figures=export_figures, export_tables=export_tables,
                         show_figures=show_figures)
        self.group = group
        self.code = code
        self.test_mode = test_mode
        self.curve_widget = curve_widget
        self.experiments_root = Path(experiments_root or ac.DEFAULT_EXPERIMENTS_ROOT)
        self.cache_root = Path(cache_root or ac.DEFAULT_OUTPUT_ROOT)

    def describe(self) -> None:
        print(f"Group: {self.group} | experiments: {self.experiments_root}")
        print(f"Test evaluation mode: {self.test_mode} | test cache: {self.cache_root}")
        figures = f"{', '.join(self.figure_formats)} at {self.figure_dpi} dpi -> {self.figure_dir}"
        print(f"Figures: {figures if self.export_figures else 'not exported'}")
        print(f"Tables: {self.table_dir if self.export_tables else 'not exported'}")

    def load_runs(self) -> list[ac.RunRecord]:
        """All completed full-mode runs of the group, in campaign order."""
        return ac.load_group_runs(self.group, self.experiments_root,
                                  data_mode="full", require_complete=True)

    # ------------------------------------------------------------------ outputs

    # ----------------------------------------------------------------- training

    def audit_environment(self, runs: Sequence[ac.RunRecord]) -> pd.DataFrame:
        """Record where each run was trained; warn if wall times are not comparable."""
        frame = pd.DataFrame([{
            "run": run.run_id,
            "host": run.environment.get("host", "unknown"),
            "gpu": ", ".join(map(str, run.environment.get("gpus", []))) or "none/unknown",
            "tensorflow": run.environment.get("tensorflow", "unknown"),
            "seed": run.config.get("seed"),
        } for run in runs])
        self.table(frame, "training_environment", show=False)
        platforms = frame[["host", "gpu", "tensorflow"]].drop_duplicates()
        if len(platforms) == 1:
            row = platforms.iloc[0]
            seeds = sorted(set(frame["seed"]))
            print(f"{len(runs)} runs trained on {row['host']} | GPU: {row['gpu']} | "
                  f"TensorFlow {row['tensorflow']} | seed(s): {seeds}")
        else:
            display(frame)
            warnings.warn("Runs were trained on different hosts/GPUs/TensorFlow versions; "
                          "epoch times are not directly comparable.", stacklevel=2)
        return frame

    def training_table(self, runs: Sequence[ac.RunRecord]) -> pd.DataFrame:
        """Training/validation summary with group-relevant columns (accuracies in %)."""
        rows = []
        for run in runs:
            row: dict[str, Any] = {"run": run.run_id}
            if self.group == ac.GROUP_03:
                idx = int(run.summary["best_epoch"]) - 1
                row["alpha"] = float(run.config["alpha_focus"])
                row["val CE at best"] = float(run.history["val_cls_loss"][idx])
                row["val focus at best (unweighted)"] = float(run.history["val_focus_loss"][idx])
            else:
                row["L"] = int(run.config["num_phase_layers"])
                row["phase pixel (λ)"] = float(run.config["phase_pixel_lambda"])
                row["M"] = run.mask_pixels
                row["parameters"] = run.phase_parameters
            row.update({
                "best val acc (%)": _pct(run.best_val_accuracy),
                "train acc at best (%)": _pct(run.summary["train_accuracy_at_best_epoch"]),
                "best epoch": int(run.summary["best_epoch"]),
                "epochs": int(run.summary["epochs_completed"]),
                "mean epoch (s)": run.average_epoch_seconds,
                "total fit (min)": float(run.summary["elapsed_seconds"]) / 60.0,
            })
            rows.append(row)
        return self.table(pd.DataFrame(rows), "training_summary")

    def learning_curves(self, runs: Sequence[ac.RunRecord], *, ncols: int,
                        default_scale: str = "shared") -> None:
        """Show one learning-curve scale, export both, and offer an optional scale toggle."""
        if default_scale not in ("shared", "independent"):
            raise ValueError("default_scale must be 'shared' or 'independent'.")
        use_widget = self.curve_widget and self.show_figures
        for scale in ("shared", "independent"):
            self.figure(plots.plot_learning_curves(runs, scale=scale, ncols=ncols),
                        f"learning_{scale}", show=self.show_figures and not use_widget
                        and scale == default_scale)
        if use_widget:
            self._curve_widget(runs, ncols, default_scale)

    @staticmethod
    def _curve_widget(runs: Sequence[ac.RunRecord], ncols: int, default_scale: str) -> None:
        try:
            import ipywidgets as widgets
        except ImportError:
            fig, _ = plots.plot_learning_curves(runs, scale=default_scale, ncols=ncols)
            display(fig)
            plt.close(fig)
            return
        toggle = widgets.ToggleButtons(
            options=[("Shared scale", "shared"), ("Independent scale", "independent")],
            value=default_scale, description="Y scale:", style={"description_width": "initial"})
        output = widgets.Output()

        def redraw(change: Any = None) -> None:
            with output:
                output.clear_output(wait=True)
                fig, _ = plots.plot_learning_curves(runs, scale=toggle.value, ncols=ncols)
                display(fig)
                plt.close(fig)

        toggle.observe(redraw, names="value")
        display(toggle, output)
        redraw()

    # --------------------------------------------------------------------- test

    def test_evaluation(self, run: ac.RunRecord, *, batch_size: int | None = None
                        ) -> ac.TestEvaluation | None:
        """Load a verified test cache; evaluate in a subprocess if missing/stale (auto)."""
        if self.test_mode != "recompute":
            try:
                return ac.load_cached_test_evaluation(run, cache_root=self.cache_root)
            except (FileNotFoundError, ValueError) as error:
                if self.test_mode == "cache_only":
                    print(f"PENDING {run.name}: {error}")
                    return None
                print(f"Cache missing or stale for {run.name}; evaluating MNIST Test.")
        command = [sys.executable, "-m", "analysis.lib.analysis_common", "--run", str(run.run_dir),
                   "--cache-root", str(self.cache_root)]
        if self.test_mode == "recompute":
            command.append("--recompute")
        if batch_size is not None:
            command.extend(["--batch-size", str(batch_size)])
        # A separate process releases TensorFlow/GPU memory once the evaluation finishes.
        result = subprocess.run(command, cwd=ac.PROJECT_ROOT, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Test evaluation failed for {run.name} (exit={result.returncode}).\n"
                               f"{result.stdout[-3000:]}\n{result.stderr[-5000:]}")
        print(result.stdout.strip().splitlines()[0] if result.stdout.strip() else run.name)
        return ac.load_cached_test_evaluation(run, cache_root=self.cache_root)


def optical_metrics_table(evaluation: ac.TestEvaluation) -> pd.DataFrame:
    """Six optical metrics (%): distribution over test images and means by prediction outcome."""
    rows = []
    for name in om.METRIC_NAMES:
        s = evaluation.optical_summary[name]
        rows.append({
            "metric": plots.METRIC_LABELS[name],
            "mean (%)": _pct(s.mean),
            "median (%)": _pct(s.median),
            "P05 (%)": _pct(s.p05),
            "P95 (%)": _pct(s.p95),
            "mean if correct (%)": _pct(evaluation.optical_by_outcome["correct"][name].mean),
            "mean if error (%)": _pct(evaluation.optical_by_outcome["errors"][name].mean),
            "undefined": s.n_undefined,
        })
    return pd.DataFrame(rows)


__all__ = ["ReportNotebook", "GroupNotebook", "optical_metrics_table", "TEST_MODES"]
