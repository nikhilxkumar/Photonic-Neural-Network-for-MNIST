"""Single-sample optical field, mask, detector and power plots (no TensorFlow).

Fields are relative optical amplitudes; intensities and powers are not calibrated in watts.
Figures follow the style of analysis_plots and are exported with analysis_plots.save_figure().
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from matplotlib.patches import Rectangle

from . import analysis_plots as ap
from . import pipeline_fields as pf

PHASE_MAP = "twilight"
INTENSITY_MAP = "inferno"
ROI_TITLES = {"full": "full domain", "mask": "phase-mask region", "detector": "detector region"}
ROI_COLORS = {"mask": "#9FE7FF", "detector": "#20E4AF"}
PI_TICKS = ([0, np.pi, 2 * np.pi], ["0", "π", "2π"])


def _roi(snap: pf.PipelineSnapshot, roi: str, *, margin: int = 8) -> tuple[slice, slice]:
    n = snap.detector.shape[1]
    if roi == "full":
        return slice(0, n), slice(0, n)
    if roi == "mask":
        grid = int(snap.mask_grid_samples)
        begin = max((n - grid) // 2, 0)
        return slice(begin, min(begin + grid, n)), slice(begin, min(begin + grid, n))
    if roi == "detector":
        return pf.detector_roi_slices(snap.detector, padding=margin)
    raise ValueError("roi must be 'full', 'mask' or 'detector'.")


def _extent(snap: pf.PipelineSnapshot, window: tuple[slice, slice]) -> tuple[float, ...]:
    """Physical extent in wavelength units; image row orientation follows MNIST."""
    ys, xs = window
    n = snap.detector.shape[1]
    pitch = snap.delta_rho / snap.wavelength
    return (
        (xs.start - n / 2) * pitch,
        (xs.stop - n / 2) * pitch,
        (ys.stop - n / 2) * pitch,
        (ys.start - n / 2) * pitch,
    )


def _transform(
    fields: Sequence[np.ndarray],
    *,
    quantity: str,
    representation: str,
    scale: str,
    db_floor: float,
    phase_threshold: float,
):
    """Map arrays, (vmin, vmax) pairs, colorbar label and colormap for the requested view."""
    if scale not in ("shared", "independent"):
        raise ValueError("scale must be 'shared' or 'independent'.")
    if representation not in ("linear", "log"):
        raise ValueError("representation must be 'linear' or 'log'.")
    if quantity not in ("intensity", "amplitude", "phase"):
        raise ValueError("quantity must be intensity, amplitude or phase.")
    if not 0 < phase_threshold < 1 or not -120 <= db_floor < 0:
        raise ValueError("phase_threshold must lie in (0,1); db_floor in [-120,0).")
    if quantity == "phase":
        maps = []
        for field in fields:
            magnitude = np.abs(field)
            reference = max(float(magnitude.max()), np.finfo(float).tiny)
            maps.append(np.ma.masked_where(magnitude < phase_threshold * reference, np.angle(field)))
        return maps, [(-np.pi, np.pi)] * len(maps), "Wrapped field phase (rad)", PHASE_MAP
    values = [np.abs(f) if quantity == "amplitude" else np.abs(f) ** 2 for f in fields]
    peaks = [max(float(np.max(v)), np.finfo(float).tiny) for v in values]
    name = "Amplitude" if quantity == "amplitude" else "Intensity"
    if representation == "log":
        factor = 20.0 if quantity == "amplitude" else 10.0
        references = [max(peaks)] * len(values) if scale == "shared" else peaks
        maps = [
            np.maximum(factor * np.log10(np.maximum(v / ref, np.finfo(float).tiny)), db_floor)
            for v, ref in zip(values, references)
        ]
        reference = "shared maximum" if scale == "shared" else "each panel maximum"
        return maps, [(db_floor, 0)] * len(values), f"{name} (dB relative to {reference})", INTENSITY_MAP
    limits = [(0.0, max(peaks))] * len(values) if scale == "shared" else [(0.0, p) for p in peaks]
    return values, limits, f"Relative {name.lower()} (a.u.)", INTENSITY_MAP


def _heatmap(ax, data, bounds, extent, *, cmap):
    colormap = plt.get_cmap(cmap).with_extremes(bad=ap.SOFT)
    image = ax.imshow(
        data,
        cmap=colormap,
        vmin=bounds[0],
        vmax=bounds[1],
        origin="upper",
        extent=extent,
        interpolation="nearest",
        rasterized=True,
    )
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$x/\lambda$")
    ax.set_ylabel(r"$y/\lambda$")
    ax.tick_params(labelsize=8)
    return image


def _outline(ax, snap: pf.PipelineSnapshot, roi: str, *, label: bool = False) -> None:
    x0, x1, y1, y0 = _extent(snap, _roi(snap, roi))
    ax.add_patch(
        Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor=ROI_COLORS[roi],
            linewidth=1.1,
            linestyle="--",
            label=ROI_TITLES[roi] if label else None,
        )
    )


def plot_field_evolution(
    snap: pf.PipelineSnapshot,
    *,
    quantity: str = "intensity",
    scale: str = "shared",
    representation: str = "log",
    roi: str = "full",
    ncols: int = 3,
    db_floor: float = -60,
    phase_threshold: float = 1e-3,
    outline_regions: bool = True,
):
    """Embedded input and the field after each trained propagation (one panel per plane).

    On the full domain, dashed outlines mark the phase-mask and detector regions.
    """
    stages = snap.propagation_stages
    window = _roi(snap, roi)
    maps, limits, label, colormap = _transform(
        [s.field[window] for s in stages],
        quantity=quantity,
        representation=representation,
        scale=scale,
        db_floor=db_floor,
        phase_threshold=phase_threshold,
    )
    ncols = min(ncols, len(stages))
    nrows = math.ceil(len(stages) / ncols)
    with ap.academic_style():
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.8 * nrows), layout="constrained", squeeze=False)
        images = []
        for ax, stage, data, bounds in zip(axes.flat, stages, maps, limits):
            images.append(_heatmap(ax, data, bounds, _extent(snap, window), cmap=colormap))
            ax.set_title(f"{stage.name.replace('_', ' ')} · z = {stage.z_lambda:g}λ", fontsize=10)
            if scale == "independent":
                fig.colorbar(images[-1], ax=ax, fraction=0.046, pad=0.03, shrink=0.79)
            if roi == "full" and outline_regions and stage.kind != "embedding":
                _outline(ax, snap, "mask", label=ax is axes.flat[1])
                _outline(ax, snap, "detector", label=ax is axes.flat[1])
        for ax in axes.flat[len(stages) :]:
            ax.set_visible(False)
        if scale == "shared":
            fig.colorbar(
                images[0], ax=list(axes.flat[: len(stages)]), fraction=0.023, pad=0.018, shrink=0.87
            ).set_label(label)
        if roi == "full" and outline_regions and len(stages) > 1:
            fig.legend(*axes.flat[1].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
        ap.figure_title(
            fig,
            f"Optical field {quantity} · {ROI_TITLES[roi]} · {scale} scale · test image {snap.sample_index}",
            fontsize=13,
        )
    return fig, axes


def plot_learned_masks(snap: pf.PipelineSnapshot):
    """Learned phase shift of every mask on the phase-mask region, one shared 0-2π scale."""
    window = _roi(snap, "mask")
    with ap.academic_style():
        fig, axes = plt.subplots(
            1, snap.num_masks, figsize=(4.0 * snap.num_masks + 1, 4.1), layout="constrained", squeeze=False
        )
        for ax, mask in zip(axes.flat, snap.masks):
            image = _heatmap(ax, mask.phi[window], (0, 2 * np.pi), _extent(snap, window), cmap=PHASE_MAP)
            ax.set_title(f"Mask {mask.index}", fontsize=10.5)
        bar = fig.colorbar(image, ax=list(axes.flat), fraction=0.025, pad=0.02, shrink=0.85, ticks=PI_TICKS[0])
        bar.ax.set_yticklabels(PI_TICKS[1])
        bar.set_label("Applied phase shift (rad)")
        pixels = snap.masks[0].theta.shape
        ap.figure_title(fig, f"Learned phase masks · {pixels[0]}×{pixels[1]} trainable pixels each", fontsize=13)
    return fig, axes


def plot_mask_effect(snap: pf.PipelineSnapshot, mask_index: int, *, representation: str = "log", db_floor: float = -60):
    """Incident intensity, applied phase and intensity after the next propagation.

    A phase-only mask leaves the local intensity unchanged; the redistribution appears
    only after the next propagation, through interference.
    """
    if not 1 <= mask_index <= snap.num_masks:
        raise ValueError("mask_index outside the available phase layers.")
    window = _roi(snap, "mask")
    incident = snap.stage_map[f"Propagation_{mask_index}"].field[window]
    propagated = snap.stage_map[f"Propagation_{mask_index + 1}"].field[window]
    (before, after), limits, label, _ = _transform(
        [incident, propagated],
        quantity="intensity",
        representation=representation,
        scale="shared",
        db_floor=db_floor,
        phase_threshold=1e-3,
    )
    extent = _extent(snap, window)
    with ap.academic_style():
        fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), layout="constrained")
        image = _heatmap(axes[0], before, limits[0], extent, cmap=INTENSITY_MAP)
        axes[0].set_title(
            f"Incident intensity · z = {snap.stage_map[f'Propagation_{mask_index}'].z_lambda:g}λ", fontsize=10
        )
        phase = _heatmap(axes[1], snap.masks[mask_index - 1].phi[window], (0, 2 * np.pi), extent, cmap=PHASE_MAP)
        axes[1].set_title(f"Applied phase · mask {mask_index}", fontsize=10)
        _heatmap(axes[2], after, limits[1], extent, cmap=INTENSITY_MAP)
        axes[2].set_title(
            f"After next propagation · z = {snap.stage_map[f'Propagation_{mask_index + 1}'].z_lambda:g}λ", fontsize=10
        )
        bar = fig.colorbar(phase, ax=axes[1], fraction=0.046, pad=0.03, shrink=0.8, ticks=PI_TICKS[0])
        bar.ax.set_yticklabels(PI_TICKS[1])
        fig.colorbar(image, ax=[axes[0], axes[2]], fraction=0.03, pad=0.02, shrink=0.8).set_label(label)
        ap.figure_title(
            fig,
            f"Effect of phase mask {mask_index} (phase-only: intensity changes only after propagation)",
            fontsize=13,
        )
    return fig, axes


def _draw_detectors(ax, snap: pf.PipelineSnapshot) -> None:
    """Contour the real binary detector patches and label them with their class."""
    n = snap.detector.shape[1]
    coordinates = (np.arange(n) - (n - 1) / 2) * snap.delta_rho / snap.wavelength
    for k, mask in enumerate(snap.detector):
        if not np.any(mask):
            continue
        if k == snap.true_label:
            color, width = "#20E4AF", 2.2
        elif k == snap.predicted_label:
            color, width = "#67CFFF", 2.0
        else:
            color, width = "#FFFFFF", 0.7
        ax.contour(coordinates, coordinates, mask, levels=[0.5], colors=[color], linewidths=width, origin="upper")
        ys, xs = np.nonzero(mask)
        ax.text(
            float(coordinates[xs].mean()),
            float(coordinates[ys].mean()),
            str(k),
            ha="center",
            va="center",
            fontsize=7,
            color="white",
            fontweight="bold",
        )


def plot_detector_plane(
    snap: pf.PipelineSnapshot, *, representation: str = "log", db_floor: float = -60, margin: int = 8
):
    """Final plane (full window), detector region with the real patch contours, and q_k/Q."""
    if representation not in ("linear", "log"):
        raise ValueError("representation must be linear or log.")
    intensity = np.abs(snap.final_field) ** 2
    peak = max(float(intensity.max()), np.finfo(float).tiny)
    if representation == "log":
        data = np.maximum(10 * np.log10(np.maximum(intensity / peak, 1e-32)), db_floor)
        limits, label = (db_floor, 0.0), "Intensity (dB relative to plane peak)"
    else:
        data, limits, label = intensity, (0, peak), "Relative intensity (a.u.)"
    window = pf.detector_roi_slices(snap.detector, padding=margin)
    with ap.academic_style():
        fig = plt.figure(figsize=(13.0, 8.0), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1.6, 0.75))
        ax_full, ax_zoom, ax_bar = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
        image = _heatmap(ax_full, data, limits, _extent(snap, _roi(snap, "full")), cmap=INTENSITY_MAP)
        ax_full.set_title("Detector plane · full window", fontsize=10.5)
        _outline(ax_full, snap, "detector")
        x0, x1, y1, y0 = _extent(snap, window)
        _heatmap(ax_zoom, data[window], limits, _extent(snap, window), cmap=INTENSITY_MAP)
        _draw_detectors(ax_zoom, snap)
        ax_zoom.set_xlim(x0, x1)
        ax_zoom.set_ylim(y1, y0)
        ax_zoom.set_title("Detector region · real patch contours (green: true digit)", fontsize=10.5)
        fig.colorbar(image, ax=[ax_full, ax_zoom], shrink=0.82, pad=0.025, fraction=0.032, label=label)
        shares = 100 * snap.fractions_captured
        colors = [
            ap.TEAL if k == snap.true_label else (ap.BLUE if k == snap.predicted_label else ap.SLATE) for k in range(10)
        ]
        if np.all(np.isfinite(shares)):
            ax_bar.bar(range(10), shares, color=colors, width=0.67)
            ax_bar.set_ylim(0, max(10.0, float(np.max(shares)) * 1.15))
        else:
            ax_bar.text(
                0.5,
                0.5,
                "Undefined: no power reaches the detector patches",
                ha="center",
                va="center",
                transform=ax_bar.transAxes,
            )
        ax_bar.set_xticks(range(10))
        ax_bar.set_xlabel("Detector channel")
        ax_bar.set_ylabel("Share of captured power (%)")
        ax_bar.set_title("Integrated detector power $q_k/Q$ (teal: true digit, blue: wrong prediction)", fontsize=10.5)
        ap._axes_style(ax_bar)
        outcome = "correct" if snap.correct else "incorrect"
        ap.figure_title(
            fig,
            f"Optical readout · test image {snap.sample_index} · true {snap.true_label} · "
            f"predicted {snap.predicted_label} ({outcome})",
            fontsize=13,
        )
    return fig, (ax_full, ax_zoom, ax_bar)


def plot_power_budget(snap: pf.PipelineSnapshot):
    """Sampled-window power along z, and the input-to-correct-detector power budget.

    The budget shows the share of input power at the detector plane, on all ten patches and
    on the true-class patch; the arrows give the stage ratios (window throughput, detector
    capture efficiency, true-class selectivity), whose product is the end-to-end efficiency.
    """
    with ap.academic_style():
        fig, axes = plt.subplots(
            1, 2, figsize=(13.5, 4.6), layout="constrained", gridspec_kw={"width_ratios": (1.25, 1)}
        )
        z = np.array([s.z_lambda for s in snap.stages])
        share = np.array([100 * s.power / snap.p_input for s in snap.stages])
        axes[0].plot(z, share, color=ap.BLUE, alpha=0.85, zorder=1)
        for stage, x, y in zip(snap.stages, z, share):
            color = ap.ORANGE if stage.kind == "embedding" else (ap.TEAL if stage.kind == "phase_mask" else ap.BLUE)
            axes[0].scatter(x, y, color=color, marker="s" if stage.kind == "phase_mask" else "o", s=45, zorder=3)
        for mask in snap.masks:
            axes[0].axvline(snap.stage_map[mask.name].z_lambda, color=ap.SLATE, linestyle=":", lw=0.8)
        axes[0].set_ylim(0, max(105.0, float(share.max()) * 1.08))
        axes[0].set_xlabel(r"Propagation distance $z/\lambda$ (dotted: phase masks)")
        axes[0].set_ylabel("Power inside the window (% of input)")
        axes[0].set_title("Power kept inside the simulated window", fontsize=10.5)
        ap._axes_style(axes[0])

        captured = float(np.sum(snap.q))
        budget = [
            ("Input", snap.p_input),
            ("Detector plane", snap.p_plane),
            ("All 10 patches", captured),
            (f"True patch ({snap.true_label})", float(snap.q[snap.true_label])),
        ]
        values = np.array([100 * v / snap.p_input for _, v in budget])
        positive = values[values > 0]
        floor = 10 ** math.floor(math.log10(positive.min()) - 0.3) if len(positive) else 1e-3
        ax = axes[1]
        y = np.arange(len(budget))
        colors = [ap.NAVY, ap.BLUE, ap.ORANGE, ap.TEAL]
        for yi, value, color in zip(y, values, colors):
            if value > 0:
                ax.barh(yi, value - floor, left=floor, color=color, height=0.55)
                ax.text(value * 1.15, yi, f"{value:.3g}%", va="center", fontsize=9)
            else:
                ax.text(floor * 1.15, yi, "0", va="center", fontsize=9, color=ap.SLATE)
        ratios = (
            ("window throughput", snap.p_plane, snap.p_input),
            ("detector capture", captured, snap.p_plane),
            ("true-class selectivity", float(snap.q[snap.true_label]), captured),
        )
        for i, (name, numerator, denominator) in enumerate(ratios):
            text = f"× {100 * numerator / denominator:.3g}% {name}" if denominator > 0 else f"{name}: undefined"
            ax.text(floor * 1.15, i + 0.5, text, va="center", fontsize=8.5, color=ap.SLATE, style="italic")
        ax.set_xscale("log")
        ax.set_xlim(floor, 400)
        ax.set_yticks(y, [name for name, _ in budget])
        ax.invert_yaxis()
        ax.set_xlabel("Share of input power (%, log scale)")
        ax.set_title("Power budget of this image", fontsize=10.5)
        ap._axes_style(ax, grid_axis="x")
        ap.figure_title(
            fig,
            f"Optical power · test image {snap.sample_index} (relative powers, not an absorption measurement)",
            fontsize=13,
        )
    return fig, axes


def plot_propagation_frames(
    snap: pf.PipelineSnapshot,
    frames: Sequence[pf.PropagationFrame],
    *,
    roi: str = "full",
    representation: str = "log",
    scale: str = "shared",
    ncols: int = 6,
    db_floor: float = -60,
):
    """Contact sheet of intensity at intermediate distances.

    scale='shared': one color reference for all frames (compares absolute intensity).
    scale='independent': each frame relative to its own maximum (reveals structure in dim frames).
    """
    if not frames:
        raise ValueError("At least one propagation frame is required.")
    window = _roi(snap, roi)
    maps, limits, label, colormap = _transform(
        [f.field[window] for f in frames],
        quantity="intensity",
        representation=representation,
        scale=scale,
        db_floor=db_floor,
        phase_threshold=1e-3,
    )
    # Log maps are always normalized to [db_floor, 0], so one colorbar remains valid; linear
    # independent maps have different limits per frame and need one colorbar each.
    per_panel_colorbar = len(set(limits)) > 1
    ncols = min(ncols, len(frames))
    nrows = math.ceil(len(frames) / ncols)
    with ap.academic_style():
        fig, axes = plt.subplots(
            nrows,
            ncols,
            figsize=((3.5 if per_panel_colorbar else 2.9) * ncols, 2.8 * nrows),
            squeeze=False,
            layout="constrained",
        )
        for ax, frame, data, bounds in zip(axes.flat, frames, maps, limits):
            image = _heatmap(ax, data, bounds, _extent(snap, window), cmap=colormap)
            ax.set_title(f"z = {frame.z_lambda:.1f}λ", fontsize=9)
            ax.set_xlabel("")
            ax.set_ylabel("")
            if per_panel_colorbar:
                fig.colorbar(image, ax=ax, fraction=0.046, pad=0.03, shrink=0.8).ax.tick_params(labelsize=7)
        for ax in axes.flat[len(frames) :]:
            ax.set_visible(False)
        if per_panel_colorbar:
            fig.supxlabel(label, fontsize=10)
        else:
            fig.colorbar(image, ax=list(axes.flat[: len(frames)]), fraction=0.02, pad=0.015, shrink=0.85).set_label(
                label
            )
        ap.figure_title(
            fig,
            f"Intensity along the optical path · {ROI_TITLES[roi]} · {scale} scale · "
            f"axes in λ · test image {snap.sample_index}",
            fontsize=13,
        )
    return fig, axes


def save_animation(
    snap: pf.PipelineSnapshot,
    frames: Sequence[pf.PropagationFrame],
    path: str | Path,
    *,
    roi: str = "full",
    representation: str = "log",
    scale: str = "shared",
    db_floor: float = -60,
    fps: int = 5,
    dpi: int = 90,
) -> Path:
    """GIF of the intensity along the optical path, with fixed spatial bounds.

    scale='shared' keeps one color reference for the whole movie; scale='independent'
    normalizes every frame to its own maximum (the color limits change between frames).
    """
    if not frames:
        raise ValueError("At least one propagation frame is required.")
    if not 1 <= fps <= 30 or not 60 <= dpi <= 200:
        raise ValueError("fps must be 1..30 and dpi 60..200.")
    path = Path(path)
    if path.suffix.lower() != ".gif":
        raise ValueError("Animations are exported as .gif files.")
    window = _roi(snap, roi)
    maps, limits, label, colormap = _transform(
        [f.field[window] for f in frames],
        quantity="intensity",
        representation=representation,
        scale=scale,
        db_floor=db_floor,
        phase_threshold=1e-3,
    )
    with ap.academic_style():
        fig, ax = plt.subplots(figsize=(6, 5.4), layout="constrained")
        image = _heatmap(ax, maps[0], limits[0], _extent(snap, window), cmap=colormap)
        title = ax.set_title("")
        fig.colorbar(image, ax=ax, shrink=0.8, label=label)

        def update(i):
            image.set_data(maps[i])
            image.set_clim(*limits[i])
            title.set_text(
                f"Test image {snap.sample_index} · propagation {frames[i].segment} · z = {frames[i].z_lambda:.1f}λ"
            )
            return image, title

        movie = animation.FuncAnimation(
            fig, update, frames=len(frames), interval=1000 / fps, blit=False, repeat=True, cache_frame_data=False
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            movie.save(str(path), writer=animation.PillowWriter(fps=fps), dpi=dpi)
        finally:
            plt.close(fig)
    if not path.is_file() or path.stat().st_size == 0:
        raise OSError(f"Animation export failed: {path}")
    return path


__all__ = [
    "plot_field_evolution",
    "plot_learned_masks",
    "plot_mask_effect",
    "plot_detector_plane",
    "plot_power_budget",
    "plot_propagation_frames",
    "save_animation",
]
