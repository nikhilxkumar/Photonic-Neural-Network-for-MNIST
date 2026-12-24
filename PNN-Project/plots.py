"""Figures for the PNN notebook. Each function draws one figure and shows it; nothing is saved.

Lengths are in wavelengths and optical fields are relative amplitudes. Images follow the matrix
convention: x is the horizontal axis and y grows downwards.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

BLUE, ORANGE, TEAL, SLATE, MAGENTA = "#2563B8", "#DA8319", "#087F76", "#64748B", "#D6336C"
INTENSITY_MAP, PHASE_MAP = "inferno", "twilight"
plt.rcParams.update({"axes.grid": False, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def _window(n: int, delta_rho: float, half_width: float | None = None):
    """Slice and image extent (in lambda) of the central part of an n x n grid (all of it by default)."""
    half = n // 2 if half_width is None else min(n // 2, int(round(half_width / delta_rho)))
    window = slice(n // 2 - half, n // 2 + half)
    low, high = (window.start - n / 2) * delta_rho, (window.stop - n / 2) * delta_rho
    return window, (low, high, high, low)


def _contours(ax, detector, delta_rho, window, colors=None, labels=True):
    """Outline the ten detector regions; ``colors`` maps a class to a color (the others are white)."""
    n = detector.shape[1]
    coords = (np.arange(n) - (n - 1) / 2) * delta_rho
    for k, mask in enumerate(detector):
        color = (colors or {}).get(k, "white")
        ax.contour(coords[window], coords[window], mask[window, window], levels=[0.5], colors=[color], linewidths=1.2)
        if labels and mask[window, window].any():
            rows, cols = np.nonzero(mask[window, window])
            ax.text(coords[window][cols].mean(), coords[window][rows].mean(), str(k), color="white", fontsize=8,
                    ha="center", va="center", fontweight="bold")


# -----------------------------------------------------------------------------
# Training and classification
# -----------------------------------------------------------------------------


def curves(history: dict[str, list[float]]) -> None:
    """Training and validation accuracy and loss per epoch; dotted line: epoch of the best validation accuracy."""
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    best = int(np.argmax(history["val_accuracy"])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    for ax, key, label, scale in ((axes[0], "accuracy", "Accuracy (%)", 100), (axes[1], "loss", "Loss", 1)):
        ax.plot(epochs, scale * np.array(history[key]), "o-", color=BLUE, label="training")
        ax.plot(epochs, scale * np.array(history["val_" + key]), "s-", color=ORANGE, label="validation")
        ax.axvline(best, color=SLATE, ls=":", label=f"best validation accuracy (epoch {best})")
        ax.set(xlabel="Epoch", ylabel=label, xticks=epochs)
        ax.legend(frameon=False)
    plt.show()


def confusion(counts: np.ndarray) -> None:
    """Confusion matrix (rows: true digit, columns: predicted); colors are the row-normalized share."""
    share = counts / counts.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.6, 5), layout="constrained")
    image = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for row in range(10):
        for col in range(10):
            ax.text(col, row, counts[row, col], ha="center", va="center", fontsize=8,
                    color="white" if share[row, col] > 0.5 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit", ylabel="True digit")
    fig.colorbar(image, ax=ax, label="Share of the true digit")
    plt.show()


def digit_bars(series: dict[str, np.ndarray], ylabel: str = "%") -> None:
    """One bar chart per entry of ``series`` (10 values: one per digit)."""
    fig, axes = plt.subplots(1, len(series), figsize=(4.2 * len(series), 3.4), layout="constrained", squeeze=False)
    for ax, (title, values) in zip(axes[0], series.items()):
        ax.bar(range(10), values, color=BLUE)
        ax.set(xticks=range(10), xlabel="True digit", ylabel=ylabel, title=title)
    plt.show()


def matrices(mats: dict[str, np.ndarray], percent: bool = True) -> None:
    """Heatmaps of 10 x 10 optical matrices (rows: true digit, columns: detector channel)."""
    fig, axes = plt.subplots(1, len(mats), figsize=(5.4 * len(mats), 5), layout="constrained", squeeze=False)
    for ax, (title, values) in zip(axes[0], mats.items()):
        values = values * (100 if percent else 1)
        top = float(np.nanmax(values))
        image = ax.imshow(np.ma.masked_invalid(values), cmap="Blues", vmin=0, vmax=top)
        for row in range(10):
            for col in range(10):
                if np.isfinite(values[row, col]):
                    ax.text(col, row, f"{values[row, col]:.1f}", ha="center", va="center", fontsize=7,
                            color="white" if values[row, col] > 0.6 * top else "black")
        ax.set(xticks=range(10), yticks=range(10), xlabel="Detector channel", ylabel="True digit", title=title)
        fig.colorbar(image, ax=ax, shrink=0.8, label="%" if percent else "")
    plt.show()


# -----------------------------------------------------------------------------
# Embedding and architecture
# -----------------------------------------------------------------------------


def embedding(image: np.ndarray, field: np.ndarray, delta_rho: float) -> None:
    """The 28 x 28 input, the complex field it becomes (amplitude) in the whole window, and a zoom on it."""
    n = field.shape[0]
    full, full_extent = _window(n, delta_rho)
    zoom, zoom_extent = _window(n, delta_rho, 1.5 * image.shape[0] * delta_rho / 2)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title(f"MNIST image ({image.shape[0]}x{image.shape[1]} pixels)")
    axes[1].imshow(np.abs(field), cmap="gray", extent=full_extent)
    side = image.shape[0] * delta_rho
    axes[1].add_patch(Rectangle((-side / 2, -side / 2), side, side, fill=False, edgecolor=ORANGE))
    axes[1].set_title(f"Field amplitude in the {n}x{n} window")
    axes[2].imshow(np.abs(field)[zoom, zoom], cmap="gray", extent=zoom_extent)
    axes[2].set_title("Zoom: pixel value = amplitude, zero outside")
    for ax in axes[1:]:
        ax.set(xlabel=r"$x/\lambda$", ylabel=r"$y/\lambda$")
    axes[0].axis("off")
    plt.show()


def architecture(num_masks: int, params: dict, n_points: int, detector: np.ndarray) -> None:
    """To-scale side view (transverse size versus z) of the optical path."""
    pitch, step = params["delta_rho"], params["delta_z"]
    window, mask, digit = n_points * pitch, params["mask_grid_samples"] * pitch, 28 * pitch
    rows = np.flatnonzero(np.any(detector > 0, axis=(0, 2)))
    det = ((rows.min() - n_points / 2) * pitch, (rows.max() + 1 - n_points / 2) * pitch)
    thick = max(step * 0.05, 0.5)
    fig, ax = plt.subplots(figsize=(max(9, 2.6 * (num_masks + 2)), 4.6), layout="constrained")
    for k in range(num_masks + 2):
        ax.axvline(k * step, color=SLATE, lw=0.8, ls=":")
    ax.add_patch(Rectangle((-thick / 2, -digit / 2), thick, digit, color=BLUE, label="MNIST input"))
    for k in range(1, num_masks + 1):
        ax.add_patch(Rectangle((k * step - thick / 2, -mask / 2), thick, mask, color=ORANGE,
                               label="Phase mask" if k == 1 else None))
        ax.text(k * step, mask / 2 + window * 0.02, f"Mask {k}", ha="center", va="bottom")
    ax.add_patch(Rectangle(((num_masks + 1) * step - thick / 2, det[0]), thick, det[1] - det[0], color=TEAL,
                           label="Detector (10 regions)"))
    for k in range(num_masks + 1):
        ax.annotate("", xy=((k + 1) * step - thick, 0), xytext=(k * step + thick, 0),
                    arrowprops={"arrowstyle": "->", "color": "black"})
        ax.text((k + 0.5) * step, window * 0.03, f"FFT-DI\n{step:g}λ", ha="center", va="bottom")
    ax.set(xlim=(-step * 0.35, (num_masks + 1.35) * step), ylim=(-window * 0.54, window * 0.54),
           xlabel=r"Propagation distance $z/\lambda$", ylabel=r"Transverse position $x/\lambda$",
           title=f"Optical path to scale: window {window:g}λ, mask {mask:g}λ, input {digit:g}λ")
    ax.legend(loc="upper right", frameon=False)
    plt.show()


def detector_layout(detector: np.ndarray, params: dict) -> None:
    """The ten detector regions on the computational window (with the phase-mask aperture) and zoomed in."""
    n, pitch = detector.shape[1], params["delta_rho"]
    ys, xs = np.nonzero(detector.any(axis=0))
    margin = 8
    zoom = slice(min(ys.min(), xs.min()) - margin, max(ys.max(), xs.max()) + margin + 1)
    labels = np.full((n, n), np.nan)
    for k, mask in enumerate(detector):
        labels[mask > 0.5] = k
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), layout="constrained")
    for ax, window, title in ((axes[0], slice(0, n), "Computational window"), (axes[1], zoom, "Detector region")):
        low, high = (window.start - n / 2) * pitch, (window.stop - n / 2) * pitch
        ax.set_facecolor("#10131C")
        ax.imshow(np.ma.masked_invalid(labels[window, window]), cmap="tab10", vmin=-0.5, vmax=9.5,
                  extent=(low, high, high, low))
        ax.set(title=title, xlabel=r"$x/\lambda$", ylabel=r"$y/\lambda$")
    half = params["mask_grid_samples"] * pitch / 2
    axes[0].add_patch(Rectangle((-half, -half), 2 * half, 2 * half, fill=False, edgecolor="white", ls="--"))
    axes[0].text(-half, -half, " phase-mask aperture", color="white", va="bottom")
    _contours(axes[1], detector, pitch, zoom)
    plt.show()


# -----------------------------------------------------------------------------
# What the network learned and how it works on one image
# -----------------------------------------------------------------------------


def masks(thetas: dict[str, np.ndarray]) -> None:
    """Learned phase parameters of every mask: one pixel per trainable value, phase = 2*pi*theta."""
    fig, axes = plt.subplots(1, len(thetas), figsize=(4.6 * len(thetas), 4.8), layout="constrained", squeeze=False)
    for ax, (name, theta) in zip(axes[0], thetas.items()):
        image = ax.imshow(theta, cmap=PHASE_MAP, vmin=0, vmax=1, interpolation="nearest")
        ax.set(title=f"{name} ({theta.shape[0]}x{theta.shape[1]} pixels)", xlabel="pixel x", ylabel="pixel y")
    fig.colorbar(image, ax=axes[0].tolist(), shrink=0.8, label=r"$\theta$ (phase $=2\pi\theta$)")
    plt.show()


def fields(stages: dict[str, np.ndarray], delta_rho: float, delta_z: float, kind: str = "intensity",
           half_width: float | None = None, log: bool = False) -> None:
    """The field after every layer of the network, one panel each (z in lambda).

    ``kind``: ``intensity`` (each panel relative to its own maximum; ``log`` in dB, floor -60) or ``phase``
    (radians, where the amplitude is above 0.1% of the maximum). ``half_width`` crops the central region.
    """
    first = next(iter(stages.values()))
    window, extent = _window(first.shape[0], delta_rho, half_width)
    ncols = min(4, len(stages))
    fig, axes = plt.subplots(-(-len(stages) // ncols), ncols, figsize=(3.6 * ncols, 3.4 * -(-len(stages) // ncols)),
                             layout="constrained", squeeze=False)
    for ax, (name, field) in zip(axes.flat, stages.items()):
        part = field[window, window]
        if kind == "phase":
            data = np.ma.masked_where(np.abs(part) < 1e-3 * np.abs(field).max(), np.angle(part))
            image = ax.imshow(data, cmap=PHASE_MAP, vmin=-np.pi, vmax=np.pi, extent=extent)
        else:
            intensity = np.abs(part) ** 2 / np.abs(field).max() ** 2
            data = np.maximum(10 * np.log10(np.maximum(intensity, 1e-12)), -60) if log else intensity
            image = ax.imshow(data, cmap=INTENSITY_MAP, extent=extent, vmin=-60 if log else 0, vmax=0 if log else None)
        number = int(name.split("_")[-1]) if name != "Embedding" else 0
        ax.set_title(f"{name}  (z = {number * delta_z:g}λ)", fontsize=9)
        fig.colorbar(image, ax=ax, shrink=0.75)
    for ax in axes.flat[len(stages):]:
        ax.set_visible(False)
    fig.supxlabel(r"$x/\lambda$")
    fig.supylabel(r"$y/\lambda$")
    plt.show()


def inference(image: np.ndarray, true_label: int, q: np.ndarray, final_field: np.ndarray, detector: np.ndarray,
              delta_rho: float) -> None:
    """One image: the input, the intensity on the detector plane with the ten regions, and the captured powers.

    Green marks the true digit and magenta the predicted one (only green when it is correct).
    """
    predicted = int(np.argmax(q))
    ys, xs = np.nonzero(detector.any(axis=0))
    margin = 8
    window = slice(min(ys.min(), xs.min()) - margin, max(ys.max(), xs.max()) + margin + 1)
    n = detector.shape[1]
    intensity = np.abs(final_field) ** 2
    low, high = (window.start - n / 2) * delta_rho, (window.stop - n / 2) * delta_rho
    share = 100 * q / q.sum()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained", gridspec_kw={"width_ratios": (0.8, 1.2, 1.2)})
    axes[0].imshow(image, cmap="gray")
    axes[0].axis("off")
    axes[0].set_title(f"Input (true digit {true_label})")
    shown = axes[1].imshow(intensity[window, window], cmap=INTENSITY_MAP, extent=(low, high, high, low))
    _contours(axes[1], detector, delta_rho, window, colors={predicted: "#FF5CCB", true_label: "#20E4AF"})
    axes[1].set(title="Detector plane", xlabel=r"$x/\lambda$", ylabel=r"$y/\lambda$")
    fig.colorbar(shown, ax=axes[1], shrink=0.8, label="Intensity (relative)")
    colors = [TEAL if k == true_label else (MAGENTA if k == predicted else SLATE) for k in range(10)]
    axes[2].bar(range(10), share, color=colors)
    axes[2].set(xticks=range(10), xlabel="Detector channel", ylabel="Share of captured power (%)",
                title=f"Predicted {predicted}: {'correct' if predicted == true_label else 'wrong'}")
    plt.show()
