"""Photonic neural network (PNN): MNIST splits, optical layers, detector, losses and model builders.

Optical flow: MNIST image -> embedding -> propagation -> [phase mask -> propagation] x L -> detector.
All lengths are in wavelengths (lambda = 1) and optical powers are relative, not calibrated watts.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 28
NUM_CLASSES = 10
VALIDATION_PER_CLASS_FULL = 500  # validation images per class in "full" mode
DEMO_SIZES = {"train": 1000, "val": 1000, "test": 2000}  # images per split in "demo" mode
EPS_FRACTION = 1e-8  # relative regularizer that keeps probabilities and logs finite when a region gets no light
POWER_FLOOR = 1e-12  # lower bound for reference powers, avoids division by zero


def set_seeds(seed: int = 42) -> None:
    """Set the Python, NumPy and TensorFlow seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)


# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------


def _stratified_split(labels, val_per_class, seed):
    """Deterministic class-stratified train/validation split (indices).

    Takes ``val_per_class`` random samples of every class for validation and the rest for training.
    """
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in range(NUM_CLASSES):
        cls_idx = np.flatnonzero(labels == cls).copy()
        rng.shuffle(cls_idx)
        val_idx.extend(cls_idx[:val_per_class])
        train_idx.extend(cls_idx[val_per_class:])
    train_idx, val_idx = np.asarray(train_idx, dtype=np.int64), np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _balanced_subset(labels, total_size, seed):
    """Deterministic, exactly class-balanced subset (indices)."""
    rng = np.random.default_rng(seed)
    per_class = total_size // NUM_CLASSES
    subset = []
    for cls in range(NUM_CLASSES):
        cls_idx = np.flatnonzero(labels == cls).copy()
        rng.shuffle(cls_idx)
        subset.extend(cls_idx[:per_class])
    subset = np.asarray(subset, dtype=np.int64)
    rng.shuffle(subset)
    return subset


def load_mnist(data_mode: str = "demo", seed: int = 42) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """MNIST as ``{"train", "val", "test"}`` -> ``(images in [0, 1], labels)``.

    ``full``: 55,000 train, 5,000 validation (500 per class) and the 10,000 MNIST test images.
    ``demo``: balanced subsets of 1,000 / 1,000 / 2,000 images, for quick checks.
    The test split is the official MNIST test set and is never used for training or model selection.
    """
    if data_mode not in ("demo", "full"):
        raise ValueError("data_mode must be 'demo' or 'full'.")
    (x_all, y_all), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_all, x_test = x_all.astype("float32") / 255.0, x_test.astype("float32") / 255.0
    train_idx, val_idx = _stratified_split(y_all, VALIDATION_PER_CLASS_FULL, seed)
    data = {
        "train": (x_all[train_idx], y_all[train_idx]),
        "val": (x_all[val_idx], y_all[val_idx]),
        "test": (x_test, y_test),
    }
    if data_mode == "demo":
        for offset, name in enumerate(("train", "val", "test"), start=1):
            x, y = data[name]
            keep = _balanced_subset(y, DEMO_SIZES[name], seed + offset)
            data[name] = (x[keep], y[keep])
    return data


# -----------------------------------------------------------------------------
# Layers
# -----------------------------------------------------------------------------


class FreeSpacePropagation(keras.layers.Layer):
    """Non-trainable FFT-DI free-space propagation (Rayleigh-Sommerfeld).

    Linear convolution of the field with the diffraction kernel, evaluated with FFTs of size
    2N - 1 (zero padding avoids wrap-around). The N x N window acts as an aperture.

    Args:
        delta_z: Propagation distance.
        wavelength: Wavelength of the light.
        delta_rho: Sampling pitch of the grid (same length unit as ``delta_z``).
        n_points: Samples per side (N) of the square computational window.
    """

    def __init__(self, delta_z, wavelength, delta_rho, n_points, **kwargs):
        super().__init__(**kwargs)
        self.delta_z = float(delta_z)
        self.wavelength = float(wavelength)
        self.delta_rho = float(delta_rho)
        self.n_points = int(n_points)

        # Kernel sampled on a (2N - 1) x (2N - 1) grid of lateral offsets, so that it covers every
        # source-to-observation distance inside the N x N window.
        offsets = tf.cast(tf.range(-(self.n_points - 1), self.n_points), tf.float32) * tf.cast(
            self.delta_rho, tf.float32
        )
        x_grid, y_grid = tf.meshgrid(offsets, offsets, indexing="xy")
        wave_number = tf.cast(2.0 * np.pi / self.wavelength, tf.float32)
        z_value = tf.cast(self.delta_z, tf.float32)
        radius = tf.sqrt(x_grid**2 + y_grid**2 + z_value**2)

        radius = tf.cast(radius, tf.complex64)
        wave_number = tf.cast(wave_number, tf.complex64)
        z_value = tf.cast(z_value, tf.complex64)
        # Rayleigh-Sommerfeld kernel:
        kernel = (
            -(1.0 / (2.0 * np.pi))
            * (z_value / radius**2)
            * (1j * wave_number - 1.0 / radius)
            * tf.exp(1j * wave_number * radius)
        )
        self.kernel_fft = tf.signal.fft2d(kernel)  # computed once; the kernel is fixed

    def call(self, inputs):
        """Propagate a batch of complex fields (B, N, N) over ``delta_z``."""
        field = tf.cast(inputs, tf.complex64)
        pad_size = self.n_points - 1
        padded = tf.pad(field, [[0, 0], [0, pad_size], [0, pad_size]])  # (B, 2N - 1, 2N - 1)
        result = tf.signal.ifft2d(tf.signal.fft2d(padded) * self.kernel_fft)  # linear convolution
        result *= tf.cast(self.delta_rho**2, tf.complex64)  # area element of the discretized integral
        # Keep the part that corresponds to the original N x N window.
        return result[:, self.n_points - 1 : 2 * self.n_points - 1, self.n_points - 1 : 2 * self.n_points - 1]


class Embedding(keras.layers.Layer):
    """Center-pad a 28 x 28 image and cast it to a complex optical field (pixel value = amplitude).

    Args:
        padding: ``[[top, bottom], [left, right]]`` zero padding that centers the image in the N x N grid.
    """

    def __init__(self, padding, **kwargs):
        super().__init__(**kwargs)
        self.padding = [list(values) for values in padding]

    def call(self, inputs):
        padded = tf.pad(inputs, [[0, 0]] + self.padding)
        return tf.cast(padded, tf.complex64)


class ClipConstraint(keras.constraints.Constraint):
    """Keep the trainable phase values in [0, 1]."""

    def __call__(self, weights):
        return tf.clip_by_value(weights, 0.0, 1.0)


class PhaseMask(keras.layers.Layer):
    """Trainable pixelated phase-only mask: ``theta`` (M x M, in [0, 1]) maps to phases 2*pi*theta.

    The mask only changes the phase of the field; the amplitude is untouched. ``theta`` starts at 0.5
    (a uniform phase of pi) and is kept in [0, 1] by ``ClipConstraint``.

    Args:
        n_points: Samples per side (N) of the computational grid.
        num_pixels: Phase pixels per side (M) of the mask, i.e. the number of trainable values per side.
        mask_grid_samples: Grid samples per side covered by the mask (must not exceed ``n_points``).
    """

    def __init__(self, n_points, num_pixels, mask_grid_samples, **kwargs):
        super().__init__(**kwargs)
        self.n_points = int(n_points)
        self.num_pixels = int(num_pixels)
        self.mask_grid_samples = int(mask_grid_samples)
        self.theta = self.add_weight(
            name="theta",
            shape=(self.num_pixels, self.num_pixels),
            initializer=keras.initializers.Constant(0.5),
            trainable=True,
            constraint=ClipConstraint(),
        )

    def phase_map(self):
        """Phase shift (N x N) on the complete computational grid; zero outside the mask."""
        # Each of the M x M phase pixels is repeated over the grid samples it covers (nearest neighbour).
        theta = tf.image.resize(
            self.theta[None, :, :, None], (self.mask_grid_samples, self.mask_grid_samples), method="nearest"
        )[0, :, :, 0]
        pad_start = (self.n_points - self.mask_grid_samples) // 2
        pad_end = self.n_points - self.mask_grid_samples - pad_start
        theta = tf.pad(theta, [[pad_start, pad_end], [pad_start, pad_end]])  # center the mask in the grid
        return tf.constant(2.0 * np.pi, tf.float32) * theta

    def call(self, inputs):
        """Multiply the field by ``exp(i * phase)``."""
        phase = self.phase_map()
        phase_factor = tf.complex(tf.cos(phase), tf.sin(phase))
        return tf.cast(inputs, tf.complex64) * phase_factor


def _detector_matrix(detector):
    """Flatten (10, N, N) masks into the (N*N, 10) matrix that integrates intensity per class."""
    return tf.constant(np.asarray(detector, dtype=np.float32).reshape(NUM_CLASSES, -1).T)


class ToDetector(keras.layers.Layer):
    """Integrate the intensity over the ten detector regions and normalize by the largest score.

    The output (B, 10) is the model prediction: the argmax is the predicted digit. In baseline mode it is
    passed to the cross-entropy as is.
    """

    def __init__(self, detector, **kwargs):
        super().__init__(**kwargs)
        self.detector_matrix = _detector_matrix(detector)

    def call(self, inputs):
        intensity = tf.math.square(tf.abs(inputs))
        powers = tf.matmul(tf.reshape(intensity, (tf.shape(intensity)[0], -1)), self.detector_matrix)
        return tf.math.divide_no_nan(powers, tf.reduce_max(powers, axis=1, keepdims=True))


class RawOpticalReadout(keras.layers.Layer):
    """Physical region powers ``q_k`` and the sampled detector-plane power ``P_plane``.

    Unlike ``ToDetector`` the powers are not normalized: each is the intensity sum multiplied by the
    pixel area, so they can be compared with the input power (used by the focus loss).
    """

    def __init__(self, detector, delta_rho, **kwargs):
        super().__init__(**kwargs)
        self.detector_matrix = _detector_matrix(detector)
        self.area = tf.constant(float(delta_rho) ** 2, tf.float32)

    def call(self, inputs):
        intensity = tf.math.square(tf.abs(tf.cast(inputs, tf.complex64)))
        flat = tf.reshape(intensity, (tf.shape(intensity)[0], -1))
        return tf.matmul(flat, self.detector_matrix) * self.area, tf.reduce_sum(flat, axis=1) * self.area


# -----------------------------------------------------------------------------
# Configuration, detector and model
# -----------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Everything that defines one model and its training (saved as config.json)."""

    data_mode: str = "demo"  # "demo" (quick check) or "full"
    loss_mode: str = "baseline"  # "baseline": cross-entropy | "focus": cross-entropy + alpha * focus term
    alpha_focus: float = 0.2  # weight of the focus term (only used when loss_mode == "focus")
    power_reference: str = "input"  # focus denominator: "input" or "detector_plane"
    num_phase_layers: int = 3  # L phase masks, each followed by a propagation
    phase_pixel_lambda: float = 1.0  # phase-pixel size; the mask has floor(phase_mask_size / pixel) pixels per side
    epochs: int = 4
    batch_size: int = 8
    learning_rate: float = 1e-3
    seed: int = 42
    detector_file: str = "data/10_classes_standard.npy"
    wavelength: float = 1.0
    grid_points: int = 500  # N: samples per side of the computational window
    domain_size_lambda: float = 150.0  # window side
    propagation_distance_lambda: float = 30.0  # distance of every propagation
    phase_mask_size_lambda: float = 60.0  # side of the phase mask

    def __post_init__(self):
        """Validate the options so that a wrong configuration fails before any training starts."""
        if self.data_mode not in ("demo", "full"):
            raise ValueError("data_mode must be 'demo' or 'full'.")
        if self.loss_mode not in ("baseline", "focus"):
            raise ValueError("loss_mode must be 'baseline' or 'focus'.")
        if self.power_reference not in ("input", "detector_plane"):
            raise ValueError("power_reference must be 'input' or 'detector_plane'.")
        if self.num_phase_layers < 1 or self.epochs < 1 or self.batch_size < 1:
            raise ValueError("num_phase_layers, epochs and batch_size must be positive.")

    @property
    def name(self) -> str:
        """Short run name, e.g. ``focus-a0.2_L3_full``, used for run folders."""
        loss = "baseline" if self.loss_mode == "baseline" else f"focus-a{self.alpha_focus:g}"
        return f"{loss}_L{self.num_phase_layers}_{self.data_mode}"


def optical_parameters(cfg: RunConfig) -> dict:
    """Derived geometry: sampling pitch, distances and the phase-mask discretization.

    ``delta_rho`` is the sampling pitch, ``mask_pixels`` the trainable phase pixels per side (M) and
    ``mask_grid_samples`` the number of grid samples the mask spans.
    """
    domain_size = cfg.domain_size_lambda * cfg.wavelength
    delta_rho = domain_size / cfg.grid_points
    mask_grid_samples = round(cfg.phase_mask_size_lambda * cfg.wavelength / delta_rho)
    mask_pixels = int(np.floor(cfg.phase_mask_size_lambda / cfg.phase_pixel_lambda))
    if mask_pixels < 1 or mask_grid_samples > cfg.grid_points or cfg.grid_points < IMAGE_SIZE:
        raise ValueError("The phase mask does not fit the computational grid.")
    return {
        "wavelength": float(cfg.wavelength),
        "domain_size": float(domain_size),
        "delta_rho": float(delta_rho),
        "delta_z": float(cfg.propagation_distance_lambda * cfg.wavelength),
        "mask_pixels": mask_pixels,
        "mask_grid_samples": mask_grid_samples,
    }


def build_detector(cfg: RunConfig) -> np.ndarray:
    """Ten binary detector regions, shape (10, N, N), adapted from the (10, H, W) detector file.

    The file layout is resized (nearest neighbour) onto a centered square region of the grid whose
    physical size is 28 pixels of the input image.
    """
    n, domain_size = cfg.grid_points, cfg.domain_size_lambda * cfg.wavelength
    path = Path(cfg.detector_file).expanduser()
    source = np.load(path if path.is_absolute() else ROOT / path, allow_pickle=False)
    if source.ndim != 3 or source.shape[0] != NUM_CLASSES or not np.all((source == 0) | (source == 1)):
        raise ValueError(f"Expected a binary detector file of shape (10, H, W), got {source.shape}.")

    delta = domain_size / n
    span = (n - 1) * delta  # sampled span of the domain
    # Side (in grid samples) of the square region the detector file is resized to.
    side = int(np.rint(n * (IMAGE_SIZE * delta) / span))
    if (n - side) % 2:
        side -= 1  # keep the symmetric padding
    # Nearest-neighbour resampling: centre of every target sample mapped to a source row / column.
    rows = np.minimum(np.floor((np.arange(side) + 0.5) * source.shape[1] / side).astype(int), source.shape[1] - 1)
    cols = np.minimum(np.floor((np.arange(side) + 0.5) * source.shape[2] / side).astype(int), source.shape[2] - 1)
    masks = np.zeros((NUM_CLASSES, n, n), dtype=np.float32)
    start = (n - side) // 2
    masks[:, start : start + side, start : start + side] = source[:, rows][:, :, cols]
    if np.any(masks.sum(axis=(1, 2)) == 0) or np.any(masks.sum(axis=0) > 1):
        raise ValueError("Detector regions must be non-empty and must not overlap.")
    return masks


def build_pnn(cfg: RunConfig, detector: np.ndarray, params: dict) -> keras.Sequential:
    """Embedding -> propagation -> [phase mask -> propagation] x L -> detector scores.

    Layer names (``Embedding``, ``Propagation_k``, ``Phase_Mask_k``, ``Detector``) are used by
    ``layer_fields``, ``phase_masks`` and ``make_optical_observables``.
    """
    n = cfg.grid_points
    pad_start = (n - IMAGE_SIZE) // 2
    pad_end = n - IMAGE_SIZE - pad_start
    padding = [[pad_start, pad_end], [pad_start, pad_end]]

    def propagation(name):
        return FreeSpacePropagation(params["delta_z"], params["wavelength"], params["delta_rho"], n, name=name)

    layers = [
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype=tf.float32, name="MNIST_Input"),
        Embedding(padding, name="Embedding"),
        propagation("Propagation_1"),
    ]
    for k in range(1, cfg.num_phase_layers + 1):
        layers.append(PhaseMask(n, params["mask_pixels"], params["mask_grid_samples"], name=f"Phase_Mask_{k}"))
        layers.append(propagation(f"Propagation_{k + 1}"))
    layers.append(ToDetector(detector, name="Detector"))
    return keras.Sequential(layers, name=f"PNN_PhaseIII_{cfg.num_phase_layers}L")


def build_model(cfg: RunConfig) -> tuple[keras.Sequential, np.ndarray, dict]:
    """``(model, detector, params)`` of an untrained network for a configuration."""
    params = optical_parameters(cfg)
    detector = build_detector(cfg)
    return build_pnn(cfg, detector, params), detector, params


def layer_fields(model: keras.Sequential, image: np.ndarray) -> dict[str, np.ndarray]:
    """Complex field (N, N) after every optical layer for one 28 x 28 image, keyed by layer name.

    Stops before the ``Detector`` layer, so only the fields (not the scores) are returned.
    """
    field, fields = np.asarray(image, dtype=np.float32)[None], {}
    for layer in model.layers:
        if layer.name == "Detector":
            break
        field = layer(field)
        fields[layer.name] = field.numpy()[0]
    return fields


def phase_masks(model: keras.Sequential) -> dict[str, np.ndarray]:
    """Learned phase parameters ``theta`` (M x M, in [0, 1]) of every mask, keyed by layer name."""
    return {layer.name: layer.theta.numpy() for layer in model.layers if isinstance(layer, PhaseMask)}


# -----------------------------------------------------------------------------
# Training objectives
# -----------------------------------------------------------------------------


def make_optical_observables(model, detector, delta_rho):
    """Model ``x -> (q, P_plane)`` sharing the layers (and phases) of ``model``.

    The optical layers are reused, not copied, so training this model also trains ``model``.
    """
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype="float32", name="Focus_MNIST_Input")
    field = inputs
    for layer in model.layers:
        if layer.name == "Detector":
            break
        field = layer(field)
    q, p_plane = RawOpticalReadout(detector, delta_rho, name="Raw_Detector_Powers")(field)
    return keras.Model(inputs, [q, p_plane], name="PNN_Optical_Observables")


class EfficiencyPNN(keras.Model):
    """Focus-loss trainer: ``L = -log p_y + alpha * [-log(q_y / P_ref + eps)]``.

    ``p`` are the detector powers normalized to probabilities and ``q_y`` is the power captured by the
    correct region, so the focus term rewards concentrating light on the right detector. ``P_ref`` is the
    input power or the detector-plane power (``power_reference``). History holds ``loss``, ``accuracy``,
    ``cls_loss`` (cross-entropy) and ``focus_loss`` (unweighted focus term), plus their ``val_`` versions.
    The phase layers are shared with the base model.

    Args:
        observables: Model ``x -> (q, P_plane)`` from ``make_optical_observables``.
        delta_rho: Sampling pitch of the grid.
        alpha_focus: Weight of the focus term.
        power_reference: ``"input"`` or ``"detector_plane"``.
    """

    def __init__(self, observables, delta_rho, alpha_focus, power_reference="input", **kwargs):
        kwargs.setdefault("name", "PNN_PhaseIII_Focus")
        super().__init__(**kwargs)
        self.observables = observables
        self.alpha_focus = tf.constant(alpha_focus, tf.float32)
        self.power_reference = power_reference
        self.eps_fraction = tf.constant(EPS_FRACTION, tf.float32)
        self.power_floor = tf.constant(POWER_FLOOR, tf.float32)
        self.area = tf.constant(float(delta_rho) ** 2, tf.float32)

        self.loss_metric = keras.metrics.Mean(name="loss")
        self.acc_metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        self.cls_metric = keras.metrics.Mean(name="cls_loss")
        self.focus_metric = keras.metrics.Mean(name="focus_loss")

    @property
    def metrics(self):
        """Metrics reset by Keras at the start of every epoch."""
        return [self.loss_metric, self.acc_metric, self.cls_metric, self.focus_metric]

    def _input_power(self, images):
        # The embedding uses the pixel value as amplitude with zero padding, so padding adds no power.
        return tf.reduce_sum(tf.square(tf.cast(images, tf.float32)), axis=(1, 2)) * self.area

    def _probabilities(self, q, p_input):
        # Detector powers -> probabilities. A tiny power proportional to the input power is added to every
        # region so that no probability is exactly zero (the cross-entropy stays finite).
        eps_q = self.eps_fraction * tf.maximum(p_input, self.power_floor)[:, None]
        return (q + eps_q) / (tf.reduce_sum(q, axis=1, keepdims=True) + 10.0 * eps_q)

    def call(self, images, training=False):
        """Class probabilities (B, 10) for a batch of images."""
        q, _ = self.observables(images, training=training)
        return self._probabilities(q, self._input_power(images))

    def loss_terms(self, images, labels, training=False):
        """Per-sample ``total``, ``cls`` and ``focus`` losses and the probabilities ``probs``."""
        images = tf.cast(images, tf.float32)
        labels = tf.cast(tf.reshape(labels, (-1,)), tf.int32)
        q, p_plane = self.observables(images, training=training)
        p_input = self._input_power(images)
        q_correct = tf.gather(q, labels, axis=1, batch_dims=1)  # power in the region of the true class
        p_ref = tf.maximum(p_input if self.power_reference == "input" else p_plane, self.power_floor)
        probs = self._probabilities(q, p_input)
        cls = keras.losses.sparse_categorical_crossentropy(labels, probs, from_logits=False)
        focus = -tf.math.log(q_correct / p_ref + self.eps_fraction)  # 0 when all reference power hits the target
        return {"total": cls + self.alpha_focus * focus, "cls": cls, "focus": focus, "probs": probs}

    def _update_metrics(self, labels, terms):
        """Accumulate the epoch metrics with the batch losses and return their running values."""
        self.loss_metric.update_state(terms["total"])
        self.acc_metric.update_state(labels, terms["probs"])
        self.cls_metric.update_state(terms["cls"])
        self.focus_metric.update_state(terms["focus"])
        return {metric.name: metric.result() for metric in self.metrics}

    def train_step(self, data):
        """One optimizer step on the batch-mean total loss (custom: Keras ``fit`` calls this)."""
        images, labels = data
        with tf.GradientTape() as tape:
            terms = self.loss_terms(images, labels, training=True)
            batch_loss = tf.reduce_mean(terms["total"])
        variables = self.observables.trainable_variables  # the phase values of every mask
        self.optimizer.apply_gradients(zip(tape.gradient(batch_loss, variables), variables))
        return self._update_metrics(labels, terms)

    def test_step(self, data):
        """Evaluate a batch without updating weights (used for validation)."""
        images, labels = data
        return self._update_metrics(labels, self.loss_terms(images, labels, training=False))


class SaveBestBaseWeights(keras.callbacks.Callback):
    """Save the weights of the base model at the best validation accuracy (works for both losses).

    Epochs with a non-finite validation accuracy are ignored; ``best_epoch`` stays ``None`` if there is none.
    """

    def __init__(self, model, path):
        super().__init__()
        self.base_model, self.path = model, Path(path)
        self.best_value, self.best_epoch = -math.inf, None

    def on_epoch_end(self, epoch, logs=None):
        value = float((logs or {}).get("val_accuracy", float("nan")))
        if math.isfinite(value) and value > self.best_value:
            self.base_model.save_weights(self.path)
            self.best_value, self.best_epoch = value, epoch + 1


def build_trainer(cfg: RunConfig, model: keras.Sequential, detector: np.ndarray, delta_rho: float):
    """Compiled ``(trainer, observables)``: ``model`` itself for the baseline loss, an EfficiencyPNN for focus."""
    observables = make_optical_observables(model, detector, delta_rho)
    optimizer = keras.optimizers.Adam(learning_rate=cfg.learning_rate)
    # jit_compile=False: XLA has no GPU kernel for the gradient of the nearest-neighbour resize in PhaseMask.
    if cfg.loss_mode == "baseline":
        model.compile(
            optimizer=optimizer,
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            jit_compile=False,
        )
        return model, observables
    trainer = EfficiencyPNN(observables, delta_rho, cfg.alpha_focus, cfg.power_reference)
    trainer.compile(optimizer=optimizer, jit_compile=False)
    return trainer, observables


# -----------------------------------------------------------------------------
# Optical observables
# -----------------------------------------------------------------------------


def collect_observables(observables, x, y, delta_rho: float, batch_size: int = 8) -> dict[str, np.ndarray]:
    """Per-sample detector powers ``q`` (N, 10), plane power and input power, with labels and predictions."""
    q_parts, plane_parts = [], []
    for start in range(0, len(x), batch_size):
        batch = tf.convert_to_tensor(x[start : start + batch_size], tf.float32)
        q_batch, plane_batch = observables(batch, training=False)
        q_parts.append(q_batch.numpy())
        plane_parts.append(plane_batch.numpy())
    q = np.concatenate(q_parts).astype(np.float64)
    p_plane = np.concatenate(plane_parts).astype(np.float64)
    p_input = np.sum(np.square(np.asarray(x, dtype=np.float64)), axis=(1, 2)) * float(delta_rho) ** 2
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p_plane))) or np.any(q < 0):
        raise ValueError("Optical powers must be finite and nonnegative.")
    # The detector regions cannot capture more power than exists on the plane (small numerical tolerance).
    if np.any(q.sum(axis=1) > p_plane + 1e-5 * np.maximum(p_plane, 1e-12)):
        raise ValueError("Detector power exceeds the plane power; check the detector masks.")
    return {
        "true_label": np.asarray(y, dtype=np.int64),
        "predicted_label": np.argmax(q, axis=1).astype(np.int64),
        "q": q,
        "p_input": p_input,
        "p_plane": p_plane,
    }
