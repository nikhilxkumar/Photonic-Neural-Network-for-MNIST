"""Core photonic neural network components extracted from the Phase III notebooks.

Contents: MNIST splits, FFT-DI propagation, phase masks, detectors (standard file and
ring), the baseline and focus (EfficiencyPNN) training objectives, optical observables,
and the run configuration / artifact helpers used to rebuild trained models in notebooks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow import keras

PROJECT_ROOT = Path(__file__).resolve().parent
IMAGE_SIZE = 28
NUM_CLASSES = 10
VALIDATION_PER_CLASS_FULL = 500
DEMO_TRAIN_SIZE = 1000
DEMO_VAL_SIZE = 1000
DEMO_TEST_SIZE = 2000

LOSS_MODES = ("baseline", "focus")
POWER_REFERENCES = ("input", "detector_plane")
EPS_FRACTION = 1e-8
POWER_FLOOR = 1e-12

DEFAULT_STANDARD_DETECTOR = "data/10_classes_standard.npy"
RING_PATCH_SIDE = 4
RING_RADIUS = 10

# Run artifact names shared by the training scripts and load_run().
CONFIG_FILE = "config.json"
SUMMARY_FILE = "summary.json"
HISTORY_FILE = "history.csv"
WEIGHTS_FILE = "best.weights.h5"
DETECTOR_FILE = "detector_masks.npz"
VAL_PREDICTIONS_FILE = "predictions_val.npz"
LOG_FILE = "train.log"
CONFIG_SCHEMA_VERSION = 1
NUMERICS_VERSION = 1


def set_seeds(seed=42):
    """Set Python, NumPy, and TensorFlow seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _split_train_validation_stratified(labels, val_per_class, seed):
    """Create one deterministic class-stratified validation split."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for cls in range(NUM_CLASSES):
        cls_idx = np.flatnonzero(labels == cls).copy()
        rng.shuffle(cls_idx)
        val_idx.extend(cls_idx[:val_per_class])
        train_idx.extend(cls_idx[val_per_class:])

    train_idx = np.asarray(train_idx, dtype=np.int64)
    val_idx = np.asarray(val_idx, dtype=np.int64)
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return train_idx, val_idx


def _take_stratified_subset(labels, total_size, seed):
    """Return a deterministic and exactly balanced subset of indices."""
    if total_size % NUM_CLASSES:
        raise ValueError("Subset size must be divisible by 10.")

    rng = np.random.default_rng(seed)
    subset = []
    per_class = total_size // NUM_CLASSES
    for cls in range(NUM_CLASSES):
        cls_idx = np.flatnonzero(labels == cls).copy()
        if len(cls_idx) < per_class:
            raise ValueError(f"Not enough samples for class {cls}.")
        rng.shuffle(cls_idx)
        subset.extend(cls_idx[:per_class])

    subset = np.asarray(subset, dtype=np.int64)
    rng.shuffle(subset)
    return subset


def load_mnist_splits(data_mode="demo", seed=42):
    """Load the notebook's fixed MNIST split and optional demo subsets."""
    (x_train_all, y_train_all), (x_test_all, y_test_all) = keras.datasets.mnist.load_data()
    x_train_all = x_train_all.astype("float32") / 255.0
    x_test_all = x_test_all.astype("float32") / 255.0

    train_idx, val_idx = _split_train_validation_stratified(y_train_all, VALIDATION_PER_CLASS_FULL, seed)
    x_train, y_train = x_train_all[train_idx], y_train_all[train_idx]
    x_val, y_val = x_train_all[val_idx], y_train_all[val_idx]

    if data_mode == "full":
        return x_train, y_train, x_val, y_val, x_test_all, y_test_all
    if data_mode != "demo":
        raise ValueError("data_mode must be 'demo' or 'full'.")

    demo_train = _take_stratified_subset(y_train, DEMO_TRAIN_SIZE, seed + 1)
    demo_val = _take_stratified_subset(y_val, DEMO_VAL_SIZE, seed + 2)
    demo_test = _take_stratified_subset(y_test_all, DEMO_TEST_SIZE, seed + 3)
    return (
        x_train[demo_train],
        y_train[demo_train],
        x_val[demo_val],
        y_val[demo_val],
        x_test_all[demo_test],
        y_test_all[demo_test],
    )


class FreeSpacePropagation(keras.layers.Layer):
    """Non-trainable FFT-DI free-space propagation layer.

    Linear convolution of the field with the Rayleigh-Sommerfeld kernel, evaluated with
    circular FFTs of the minimal size 2N-1 (zero padding avoids wrap-around).
    """

    def __init__(self, delta_z, wavelength, delta_rho, n_points, **kwargs):
        super().__init__(**kwargs)
        self.delta_z = float(delta_z)
        self.wavelength = float(wavelength)
        self.delta_rho = float(delta_rho)
        self.n_points = int(n_points)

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
        kernel = (
            -(1.0 / (2.0 * np.pi))
            * (z_value / radius**2)
            * (1j * wave_number - 1.0 / radius)
            * tf.exp(1j * wave_number * radius)
        )
        self.kernel_fft = tf.signal.fft2d(kernel)

    def call(self, inputs):
        field = tf.cast(inputs, tf.complex64)
        pad_size = self.n_points - 1
        padded = tf.pad(field, [[0, 0], [0, pad_size], [0, pad_size]])
        result = tf.signal.ifft2d(tf.signal.fft2d(padded) * self.kernel_fft)
        result *= tf.cast(self.delta_rho**2, tf.complex64)
        return result[
            :,
            self.n_points - 1 : 2 * self.n_points - 1,
            self.n_points - 1 : 2 * self.n_points - 1,
        ]


class Embedding(keras.layers.Layer):
    """Center-pad a 28 x 28 image and cast it to a complex optical field."""

    def __init__(self, padding, **kwargs):
        super().__init__(**kwargs)
        self.padding = [list(values) for values in padding]

    def call(self, inputs):
        padded = tf.pad(inputs, [[0, 0]] + self.padding)
        return tf.cast(padded, tf.complex64)


class ClipConstraint(keras.constraints.Constraint):
    """Keep trainable phase values in the interval [0, 1]."""

    def __call__(self, weights):
        return tf.clip_by_value(weights, 0.0, 1.0)


class PhaseMask(keras.layers.Layer):
    """Trainable pixelated phase-only modulation layer."""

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
        """Return the phase shift on the complete computational grid."""
        theta = tf.image.resize(
            self.theta[None, :, :, None],
            (self.mask_grid_samples, self.mask_grid_samples),
            method="nearest",
        )[0, :, :, 0]
        pad_start = (self.n_points - self.mask_grid_samples) // 2
        pad_end = self.n_points - self.mask_grid_samples - pad_start
        theta = tf.pad(theta, [[pad_start, pad_end], [pad_start, pad_end]])
        return tf.constant(2.0 * np.pi, tf.float32) * theta

    def call(self, inputs):
        phase = self.phase_map()
        phase_factor = tf.complex(tf.cos(phase), tf.sin(phase))
        return tf.cast(inputs, tf.complex64) * phase_factor


def _detector_matrix(detector):
    """Flatten (10, N, N) masks into the (N*N, 10) matrix that integrates intensity per class."""
    detector = np.asarray(detector, dtype=np.float32)
    if detector.ndim != 3 or detector.shape[0] != NUM_CLASSES:
        raise ValueError("Expected detector masks of shape (10, N, N).")
    return tf.constant(detector.reshape(NUM_CLASSES, -1).T)


class ToDetector(keras.layers.Layer):
    """Integrate intensity over ten patches and normalize by the largest score."""

    def __init__(self, detector, **kwargs):
        super().__init__(**kwargs)
        self.detector_matrix = _detector_matrix(detector)

    def call(self, inputs):
        intensity = tf.math.square(tf.abs(inputs))
        powers = tf.matmul(tf.reshape(intensity, (tf.shape(intensity)[0], -1)), self.detector_matrix)
        return tf.math.divide_no_nan(powers, tf.reduce_max(powers, axis=1, keepdims=True))


class RawOpticalReadout(keras.layers.Layer):
    """Return the physical patch powers q_k and the sampled detector-plane power."""

    def __init__(self, detector, delta_rho, **kwargs):
        super().__init__(**kwargs)
        detector = np.asarray(detector, dtype=np.float32)
        if np.any(detector < 0) or np.any(detector > 1):
            raise ValueError("Detector masks must lie in [0, 1].")
        if np.max(np.sum(detector, axis=0)) > 1.0 + 1e-6:
            raise ValueError("Detector patches overlap; review power accounting.")
        self.detector_matrix = _detector_matrix(detector)
        self.area = tf.constant(float(delta_rho) ** 2, tf.float32)

    def call(self, inputs):
        intensity = tf.math.square(tf.abs(tf.cast(inputs, tf.complex64)))
        flat = tf.reshape(intensity, (tf.shape(intensity)[0], -1))
        return tf.matmul(flat, self.detector_matrix) * self.area, tf.reduce_sum(flat, axis=1) * self.area


# -----------------------------------------------------------------------------
# Detectors
# -----------------------------------------------------------------------------


def resolve_project_path(path):
    """Resolve relative paths against the pnn_phase3 directory."""
    path = Path(path).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_detector_masks(masks, n_points):
    """Check shape, binary values, non-empty classes, and non-overlapping patches."""
    masks = np.asarray(masks)
    if masks.shape != (NUM_CLASSES, n_points, n_points):
        raise ValueError(f"Expected detector shape (10, {n_points}, {n_points}), got {masks.shape}.")
    if not np.all(np.isfinite(masks)) or not np.all((masks == 0) | (masks == 1)):
        raise ValueError("Detector masks must be finite and binary after adaptation.")
    areas = np.count_nonzero(masks, axis=(1, 2))
    if np.any(areas == 0):
        raise ValueError(f"Detector classes without active samples: {np.flatnonzero(areas == 0).tolist()}.")
    if np.any(np.sum(masks, axis=0) > 1):
        raise ValueError("Detector patches overlap; optical power would be counted twice.")
    return masks.astype(np.float32, copy=False)


def standard_detector_region_side(n_points, domain_size):
    """Sample count of the detector region, preserving detector_ex.py's even padding."""
    # detector_ex.py uses x[-1]-x[0], not the nominal D, as the sampled domain span.
    delta = domain_size / n_points
    domain_span = (n_points - 1) * delta
    detector_size = IMAGE_SIZE * domain_size / n_points
    if detector_size > domain_span:
        raise ValueError("The physical detector region exceeds the computational domain.")
    side = int(np.rint(n_points * detector_size / domain_span))
    if (n_points - side) % 2:
        side -= 1  # Same symmetric-padding parity adjustment as detector_ex.py.
    if side < 1 or side > n_points:
        raise ValueError(f"Invalid resized detector side length: {side}.")
    return side


def build_standard_detector(path=DEFAULT_STANDARD_DETECTOR, n_points=500, domain_size=150.0):
    """Adapt the (10, H, W) detector file to the simulation grid.

    The nearest-neighbour index ``floor((i + 0.5) * H / side)`` is the one used by
    ``keras.layers.Resizing(interpolation="nearest")`` in the notebook.
    """
    file_path = resolve_project_path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Detector file not found: {file_path}.")
    data = np.load(file_path, allow_pickle=False)
    if data.ndim != 3 or data.shape[0] != NUM_CLASSES:
        raise ValueError(f"Expected source detector (10, H, W), got {data.shape}.")
    if not np.all(np.isfinite(data)) or not np.all((data == 0) | (data == 1)):
        raise ValueError("Source detector must contain finite binary masks.")

    side = standard_detector_region_side(n_points, domain_size)
    rows = np.minimum(np.floor((np.arange(side) + 0.5) * data.shape[1] / side).astype(int), data.shape[1] - 1)
    cols = np.minimum(np.floor((np.arange(side) + 0.5) * data.shape[2] / side).astype(int), data.shape[2] - 1)
    region = data[:, rows][:, :, cols].astype(np.float32)

    masks = np.zeros((NUM_CLASSES, n_points, n_points), dtype=np.float32)
    start = (n_points - side) // 2
    masks[:, start : start + side, start : start + side] = region
    return validate_detector_masks(masks, n_points)


def build_ring_detector(n_points=500, side=RING_PATCH_SIDE, radius=RING_RADIUS):
    """Ring of ten square patches around the grid centre (notebook's legacy_ring)."""
    detector = np.zeros((NUM_CLASSES, n_points, n_points), dtype=np.float32)
    for cls in range(NUM_CLASSES):
        angle = 2.0 * np.pi * cls / NUM_CLASSES - np.pi / 2.0
        row = int(round(n_points / 2 + radius * np.sin(angle) - side / 2))
        col = int(round(n_points / 2 + radius * np.cos(angle) - side / 2))
        detector[cls, row : row + side, col : col + side] = 1.0
    return validate_detector_masks(detector, n_points)


def standard_detector_spec(path=DEFAULT_STANDARD_DETECTOR):
    """JSON-serializable description of the standard file detector."""
    return {"kind": "standard", "path": str(path)}


def ring_detector_spec(side=RING_PATCH_SIDE, radius=RING_RADIUS):
    """JSON-serializable description of the ring detector."""
    return {"kind": "ring", "side": int(side), "radius": int(radius)}


def build_detector(spec, n_points=500, domain_size=150.0):
    """Build detector masks from a spec produced by *_detector_spec()."""
    kind = spec.get("kind")
    if kind == "standard":
        return build_standard_detector(spec.get("path", DEFAULT_STANDARD_DETECTOR), n_points, domain_size)
    if kind == "ring":
        return build_ring_detector(n_points, spec.get("side", RING_PATCH_SIDE), spec.get("radius", RING_RADIUS))
    raise ValueError(f"Unknown detector kind: {kind!r}. Use 'standard' or 'ring'.")


def optical_parameters(
    phase_pixel_lambda,
    n_points=500,
    wavelength=1.0,
    domain_size_lambda=150.0,
    propagation_distance_lambda=30.0,
    phase_mask_size_lambda=60.0,
    mask_pixels=None,
):
    """Resolve optical geometry; optional mask_pixels overrides phase resolution."""
    if phase_pixel_lambda <= 0 or n_points < IMAGE_SIZE:
        raise ValueError("Use a positive phase pixel size and n_points >= 28.")

    domain_size = domain_size_lambda * wavelength
    delta_rho = domain_size / n_points
    mask_grid_samples = round(phase_mask_size_lambda * wavelength / delta_rho)
    if mask_pixels is None:
        # Default resolution: one trainable pixel per phase_pixel_lambda across the mask.
        mask_pixels = int(np.floor(phase_mask_size_lambda / phase_pixel_lambda))
    else:
        if isinstance(mask_pixels, (bool, np.bool_)) or not isinstance(mask_pixels, (int, np.integer)):
            raise ValueError("mask_pixels must be a positive integer.")
        mask_pixels = int(mask_pixels)
        if mask_pixels > mask_grid_samples:
            raise ValueError("mask_pixels cannot exceed the sampled phase-mask side length.")
    if mask_pixels < 1 or mask_grid_samples > n_points:
        raise ValueError("The phase-mask discretization does not fit the computational grid.")
    return {
        "wavelength": float(wavelength),
        "domain_size": float(domain_size),
        "delta_rho": float(delta_rho),
        "delta_z": float(propagation_distance_lambda * wavelength),
        "mask_pixels": mask_pixels,
        "mask_grid_samples": mask_grid_samples,
    }


def build_pnn(
    detector,
    num_masks=2,
    phase_pixel_lambda=1.0,
    n_points=500,
    wavelength=1.0,
    domain_size_lambda=150.0,
    propagation_distance_lambda=30.0,
    phase_mask_size_lambda=60.0,
    mask_pixels=None,
):
    """Build Embedding -> propagation -> [mask -> propagation] x L -> detector."""
    if num_masks < 1:
        raise ValueError("num_masks must be at least 1.")
    detector = np.asarray(detector, dtype=np.float32)
    if detector.shape != (NUM_CLASSES, n_points, n_points):
        raise ValueError(f"Expected detector shape (10, {n_points}, {n_points}).")

    params = optical_parameters(
        phase_pixel_lambda,
        n_points,
        wavelength,
        domain_size_lambda,
        propagation_distance_lambda,
        phase_mask_size_lambda,
        mask_pixels=mask_pixels,
    )
    pad_start = (n_points - IMAGE_SIZE) // 2
    pad_end = n_points - IMAGE_SIZE - pad_start
    padding = [[pad_start, pad_end], [pad_start, pad_end]]

    def propagation(name):
        return FreeSpacePropagation(
            params["delta_z"],
            params["wavelength"],
            params["delta_rho"],
            n_points,
            name=name,
        )

    layers = [
        keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype=tf.float32, name="MNIST_Input"),
        Embedding(padding, name="Embedding"),
        propagation("Propagation_1"),
    ]
    for layer_number in range(1, num_masks + 1):
        layers.extend(
            [
                PhaseMask(
                    n_points,
                    params["mask_pixels"],
                    params["mask_grid_samples"],
                    name=f"Phase_Mask_{layer_number}",
                ),
                propagation(f"Propagation_{layer_number + 1}"),
            ]
        )
    layers.append(ToDetector(detector, name="Detector"))
    return keras.Sequential(layers, name=f"PNN_PhaseIII_{num_masks}L")


def make_optical_observables(base_model, detector, delta_rho):
    """Model x -> (q, P_plane) that reuses the layer instances (and theta) of base_model."""
    # `base_model.input` is avoided: it can fail for Sequential with Keras 3 / TF 2.21.
    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE), dtype="float32", name="Focus_MNIST_Input")
    field_ = inputs
    for layer in base_model.layers:
        if layer.name == "Detector":
            break
        field_ = layer(field_)
    else:
        raise ValueError("Expected a final layer named 'Detector'.")

    q, p_plane = RawOpticalReadout(detector, delta_rho, name="Raw_Detector_Powers")(field_)
    return keras.Model(inputs, [q, p_plane], name="PNN_Optical_Observables")


# -----------------------------------------------------------------------------
# Training objectives
# -----------------------------------------------------------------------------


class EfficiencyPNN(keras.Model):
    """Focus-loss trainer of Beta3: L = -log p_y + alpha * [-log(q_y / P_ref + eps)].

    History contains ``loss`` (total), ``accuracy``, ``cls_loss`` (CE term) and
    ``focus_loss`` (unweighted focus term), plus their ``val_`` versions.
    The phase layers are shared with the base Sequential, so its weights are the
    ones to save and reload.
    """

    def __init__(
        self,
        observables,
        delta_rho,
        alpha_focus=0.0,
        power_reference="input",
        eps_fraction=EPS_FRACTION,
        power_floor=POWER_FLOOR,
        **kwargs,
    ):
        kwargs.setdefault("name", "PNN_PhaseIII_Focus")
        super().__init__(**kwargs)
        if power_reference not in POWER_REFERENCES:
            raise ValueError(f"power_reference must be one of {POWER_REFERENCES}.")
        if alpha_focus < 0:
            raise ValueError("alpha_focus must be >= 0.")
        self.observables = observables
        self.alpha_focus = tf.constant(alpha_focus, tf.float32)
        self.power_reference = power_reference
        self.eps_fraction = tf.constant(eps_fraction, tf.float32)
        self.power_floor = tf.constant(power_floor, tf.float32)
        self.area = tf.constant(float(delta_rho) ** 2, tf.float32)

        self.loss_metric = keras.metrics.Mean(name="loss")
        self.acc_metric = keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        self.cls_metric = keras.metrics.Mean(name="cls_loss")
        self.focus_metric = keras.metrics.Mean(name="focus_loss")

    @property
    def metrics(self):
        return [self.loss_metric, self.acc_metric, self.cls_metric, self.focus_metric]

    def _input_power(self, images):
        # Embedding uses pixel value as amplitude with zero padding, so padding adds no power.
        return tf.reduce_sum(tf.square(tf.cast(images, tf.float32)), axis=(1, 2)) * self.area

    def _probabilities(self, q, p_input):
        safe_ref = tf.maximum(p_input, self.power_floor)
        eps_q = self.eps_fraction * safe_ref[:, None]
        return (q + eps_q) / (tf.reduce_sum(q, axis=1, keepdims=True) + 10.0 * eps_q)

    def call(self, images, training=False):
        q, _ = self.observables(images, training=training)
        return self._probabilities(q, self._input_power(images))

    def loss_terms(self, images, labels, training=False):
        """Return per-sample ``total``, ``cls`` and ``focus`` losses and ``probs``."""
        images = tf.cast(images, tf.float32)
        labels = tf.cast(tf.reshape(labels, (-1,)), tf.int32)
        q, p_plane = self.observables(images, training=training)
        p_input = self._input_power(images)

        q_correct = tf.gather(q, labels, axis=1, batch_dims=1)
        p_ref = p_input if self.power_reference == "input" else p_plane
        p_ref = tf.maximum(p_ref, self.power_floor)

        probs = self._probabilities(q, p_input)
        cls = keras.losses.sparse_categorical_crossentropy(labels, probs, from_logits=False)
        focus = -tf.math.log(q_correct / p_ref + self.eps_fraction)
        return {"total": cls + self.alpha_focus * focus, "cls": cls, "focus": focus, "probs": probs}

    def _update_metrics(self, labels, terms):
        self.loss_metric.update_state(terms["total"])
        self.acc_metric.update_state(labels, terms["probs"])
        self.cls_metric.update_state(terms["cls"])
        self.focus_metric.update_state(terms["focus"])
        return {metric.name: metric.result() for metric in self.metrics}

    def train_step(self, data):
        images, labels, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise NotImplementedError("Only unweighted image batches are supported.")
        with tf.GradientTape() as tape:
            terms = self.loss_terms(images, labels, training=True)
            batch_loss = tf.reduce_mean(terms["total"])
        variables = self.observables.trainable_variables
        gradients = tape.gradient(batch_loss, variables)
        if not variables or any(gradient is None for gradient in gradients):
            raise RuntimeError("A phase-mask gradient is disconnected.")
        self.optimizer.apply_gradients(zip(gradients, variables))
        return self._update_metrics(labels, terms)

    def test_step(self, data):
        images, labels, sample_weight = keras.utils.unpack_x_y_sample_weight(data)
        if sample_weight is not None:
            raise NotImplementedError("Only unweighted image batches are supported.")
        return self._update_metrics(labels, self.loss_terms(images, labels, training=False))


class SaveBestBaseWeights(keras.callbacks.Callback):
    """Save the base Sequential weights at the best val_accuracy (works for both loss modes)."""

    def __init__(self, base_model, path, monitor="val_accuracy"):
        super().__init__()
        self.base_model = base_model
        self.path = Path(path)
        self.monitor = monitor
        self.best_value = -math.inf
        self.best_epoch = None

    def on_epoch_end(self, epoch, logs=None):
        value = float((logs or {}).get(self.monitor, float("nan")))
        if math.isfinite(value) and value > self.best_value:
            self.base_model.save_weights(self.path)
            self.best_value = value
            self.best_epoch = epoch + 1


class EpochTimer(keras.callbacks.Callback):
    """Record the wall-clock duration of every epoch (including validation)."""

    def __init__(self):
        super().__init__()
        self.epoch_seconds = []
        self._start = None

    def on_epoch_begin(self, epoch, logs=None):
        self._start = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        self.epoch_seconds.append(time.perf_counter() - self._start)


def build_trainer(
    base_model,
    detector,
    delta_rho,
    loss_mode="baseline",
    learning_rate=1e-3,
    alpha_focus=None,
    power_reference="input",
    eps_fraction=EPS_FRACTION,
    power_floor=POWER_FLOOR,
):
    """Return a compiled ``(trainer, observables)`` pair for the requested loss.

    ``baseline`` compiles the Sequential with sparse CE on max-normalized scores.
    ``focus`` wraps the shared layers in EfficiencyPNN.
    """
    if loss_mode not in LOSS_MODES:
        raise ValueError(f"loss_mode must be one of {LOSS_MODES}.")
    observables = make_optical_observables(base_model, detector, delta_rho)
    optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
    # XLA has no GPU kernel for the gradient of the nearest-neighbour resize in PhaseMask.
    if loss_mode == "baseline":
        base_model.compile(
            optimizer=optimizer,
            loss=keras.losses.SparseCategoricalCrossentropy(),
            metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
            jit_compile=False,
        )
        return base_model, observables

    if alpha_focus is None:
        raise ValueError("loss_mode='focus' requires alpha_focus.")
    trainer = EfficiencyPNN(observables, delta_rho, alpha_focus, power_reference, eps_fraction, power_floor)
    trainer.compile(optimizer=optimizer, jit_compile=False)
    return trainer, observables


def measure_gradient_balance(trainer, x_batch, y_batch):
    """Local ratio alpha*||grad focus|| / ||grad cls|| on one minibatch (target roughly 0.2-1)."""
    x_batch = tf.convert_to_tensor(x_batch, tf.float32)
    y_batch = tf.convert_to_tensor(y_batch, tf.int32)
    with tf.GradientTape(persistent=True) as tape:
        terms = trainer.loss_terms(x_batch, y_batch, training=False)
        cls_loss = tf.reduce_mean(terms["cls"])
        focus_loss = tf.reduce_mean(terms["focus"])

    variables = trainer.observables.trainable_variables
    g_cls = tape.gradient(cls_loss, variables)
    g_focus = tape.gradient(focus_loss, variables)
    del tape
    if any(g is None for g in g_cls + g_focus):
        raise RuntimeError("A phase variable is disconnected from the loss.")

    norm_cls = float(tf.linalg.global_norm(g_cls).numpy())
    norm_focus = float(tf.linalg.global_norm(g_focus).numpy())
    ratio = float(trainer.alpha_focus.numpy()) * norm_focus / max(norm_cls, 1e-12)
    return {"norm_cls": norm_cls, "norm_focus": norm_focus, "weighted_gradient_ratio": ratio}


# -----------------------------------------------------------------------------
# Optical observables for analysis
# -----------------------------------------------------------------------------


def collect_observables(observables, x_data, y_data, delta_rho, batch_size=8):
    """Collect aligned per-sample raw powers q, P_plane and P_input."""
    q_chunks, plane_chunks = [], []
    for start in range(0, len(x_data), batch_size):
        xb = tf.convert_to_tensor(x_data[start : start + batch_size], tf.float32)
        q_batch, plane_batch = observables(xb, training=False)
        q_chunks.append(q_batch.numpy())
        plane_chunks.append(plane_batch.numpy())
    q = np.concatenate(q_chunks, axis=0).astype(np.float64)
    p_plane = np.concatenate(plane_chunks).astype(np.float64)
    p_input = np.sum(np.square(x_data.astype(np.float64)), axis=(1, 2)) * float(delta_rho) ** 2
    labels = np.asarray(y_data, dtype=np.int64)
    if q.shape != (len(labels), NUM_CLASSES) or p_plane.shape != (len(labels),):
        raise ValueError("Optical readout does not match the sample count.")
    if not (np.all(np.isfinite(q)) and np.all(np.isfinite(p_plane)) and np.all(np.isfinite(p_input))):
        raise ValueError("Optical powers must be finite.")
    if np.any(q < 0) or np.any(p_plane < 0) or np.any(p_input < 0):
        raise ValueError("Optical powers must be nonnegative.")
    # float32 readout may differ by a few ulps between matrix and plane reductions.
    if np.any(q.sum(axis=1) > p_plane + 1e-5 * np.maximum(p_plane, 1e-12)):
        raise ValueError("Detector power exceeds plane power; check the masks and accounting.")
    return {
        "sample_index": np.arange(len(labels), dtype=np.int64),
        "true_label": labels,
        "predicted_label": np.argmax(q, axis=1).astype(np.int64),
        "q": q,
        "p_input": p_input,
        "p_plane": p_plane,
    }


def physical_ratio(numerator, denominator):
    """Elementwise ratio with NaN where the denominator is not positive."""
    numerator = np.asarray(numerator, dtype=np.float64)
    denominator = np.broadcast_to(np.asarray(denominator, dtype=np.float64), numerator.shape)
    result = np.full(numerator.shape, np.nan, dtype=np.float64)
    return np.divide(numerator, denominator, out=result, where=denominator > 0)


# -----------------------------------------------------------------------------
# Run configuration, artifacts and reconstruction
# -----------------------------------------------------------------------------


@dataclass
class RunConfig:
    """Complete, JSON-serializable specification of one training run."""

    group: str
    run_id: str
    data_mode: str = "full"
    loss_mode: str = "baseline"
    alpha_focus: float | None = None
    power_reference: str | None = None
    num_phase_layers: int = 2
    phase_pixel_lambda: float = 1.0
    mask_pixels: int | None = None
    epochs: int = 10
    batch_size: int = 8
    learning_rate: float = 1e-3
    seed: int = 42
    detector: dict = field(default_factory=standard_detector_spec)
    wavelength: float = 1.0
    grid_points: int = 500
    domain_size_lambda: float = 150.0
    propagation_distance_lambda: float = 30.0
    phase_mask_size_lambda: float = 60.0
    eps_fraction: float = EPS_FRACTION
    power_floor: float = POWER_FLOOR
    notes: str = ""
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self):
        if self.data_mode not in ("demo", "full"):
            raise ValueError("data_mode must be 'demo' or 'full'.")
        if self.loss_mode not in LOSS_MODES:
            raise ValueError(f"loss_mode must be one of {LOSS_MODES}.")
        if self.loss_mode == "focus":
            if self.alpha_focus is None or not math.isfinite(self.alpha_focus) or self.alpha_focus < 0:
                raise ValueError("focus runs need a finite alpha_focus >= 0.")
            if self.power_reference is None:
                self.power_reference = "input"
            if self.power_reference not in POWER_REFERENCES:
                raise ValueError(f"power_reference must be one of {POWER_REFERENCES}.")
        elif self.alpha_focus is not None or self.power_reference is not None:
            raise ValueError("alpha_focus and power_reference only apply to focus runs.")
        if self.epochs < 1 or self.batch_size < 1 or self.num_phase_layers < 1 or self.learning_rate <= 0:
            raise ValueError("epochs, batch_size, num_phase_layers and learning_rate must be positive.")
        if self.detector.get("kind") not in ("standard", "ring"):
            raise ValueError("detector['kind'] must be 'standard' or 'ring'.")

    @property
    def name(self):
        return f"{self.group}/{self.run_id}"

    @property
    def domain_size(self):
        return self.domain_size_lambda * self.wavelength

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown RunConfig keys: {sorted(unknown)}")
        return cls(**data)

    def optical_parameters(self):
        return optical_parameters(
            self.phase_pixel_lambda,
            self.grid_points,
            wavelength=self.wavelength,
            domain_size_lambda=self.domain_size_lambda,
            propagation_distance_lambda=self.propagation_distance_lambda,
            phase_mask_size_lambda=self.phase_mask_size_lambda,
            mask_pixels=self.mask_pixels,
        )


def build_model_from_config(config, detector=None):
    """Return ``(base_model, detector, params)`` for a RunConfig (weights untrained)."""
    params = config.optical_parameters()
    if detector is None:
        detector = build_detector(config.detector, config.grid_points, config.domain_size)
    model = build_pnn(
        detector,
        num_masks=config.num_phase_layers,
        phase_pixel_lambda=config.phase_pixel_lambda,
        n_points=config.grid_points,
        wavelength=config.wavelength,
        domain_size_lambda=config.domain_size_lambda,
        propagation_distance_lambda=config.propagation_distance_lambda,
        phase_mask_size_lambda=config.phase_mask_size_lambda,
        mask_pixels=config.mask_pixels,
    )
    return model, detector, params


def build_trainer_from_config(config, base_model, detector, params):
    """build_trainer() with the loss settings stored in a RunConfig."""
    return build_trainer(
        base_model,
        detector,
        params["delta_rho"],
        loss_mode=config.loss_mode,
        learning_rate=config.learning_rate,
        alpha_focus=config.alpha_focus,
        power_reference=config.power_reference or "input",
        eps_fraction=config.eps_fraction,
        power_floor=config.power_floor,
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def write_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_history(path, history):
    """Write one CSV row per epoch; ``history`` maps metric name -> list."""
    keys = list(history)
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", *keys])
        writer.writeheader()
        for epoch in range(len(history[keys[0]])):
            writer.writerow({"epoch": epoch + 1, **{key: history[key][epoch] for key in keys}})


def read_history(path):
    """Read history.csv into a dict of lists (``epoch`` as int, metrics as float)."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    return {key: [int(row[key]) if key == "epoch" else float(row[key]) for row in rows] for key in rows[0]}


@dataclass
class RunArtifacts:
    """Everything needed to analyse a trained run in a notebook."""

    run_dir: Path
    config: RunConfig
    derived: dict
    summary: dict
    history: dict
    detector: np.ndarray
    params: dict
    model: keras.Model
    observables: keras.Model
    trainer: keras.Model


def load_run(run_dir, weights=WEIGHTS_FILE):
    """Rebuild a trained run from its folder (config.json, detector_masks.npz, weights).

    ``trainer`` is the compiled object used for training (Sequential or EfficiencyPNN), so
    ``artifacts.trainer.evaluate(x_test, y_test)`` reports the training loss on any split.
    """
    run_dir = Path(run_dir)
    stored = read_json(run_dir / CONFIG_FILE)
    config = RunConfig.from_dict(stored["run"])
    detector = None
    if (run_dir / DETECTOR_FILE).is_file():
        with np.load(run_dir / DETECTOR_FILE, allow_pickle=False) as data:
            detector = data["detector"].astype(np.float32)
    model, detector, params = build_model_from_config(config, detector)
    model.load_weights(run_dir / weights)
    trainer, observables = build_trainer_from_config(config, model, detector, params)
    summary_path = run_dir / SUMMARY_FILE
    history_path = run_dir / HISTORY_FILE
    return RunArtifacts(
        run_dir=run_dir,
        config=config,
        derived=stored.get("derived", {}),
        summary=read_json(summary_path) if summary_path.is_file() else {},
        history=read_history(history_path) if history_path.is_file() else {},
        detector=detector,
        params=params,
        model=model,
        observables=observables,
        trainer=trainer,
    )
