"""Field-level, single-sample diagnostics for the Phase III PNN optical pipeline.

A snapshot records the *actual* outputs of Embedding, each Propagation and each PhaseMask
of a trained checkpoint for one MNIST Test image, in model order. Capturing it needs
TensorFlow, so `load_or_capture` runs the capture in a separate Python process (this CLI)
and the caller only reads the cached NumPy snapshot; GPU memory is released when the
process ends. Intermediate propagation distances are computed with a NumPy FFT-DI
propagator, always from the source plane of a segment, and checked against the trained
endpoint. Optical powers are relative, not calibrated watts.

Capture one snapshot from the project root:
    python -m analysis.lib.pipeline_fields --run experiments/03_focus-alpha_sweep/a0p20 --sample 0
"""

from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import analysis_common as ac
from . import optical_metrics as om

DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "outputs" / "pipeline_cache"
SCHEMA = 1


@dataclass(frozen=True)
class FieldStage:
    name: str
    kind: str  # embedding, propagation, phase_mask
    z_lambda: float
    field: np.ndarray  # complex (N, N)
    power: float

    @property
    def intensity(self) -> np.ndarray:
        return np.abs(self.field) ** 2


@dataclass(frozen=True)
class MaskState:
    name: str
    index: int
    theta: np.ndarray  # learned M x M phase parameters in [0,1]
    phi: np.ndarray  # effective phase applied to the full grid [radians]


@dataclass(frozen=True)
class PropagationSegment:
    number: int
    source_name: str
    target_name: str
    z_start_lambda: float
    z_end_lambda: float


@dataclass(frozen=True)
class PipelineSnapshot:
    run_dir: str
    sample_index: int
    true_label: int
    image: np.ndarray  # (28,28), normalized MNIST amplitudes
    stages: tuple[FieldStage, ...]
    masks: tuple[MaskState, ...]
    detector: np.ndarray  # (10,N,N) binary masks
    delta_rho: float
    wavelength: float
    z_step_lambda: float
    mask_grid_samples: int
    q: np.ndarray  # (10,), integrated patch powers
    p_input: float
    p_plane: float
    checkpoint_sha256: str = ""
    config_sha256: str = ""

    @property
    def stage_map(self) -> dict[str, FieldStage]:
        return {s.name: s for s in self.stages}

    @property
    def num_masks(self) -> int:
        return len(self.masks)

    @property
    def predicted_label(self) -> int:
        return int(np.argmax(self.q))

    @property
    def correct(self) -> bool:
        return self.predicted_label == self.true_label

    @property
    def final_field(self) -> np.ndarray:
        return self.stage_map[f"Propagation_{self.num_masks + 1}"].field

    @property
    def fractions_captured(self) -> np.ndarray:
        q_total = float(np.sum(self.q))
        return self.q / q_total if q_total > 0 else np.full(10, np.nan)

    @property
    def segments(self) -> tuple[PropagationSegment, ...]:
        result = []
        for i in range(1, self.num_masks + 2):
            source = "Embedding" if i == 1 else f"Phase_Mask_{i - 1}"
            target = f"Propagation_{i}"
            result.append(
                PropagationSegment(
                    i,
                    source,
                    target,
                    self.stage_map[source].z_lambda,
                    self.stage_map[target].z_lambda,
                )
            )
        return tuple(result)

    @property
    def propagation_stages(self) -> tuple[FieldStage, ...]:
        """Embedded input followed by fields at the end of each propagation."""
        names = ["Embedding"] + [f"Propagation_{i}" for i in range(1, self.num_masks + 2)]
        return tuple(self.stage_map[name] for name in names)

    @property
    def observables(self) -> dict[str, np.ndarray]:
        return {
            "sample_index": np.array([self.sample_index], dtype=np.int64),
            "true_label": np.array([self.true_label], dtype=np.int64),
            "predicted_label": np.array([self.predicted_label], dtype=np.int64),
            "q": self.q[None, :].astype(np.float64),
            "p_input": np.array([self.p_input], dtype=np.float64),
            "p_plane": np.array([self.p_plane], dtype=np.float64),
        }

    @property
    def optical_fractions(self) -> dict[str, float]:
        return {key: float(value[0]) for key, value in om.compute_optical_metrics(self.observables).items()}


@dataclass(frozen=True)
class PropagationFrame:
    segment: int
    z_lambda: float
    fraction: float
    field: np.ndarray

    @property
    def intensity(self) -> np.ndarray:
        return np.abs(self.field) ** 2


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def power_of(field: np.ndarray, delta_rho: float) -> float:
    """Integrated sampled-window power for a complex optical field."""
    arr = np.asarray(field)
    if arr.ndim != 2 or not np.iscomplexobj(arr):
        raise ValueError("field must be a two-dimensional complex array.")
    return float(np.sum(np.abs(arr.astype(np.complex128)) ** 2) * delta_rho**2)


def _source_hashes(run: Path) -> tuple[str, str]:
    """Checkpoint and configuration fingerprints that make a cached snapshot valid."""
    return ac._hash_file(run / "best.weights.h5"), ac._hash_file(run / "config.json")


def validate_snapshot(snap: PipelineSnapshot, *, rtol: float = 2e-4) -> dict[str, float]:
    """Check stage order, phase-only masks, and final detector power accounting."""
    n = snap.detector.shape[1]
    if snap.detector.shape != (10, n, n) or n < 28:
        raise ValueError("detector must have shape (10, N, N), N >= 28.")
    if snap.image.shape != (28, 28) or np.any(~np.isfinite(snap.image)):
        raise ValueError("image must contain finite 28x28 amplitude values.")
    if (
        snap.num_masks < 1
        or snap.delta_rho <= 0
        or snap.wavelength <= 0
        or snap.z_step_lambda <= 0
        or not 1 <= snap.mask_grid_samples <= n
    ):
        raise ValueError("Invalid mask count or optical geometry.")
    if not np.all(np.isfinite(snap.detector)) or not np.all((snap.detector == 0) | (snap.detector == 1)):
        raise ValueError("detector masks must be binary and finite.")
    if np.any(np.sum(snap.detector, axis=0) > 1):
        raise ValueError("detector masks must not overlap.")
    expected = ["Embedding", "Propagation_1"]
    for i in range(1, snap.num_masks + 1):
        expected.extend([f"Phase_Mask_{i}", f"Propagation_{i + 1}"])
    if [s.name for s in snap.stages] != expected:
        raise ValueError("Pipeline stages must match the pnn.py layer ordering.")
    stage_map = snap.stage_map
    for s in snap.stages:
        if s.field.shape != (n, n) or not np.iscomplexobj(s.field):
            raise ValueError(f"Stage {s.name} must contain a complex ({n}, {n}) field.")
        if not np.all(np.isfinite(s.field)) or not np.isfinite(s.power):
            raise ValueError(f"Nonfinite field or power at {s.name}.")
        if not np.isclose(s.power, power_of(s.field, snap.delta_rho), atol=1e-8, rtol=rtol):
            raise ValueError(f"Stored optical power does not match {s.name}.")
    if not np.isclose(stage_map["Embedding"].z_lambda, 0.0):
        raise ValueError("Embedded input must be located at z = 0.")
    max_phase_intensity_error = 0.0
    max_phase_factor_error = 0.0
    for i, mask in enumerate(snap.masks, 1):
        if mask.name != f"Phase_Mask_{i}" or mask.index != i:
            raise ValueError("Mask order/metadata is inconsistent.")
        if mask.phi.shape != (n, n) or mask.theta.ndim != 2:
            raise ValueError("Mask arrays have invalid geometry.")
        if np.any(~np.isfinite(mask.phi)) or np.any(~np.isfinite(mask.theta)):
            raise ValueError("Mask arrays contain nonfinite values.")
        before = stage_map[f"Propagation_{i}"]
        after = stage_map[mask.name]
        if not np.isclose(after.z_lambda, before.z_lambda, atol=1e-8):
            raise ValueError("A zero-thickness phase mask must not advance z.")
        expected_field = before.field * np.exp(1j * mask.phi)
        scale = max(float(np.max(np.abs(before.field))), 1e-20)
        max_phase_factor_error = max(
            max_phase_factor_error, float(np.max(np.abs(expected_field - after.field))) / scale
        )
        max_phase_intensity_error = max(
            max_phase_intensity_error,
            float(np.max(np.abs(before.field) ** 2 - np.abs(after.field) ** 2))
            / max(float(np.max(np.abs(before.field) ** 2)), 1e-20),
        )
        if max_phase_factor_error > rtol or max_phase_intensity_error > rtol:
            raise ValueError("Phase masks must preserve local intensity and apply exp(i phi).")
    for seg in snap.segments:
        if not np.isclose(seg.z_end_lambda - seg.z_start_lambda, snap.z_step_lambda, atol=1e-5):
            raise ValueError("Propagation geometry differs from stored spacing.")
    final = snap.final_field
    expected_q = (
        np.sum(snap.detector.astype(np.float64) * np.abs(final.astype(np.complex128)) ** 2, axis=(1, 2))
        * snap.delta_rho**2
    )
    expected_plane = power_of(final, snap.delta_rho)
    expected_input = float(np.sum(snap.image.astype(np.float64) ** 2) * snap.delta_rho**2)
    if snap.q.shape != (10,) or not np.allclose(snap.q, expected_q, atol=1e-8, rtol=rtol):
        raise ValueError("Patch readout does not agree with the detector-plane field.")
    if not np.isclose(snap.p_plane, expected_plane, atol=1e-8, rtol=rtol):
        raise ValueError("Detector-plane power does not agree with the field.")
    if not np.isclose(snap.p_input, expected_input, atol=1e-8, rtol=rtol):
        raise ValueError("Input optical power does not agree with MNIST amplitudes.")
    om.validate_optical_observables(snap.observables)
    return {
        "maximum_relative_phase_factor_error": max_phase_factor_error,
        "maximum_relative_intensity_change_at_masks": max_phase_intensity_error,
        "total_captured_power": float(np.sum(snap.q)),
        "detector_plane_power": snap.p_plane,
        "input_power": snap.p_input,
    }


def _get_pnn():
    return ac._get_pnn()


def resolve_sample(run_dir: str | Path, sample: Any) -> int:
    """Test-split index for an index, 'first_error' or ('digit', d[, occurrence]).

    'first_error' reads the run's verified MNIST Test cache (see analysis_common), and
    digit selection reads the MNIST Test labels; neither imports TensorFlow.
    """
    run = Path(run_dir).expanduser().resolve()
    if isinstance(sample, (int, np.integer)) and not isinstance(sample, bool):
        if sample < 0:
            raise ValueError("A test-sample index must be nonnegative.")
        return int(sample)
    if sample == "first_error":
        observed = ac.load_cached_test_evaluation(run).observables
        errors = np.flatnonzero(observed["true_label"] != observed["predicted_label"])
        if not len(errors):
            raise ValueError(f"{run.name} has no misclassified test images.")
        return int(errors[0])
    if isinstance(sample, tuple) and len(sample) in (2, 3) and sample[0] == "digit":
        digit, occurrence = int(sample[1]), int(sample[2]) if len(sample) == 3 else 0
        if not 0 <= digit < 10 or occurrence < 0:
            raise ValueError("Use ('digit', 0-9) or ('digit', 0-9, occurrence >= 0).")
        if json.loads((run / "config.json").read_text())["run"]["data_mode"] != "full":
            raise ValueError("Digit selection needs a full-mode run; pass an explicit index instead.")
        choices = np.flatnonzero(ac.load_mnist_test_images()["labels"] == digit)
        if occurrence >= len(choices):
            raise IndexError(f"Only {len(choices)} test images of digit {digit}.")
        return int(choices[occurrence])
    raise ValueError("sample must be an index, 'first_error' or ('digit', d[, occurrence]).")


def choose_test_sample(pnn: Any, config: Any, sample_index: int) -> tuple[np.ndarray, int]:
    """Image and label at `sample_index` of the exact test split used by pnn.py."""
    *_, x_test, y_test = pnn.load_mnist_splits(config.data_mode, config.seed)
    if not 0 <= int(sample_index) < len(x_test):
        raise IndexError(f"sample index must be in [0, {len(x_test) - 1}].")
    return np.array(x_test[sample_index], dtype=np.float32, copy=True), int(y_test[sample_index])


def extract_from_artifacts(
    artifacts: Any, image: np.ndarray, true_label: int, sample_index: int = 0, run_dir: str | Path | None = None
) -> PipelineSnapshot:
    """Capture actual Keras layer outputs in eager mode, with a single MNIST image.

    This intentionally calls the *loaded layers themselves* in their original
    order, not a reconstructed approximation. Raw readout is cross-checked with
    pnn.py's optical observables and the Sequential detector scores.
    """
    image = np.asarray(image, dtype=np.float32)
    if image.shape != (28, 28) or not np.all(np.isfinite(image)):
        raise ValueError("Expected a finite (28, 28) normalized MNIST amplitude image.")
    if not 0 <= int(true_label) < 10:
        raise ValueError("true_label must be an MNIST digit.")
    params = artifacts.params
    drho = float(params["delta_rho"])
    dz = float(params["delta_z"])
    wavelength = float(params["wavelength"])
    stage_data: list[FieldStage] = []
    mask_data: list[MaskState] = []
    current = image[None, :, :]
    z_lambda = 0.0
    for layer in artifacts.model.layers:
        name = layer.name
        if name == "Detector":
            break
        current = layer(current)
        arr = _array(current)
        if arr.ndim != 3 or arr.shape[0] != 1:
            raise ValueError(f"Unexpected output shape at {name}: {arr.shape}")
        field = np.array(arr[0], dtype=np.complex64, copy=True)
        if re.fullmatch(r"Propagation_\d+", name):
            kind = "propagation"
            z_lambda += dz / wavelength
        elif re.fullmatch(r"Phase_Mask_\d+", name):
            kind = "phase_mask"
            number = int(name.split("_")[-1])
            mask_data.append(
                MaskState(
                    name,
                    number,
                    np.array(_array(layer.theta), dtype=np.float32, copy=True),
                    np.array(_array(layer.phase_map()), dtype=np.float32, copy=True),
                )
            )
        elif name == "Embedding":
            kind = "embedding"
        else:
            raise ValueError(f"Unexpected model layer {name}; cannot map optical planes.")
        stage_data.append(FieldStage(name, kind, z_lambda, field, power_of(field, drho)))
    else:
        raise ValueError("No final named Detector layer found.")
    field_final = stage_data[-1].field
    detector = np.array(artifacts.detector, dtype=np.float32, copy=True)
    intensity = np.abs(field_final.astype(np.complex128)) ** 2
    q = np.sum(detector * intensity, axis=(1, 2)) * drho**2
    plane_power = power_of(field_final, drho)
    input_power = float(np.sum(image.astype(np.float64) ** 2) * drho**2)
    # Compare with both official outputs for scientific traceability.
    if getattr(artifacts, "observables", None) is not None:
        ref_q, ref_plane = artifacts.observables(image[None, :, :], training=False)
        if not np.allclose(q, _array(ref_q)[0], rtol=5e-4, atol=1e-7):
            raise ValueError("Extracted detector powers differ from RawOpticalReadout.")
        if not np.isclose(plane_power, float(_array(ref_plane)[0]), rtol=5e-4, atol=1e-7):
            raise ValueError("Extracted plane power differs from RawOpticalReadout.")
    if getattr(artifacts, "model", None) is not None:
        ref_scores = _array(artifacts.model(image[None, :, :], training=False))[0]
        max_q = float(np.max(q))
        scores = q / max_q if max_q > 0 else np.zeros_like(q)
        if not np.allclose(scores, ref_scores, rtol=5e-4, atol=1e-6):
            raise ValueError("Detector scores differ from pnn.ToDetector.")
    snap = PipelineSnapshot(
        str(Path(run_dir or artifacts.run_dir).resolve()),
        int(sample_index),
        int(true_label),
        image.copy(),
        tuple(stage_data),
        tuple(mask_data),
        detector,
        drho,
        wavelength,
        dz / wavelength,
        int(params["mask_grid_samples"]),
        q.astype(np.float64),
        input_power,
        plane_power,
    )
    validate_snapshot(snap)
    return snap


def snapshot_cache_path(run_dir: str | Path, sample_index: int, cache_root: str | Path = DEFAULT_CACHE) -> Path:
    run = Path(run_dir).resolve()
    return Path(cache_root) / run.parent.name / run.name / f"test_{sample_index:05d}.npz"


def save_snapshot(snap: PipelineSnapshot, path: str | Path) -> Path:
    """Save a deterministic, pickle-free snapshot including all complex planes."""
    validate_snapshot(snap)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "schema": SCHEMA,
        "run_dir": snap.run_dir,
        "sample_index": snap.sample_index,
        "true_label": snap.true_label,
        "delta_rho": snap.delta_rho,
        "wavelength": snap.wavelength,
        "z_step_lambda": snap.z_step_lambda,
        "mask_grid_samples": snap.mask_grid_samples,
        "p_input": snap.p_input,
        "p_plane": snap.p_plane,
        "checkpoint_sha256": snap.checkpoint_sha256,
        "config_sha256": snap.config_sha256,
        "stages": [{"name": s.name, "kind": s.kind, "z_lambda": s.z_lambda, "power": s.power} for s in snap.stages],
        "masks": [{"name": m.name, "index": m.index} for m in snap.masks],
    }
    data = {
        "metadata_json": np.array(json.dumps(meta, sort_keys=True)),
        "image": snap.image,
        "detector": snap.detector,
        "q": snap.q,
    }
    for stage in snap.stages:
        data[f"field__{stage.name}"] = stage.field
    for mask in snap.masks:
        data[f"theta__{mask.name}"] = mask.theta
        data[f"phi__{mask.name}"] = mask.phi
    tmp = path.with_name(path.name + ".tmp.npz")
    try:
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path


def load_snapshot(path: str | Path) -> PipelineSnapshot:
    """Load a cached snapshot without importing TensorFlow or pnn.py."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"].item()))
        if meta.get("schema") != SCHEMA:
            raise ValueError("Incompatible cached pipeline schema.")
        stages = tuple(
            FieldStage(
                s["name"], s["kind"], float(s["z_lambda"]), data[f"field__{s['name']}"].copy(), float(s["power"])
            )
            for s in meta["stages"]
        )
        masks = tuple(
            MaskState(m["name"], int(m["index"]), data[f"theta__{m['name']}"].copy(), data[f"phi__{m['name']}"].copy())
            for m in meta["masks"]
        )
        result = PipelineSnapshot(
            str(meta["run_dir"]),
            int(meta["sample_index"]),
            int(meta["true_label"]),
            data["image"].copy(),
            stages,
            masks,
            data["detector"].copy(),
            float(meta["delta_rho"]),
            float(meta["wavelength"]),
            float(meta["z_step_lambda"]),
            int(meta["mask_grid_samples"]),
            data["q"].copy(),
            float(meta["p_input"]),
            float(meta["p_plane"]),
            str(meta.get("checkpoint_sha256", "")),
            str(meta.get("config_sha256", "")),
        )
    validate_snapshot(result)
    return result


def _cached_snapshot(path: Path, run: Path, index: int) -> PipelineSnapshot | None:
    if not path.is_file():
        return None
    try:
        cached = load_snapshot(path)
    except (OSError, KeyError, ValueError, json.JSONDecodeError, IndexError):
        return None
    valid = (
        cached.sample_index == index
        and Path(cached.run_dir).resolve() == run
        and (cached.checkpoint_sha256, cached.config_sha256) == _source_hashes(run)
    )
    return cached if valid else None


def capture_snapshot(run_dir: str | Path, sample_index: int, *, cache_root: str | Path = DEFAULT_CACHE) -> Path:
    """Run the trained model on one test image in THIS process and cache all field planes."""
    run = Path(run_dir).expanduser().resolve()
    pnn = _get_pnn()
    artifacts = pnn.load_run(run)
    image, label = choose_test_sample(pnn, artifacts.config, sample_index)
    snap = extract_from_artifacts(artifacts, image, label, sample_index=sample_index, run_dir=run)
    checkpoint, config = _source_hashes(run)
    return save_snapshot(
        replace(snap, checkpoint_sha256=checkpoint, config_sha256=config),
        snapshot_cache_path(run, sample_index, cache_root),
    )


def load_or_capture(
    run_dir: str | Path,
    sample: Any = 0,
    *,
    cache_root: str | Path = DEFAULT_CACHE,
    recompute: bool = False,
    in_subprocess: bool = True,
) -> tuple[PipelineSnapshot, bool]:
    """Return (snapshot, from_cache); capture missing or stale snapshots.

    With in_subprocess=True (default) TensorFlow never enters the calling process.
    """
    run = Path(run_dir).expanduser().resolve()
    index = resolve_sample(run, sample)
    path = snapshot_cache_path(run, index, cache_root)
    cached = None if recompute else _cached_snapshot(path, run, index)
    if cached is not None:
        return cached, True
    if in_subprocess:
        command = [
            sys.executable,
            "-m",
            "analysis.lib.pipeline_fields",
            "--run",
            str(run),
            "--sample",
            str(index),
            "--cache-root",
            str(Path(cache_root).resolve()),
        ]
        result = subprocess.run(command, cwd=ac.PROJECT_ROOT, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(
                f"Field capture failed for {run.name}, sample {index} "
                f"(exit={result.returncode}).\n{result.stderr[-5000:]}"
            )
    else:
        capture_snapshot(run, index, cache_root=cache_root)
    snap = _cached_snapshot(path, run, index)
    if snap is None:
        raise RuntimeError(f"The captured snapshot is missing or invalid: {path}")
    return snap, False


def propagate_fft_di(field: np.ndarray, distance: float, wavelength: float, delta_rho: float) -> np.ndarray:
    """NumPy (complex128) FFT-DI free-space propagation; linear convolution on 2N-1 samples."""
    arr = np.asarray(field, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("field must be a square two-dimensional array.")
    n = arr.shape[0]
    size = 2 * n - 1
    padded = np.zeros((size, size), dtype=np.complex128)
    padded[:n, :n] = arr
    offsets = np.arange(-(n - 1), n) * delta_rho
    x_grid, y_grid = np.meshgrid(offsets, offsets, indexing="xy")
    wave_number = 2.0 * np.pi / wavelength
    radius = np.sqrt(x_grid**2 + y_grid**2 + distance**2)
    kernel = (
        -(1.0 / (2.0 * np.pi))
        * (distance / radius**2)
        * (1j * wave_number - 1.0 / radius)
        * np.exp(1j * wave_number * radius)
    )
    result = np.fft.ifft2(np.fft.fft2(padded) * np.fft.fft2(kernel)) * delta_rho**2
    return result[n - 1 : 2 * n - 1, n - 1 : 2 * n - 1]


def intermediate_frames(
    snap: PipelineSnapshot,
    segment_number: int,
    *,
    steps: int = 10,
    propagator: Callable[[np.ndarray, float, PipelineSnapshot], np.ndarray] | None = None,
    verify_endpoint: bool = True,
    endpoint_tolerance: float = 2e-3,
    max_bytes: int = 800_000_000,
) -> tuple[PropagationFrame, ...]:
    """Evaluate independent intermediate distances from one fixed source field.

    `steps` is the number of equal subintervals; returns steps+1 frames.
    Each intermediate field is propagated DIRECTLY from the original segment
    source, never from a cropped preceding intermediate field.
    Endpoints are compared with the trained model's exact stored endpoint.
    This is a diagnostic interpolation in propagation distance, not retraining.
    """
    if segment_number not in range(1, snap.num_masks + 2):
        raise ValueError("Invalid propagation segment number.")
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= 100:
        raise ValueError("steps must be an integer between 1 and 100.")
    if not math.isfinite(endpoint_tolerance) or endpoint_tolerance <= 0:
        raise ValueError("endpoint_tolerance must be positive.")
    seg = snap.segments[segment_number - 1]
    original = snap.stage_map[seg.source_name].field
    reference = snap.stage_map[seg.target_name].field
    if original.nbytes * (steps + 1) > max_bytes:
        raise MemoryError("Requested intermediate frames exceed max_bytes; reduce steps.")
    propagate = propagator or (lambda src, dz, sp: propagate_fft_di(src, dz, sp.wavelength, sp.delta_rho))
    result = [PropagationFrame(segment_number, seg.z_start_lambda, 0.0, np.array(original, copy=True))]
    for step in range(1, steps + 1):
        fraction = step / steps
        dz = (seg.z_end_lambda - seg.z_start_lambda) * snap.wavelength * fraction
        candidate = np.asarray(propagate(original, dz, snap))
        if candidate.shape != original.shape or not np.iscomplexobj(candidate):
            raise ValueError("Diagnostic propagator returned an invalid field shape/dtype.")
        if not np.all(np.isfinite(candidate)):
            raise ValueError("Diagnostic propagator returned nonfinite values.")
        if step == steps:
            if verify_endpoint:
                norm = max(float(np.linalg.norm(reference)), 1e-20)
                rel_error = float(np.linalg.norm(candidate - reference) / norm)
                if rel_error > endpoint_tolerance:
                    raise ValueError(
                        f"Diagnostic endpoint does not match trained propagation: "
                        f"relative L2 error {rel_error:.3g} > {endpoint_tolerance:.3g}."
                    )
            # Use the exact checkpoint output for the last animation frame.
            field = np.array(reference, copy=True)
        else:
            field = np.array(candidate, dtype=np.complex64, copy=True)
        result.append(
            PropagationFrame(segment_number, seg.z_start_lambda + fraction * snap.z_step_lambda, fraction, field)
        )
    return tuple(result)


def pipeline_frames(snap: PipelineSnapshot, steps: int, **options: Any) -> tuple[PropagationFrame, ...]:
    """Frames along the whole optical path: `steps` per propagation, in z order.

    The source frame of each later segment (the field right after a phase mask) is dropped:
    it has the same z and intensity as the preceding endpoint, only its phase differs.
    """
    frames: list[PropagationFrame] = []
    for number in range(1, len(snap.segments) + 1):
        segment = intermediate_frames(snap, number, steps=steps, **options)
        frames.extend(segment if number == 1 else segment[1:])
    return tuple(frames)


def detector_roi_slices(detector: np.ndarray, *, padding: int = 8) -> tuple[slice, slice]:
    """Bounding box of all active detector samples, with a fixed pixel margin."""
    arr = np.asarray(detector)
    if arr.ndim != 3 or not np.any(arr):
        raise ValueError("Nonempty detector mask stack required.")
    ys, xs = np.nonzero(np.any(arr > 0, axis=0))
    nrow, ncol = arr.shape[1:]
    return (
        slice(max(0, int(ys.min()) - padding), min(nrow, int(ys.max()) + padding + 1)),
        slice(max(0, int(xs.min()) - padding), min(ncol, int(xs.max()) + padding + 1)),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Capture and cache the optical field planes of one test image.")
    parser.add_argument("--run", type=Path, required=True, help="Run directory (config.json, best.weights.h5).")
    parser.add_argument("--sample", type=int, required=True, help="Index in the run's test split.")
    parser.add_argument("--cache-root", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    path = capture_snapshot(args.run, args.sample, cache_root=args.cache_root)
    print(f"Captured {args.run.resolve().name} sample {args.sample}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_CACHE",
    "FieldStage",
    "MaskState",
    "PropagationSegment",
    "PipelineSnapshot",
    "PropagationFrame",
    "power_of",
    "validate_snapshot",
    "resolve_sample",
    "choose_test_sample",
    "extract_from_artifacts",
    "snapshot_cache_path",
    "save_snapshot",
    "load_snapshot",
    "capture_snapshot",
    "load_or_capture",
    "propagate_fft_di",
    "intermediate_frames",
    "pipeline_frames",
    "detector_roi_slices",
]
