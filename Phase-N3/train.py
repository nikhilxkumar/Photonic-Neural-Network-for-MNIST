"""Run the complete Phase III training campaign (four experiment groups) in one call.

Groups (epochs in full mode; demo mode uses DEMO_EPOCHS for every run):
  01_pixel-size_x_layers  baseline, standard detector, px in {1, 2} x L in {1..4}, 10 epochs
  02_mask-pixels_sweep    baseline, standard detector, L=2, M in {10..200}, 8 epochs
  03_focus-alpha_sweep    focus (input reference), standard detector, L=3, px=1, alpha sweep, 8 epochs
  04_ring-detector        ring detector, L=3, px=1, baseline and focus alpha=0.20, 10 epochs

Every run is trained in its own child process to release TensorFlow/GPU memory.
Completed runs with an identical configuration are skipped, so the campaign can be
resumed by re-running the same command. Test data is never used here; evaluate it
in notebooks via ``pnn.load_run(run_dir)``.
"""

import argparse
import csv
import json
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import pnn

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOTS = {"full": ROOT / "experiments", "demo": ROOT / "demo_experiments"}
DEMO_EPOCHS = 4

# Group 01
PIXEL_SIZES = (1.0, 2.0)
MASK_COUNTS = (1, 2, 3, 4)
# Group 02
M_VALUES = (10, 20, 30, 40, 50, 60, 80, 100, 150, 200)
M_SWEEP_LAYERS = 2
# Group 03
ALPHA_FOCUS_VALUES = (0.00, 0.01, 0.05, 0.10, 0.20, 0.50, 0.80, 1.00, 2.00, 4.00)
FOCUS_SWEEP_LAYERS = 3
FOCUS_SWEEP_PIXEL = 1.0
POWER_REFERENCE = "input"
# Group 04
RING_LAYERS = 3
RING_PIXEL = 1.0
RING_ALPHA_FOCUS = 0.20


@dataclass
class Group:
    number: int
    dirname: str
    title: str
    full_epochs: int
    sweep: dict
    fixed: dict
    notes: str = ""
    runs: list = field(default_factory=list)


def number_tag(value):
    """1.0 -> '1', 0.5 -> '0p5'."""
    return f"{value:g}".replace(".", "p")


def alpha_tag(alpha):
    """0.05 -> 'a0p05'."""
    return "a" + f"{alpha:.2f}".replace(".", "p")


def plan_campaign(data_mode):
    """Return the deterministic list of groups and their RunConfigs."""

    def epochs(full_epochs):
        return DEMO_EPOCHS if data_mode == "demo" else full_epochs

    standard = pnn.standard_detector_spec()
    ring = pnn.ring_detector_spec()
    groups = []

    g = Group(
        1,
        "01_pixel-size_x_layers",
        "Phase-pixel size and number of phase layers (Essentials)",
        10,
        sweep={"phase_pixel_lambda": list(PIXEL_SIZES), "num_phase_layers": list(MASK_COUNTS)},
        fixed={"loss_mode": "baseline", "detector": standard},
    )
    for px in PIXEL_SIZES:
        for layers in MASK_COUNTS:
            g.runs.append(
                pnn.RunConfig(
                    group=g.dirname,
                    run_id=f"px{number_tag(px)}_L{layers}",
                    data_mode=data_mode,
                    num_phase_layers=layers,
                    phase_pixel_lambda=px,
                    epochs=epochs(g.full_epochs),
                    detector=standard,
                )
            )
    groups.append(g)

    g = Group(
        2,
        "02_mask-pixels_sweep",
        "Number of trainable phase pixels M per mask (fixed 60-lambda mask)",
        8,
        sweep={"mask_pixels": list(M_VALUES)},
        fixed={"loss_mode": "baseline", "detector": standard, "num_phase_layers": M_SWEEP_LAYERS},
        notes="phase_pixel_lambda = 60 / M. M > 200 is impossible (200 grid samples per mask side); "
        "M not dividing 200 gives non-uniform nearest-neighbour pixel widths.",
    )
    for m in M_VALUES:
        g.runs.append(
            pnn.RunConfig(
                group=g.dirname,
                run_id=f"M{m:03d}",
                data_mode=data_mode,
                num_phase_layers=M_SWEEP_LAYERS,
                phase_pixel_lambda=60.0 / m,
                mask_pixels=m,
                epochs=epochs(g.full_epochs),
                detector=standard,
            )
        )
    groups.append(g)

    g = Group(
        3,
        "03_focus-alpha_sweep",
        "Focus-loss weight alpha",
        8,
        sweep={"alpha_focus": list(ALPHA_FOCUS_VALUES)},
        fixed={
            "loss_mode": "focus",
            "power_reference": POWER_REFERENCE,
            "detector": standard,
            "num_phase_layers": FOCUS_SWEEP_LAYERS,
            "phase_pixel_lambda": FOCUS_SWEEP_PIXEL,
        },
        notes="alpha = 0 is the explicit-CE control of the focus route, not the baseline route.",
    )
    for alpha in ALPHA_FOCUS_VALUES:
        g.runs.append(
            pnn.RunConfig(
                group=g.dirname,
                run_id=alpha_tag(alpha),
                data_mode=data_mode,
                loss_mode="focus",
                alpha_focus=alpha,
                power_reference=POWER_REFERENCE,
                num_phase_layers=FOCUS_SWEEP_LAYERS,
                phase_pixel_lambda=FOCUS_SWEEP_PIXEL,
                epochs=epochs(g.full_epochs),
                detector=standard,
            )
        )
    groups.append(g)

    g = Group(
        4,
        "04_ring-detector",
        "Ring detector: baseline vs focus",
        10,
        sweep={"loss_mode": ["baseline", "focus"]},
        fixed={"detector": ring, "num_phase_layers": RING_LAYERS, "phase_pixel_lambda": RING_PIXEL},
        notes="baseline is directly comparable to 01/px1_L3 (same epochs). In full mode focus_a0p20 uses "
        "10 epochs while 03/a0p20 uses 8: account for the epoch difference when comparing detectors.",
    )
    g.runs.append(
        pnn.RunConfig(
            group=g.dirname,
            run_id="baseline",
            data_mode=data_mode,
            num_phase_layers=RING_LAYERS,
            phase_pixel_lambda=RING_PIXEL,
            epochs=epochs(g.full_epochs),
            detector=ring,
            notes="Compare with 01_pixel-size_x_layers/px1_L3 (standard detector).",
        )
    )
    g.runs.append(
        pnn.RunConfig(
            group=g.dirname,
            run_id=f"focus_{alpha_tag(RING_ALPHA_FOCUS)}",
            data_mode=data_mode,
            loss_mode="focus",
            alpha_focus=RING_ALPHA_FOCUS,
            power_reference=POWER_REFERENCE,
            num_phase_layers=RING_LAYERS,
            phase_pixel_lambda=RING_PIXEL,
            epochs=epochs(g.full_epochs),
            detector=ring,
            notes=f"Compare with 03_focus-alpha_sweep/{alpha_tag(RING_ALPHA_FOCUS)} "
            "(standard detector; 8 vs 10 epochs in full mode).",
        )
    )
    groups.append(g)
    return groups


# -----------------------------------------------------------------------------
# Command line
# -----------------------------------------------------------------------------


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--data-mode",
        choices=("demo", "full"),
        required=True,
        help=f"Global data mode. demo: small stratified subsets and {DEMO_EPOCHS} epochs for every run.",
    )
    parser.add_argument("--groups", type=int, nargs="+", choices=(1, 2, 3, 4), help="Run only these groups.")
    parser.add_argument(
        "--only",
        nargs="+",
        metavar="GROUP/RUN",
        help="Run only these runs, e.g. 03_focus-alpha_sweep/a0p20 (see --dry-run for names).",
    )
    parser.add_argument("--output-root", type=Path, help="Defaults to experiments/ (full) or demo_experiments/.")
    parser.add_argument(
        "--overwrite-incomplete",
        action="store_true",
        help="Move incomplete/failed run folders to <output-root>/_failed/ and retrain them.",
    )
    parser.add_argument("--fail-fast", action="store_true", help="Stop at the first failed run.")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan, status and commands; train nothing.")
    parser.add_argument("--quiet", action="store_true", help="No Keras progress bars.")
    parser.add_argument("--single-run", help=argparse.SUPPRESS)
    return parser.parse_args()


def select_runs(groups, args):
    runs = [(g, cfg) for g in groups for cfg in g.runs]
    if args.groups:
        runs = [(g, cfg) for g, cfg in runs if g.number in args.groups]
    if args.only:
        known = {cfg.name for _, cfg in runs}
        unknown = sorted(set(args.only) - known)
        if unknown:
            raise SystemExit(f"Unknown run(s) for the selected groups: {unknown}")
        runs = [(g, cfg) for g, cfg in runs if cfg.name in args.only]
    return runs


# -----------------------------------------------------------------------------
# Run state and bookkeeping (parent process)
# -----------------------------------------------------------------------------


def now_iso():
    return datetime.now().isoformat(timespec="seconds")


def run_state(run_dir, cfg):
    """'pending', 'completed', 'mismatch' (completed with another config) or 'incomplete'."""
    if not run_dir.exists() or not any(run_dir.iterdir()):
        return "pending"
    try:
        stored = pnn.read_json(run_dir / pnn.CONFIG_FILE)
        summary = pnn.read_json(run_dir / pnn.SUMMARY_FILE)
    except (OSError, json.JSONDecodeError, KeyError):
        return "incomplete"
    if summary.get("status") != "completed" or not (run_dir / pnn.WEIGHTS_FILE).is_file():
        return "incomplete"
    return "completed" if stored.get("run") == cfg.to_dict() else "mismatch"


def append_event(output_root, **event):
    output_root.mkdir(parents=True, exist_ok=True)
    with (output_root / "campaign_log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time": now_iso(), **event}) + "\n")


def write_campaign_files(output_root, data_mode, groups):
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "campaign.json"
    created = pnn.read_json(path).get("created_at") if path.is_file() else now_iso()
    pnn.write_json(
        path,
        {
            "data_mode": data_mode,
            "created_at": created,
            "updated_at": now_iso(),
            "epochs_policy": (
                {"all_runs": DEMO_EPOCHS} if data_mode == "demo" else {g.dirname: g.full_epochs for g in groups}
            ),
            "dataset": (
                {"train": pnn.DEMO_TRAIN_SIZE, "val": pnn.DEMO_VAL_SIZE, "test": pnn.DEMO_TEST_SIZE}
                if data_mode == "demo"
                else {
                    "train": 60000 - 10 * pnn.VALIDATION_PER_CLASS_FULL,
                    "val": 10 * pnn.VALIDATION_PER_CLASS_FULL,
                    "test": 10000,
                }
            ),
            "groups": [{"dir": g.dirname, "title": g.title, "runs": [c.run_id for c in g.runs]} for g in groups],
            "last_command": shlex.join([sys.executable, *sys.argv]),
        },
    )
    for g in groups:
        group_dir = output_root / g.dirname
        group_dir.mkdir(parents=True, exist_ok=True)
        pnn.write_json(
            group_dir / "group.json",
            {
                "group": g.dirname,
                "title": g.title,
                "data_mode": data_mode,
                "epochs": g.runs[0].epochs,
                "sweep": g.sweep,
                "fixed": g.fixed,
                "notes": g.notes,
                "runs": [c.to_dict() for c in g.runs],
            },
        )


SUMMARY_COLUMNS = (
    "group",
    "run_id",
    "status",
    "detector",
    "loss_mode",
    "alpha_focus",
    "power_reference",
    "num_phase_layers",
    "phase_pixel_lambda",
    "mask_pixels",
    "trainable_phase_parameters",
    "epochs",
    "epochs_completed",
    "best_epoch",
    "best_val_accuracy",
    "restored_val_accuracy",
    "optical_val_accuracy",
    "elapsed_seconds",
    "run_dir",
)


def summary_row(output_root, cfg):
    run_dir = output_root / cfg.group / cfg.run_id
    row = {
        "group": cfg.group,
        "run_id": cfg.run_id,
        "status": "pending",
        "detector": cfg.detector["kind"],
        "loss_mode": cfg.loss_mode,
        "alpha_focus": cfg.alpha_focus,
        "power_reference": cfg.power_reference,
        "num_phase_layers": cfg.num_phase_layers,
        "phase_pixel_lambda": cfg.phase_pixel_lambda,
        "epochs": cfg.epochs,
        "run_dir": str(run_dir.relative_to(output_root)),
    }
    if (run_dir / pnn.CONFIG_FILE).is_file():
        derived = pnn.read_json(run_dir / pnn.CONFIG_FILE).get("derived", {})
        row["mask_pixels"] = derived.get("mask_pixels")
        row["trainable_phase_parameters"] = derived.get("trainable_phase_parameters")
    if (run_dir / pnn.SUMMARY_FILE).is_file():
        summary = pnn.read_json(run_dir / pnn.SUMMARY_FILE)
        row["status"] = summary.get("status", "unknown")
        for key in (
            "epochs_completed",
            "best_epoch",
            "best_val_accuracy",
            "restored_val_accuracy",
            "optical_val_accuracy",
            "elapsed_seconds",
        ):
            row[key] = summary.get(key)
    return row


def write_summaries(output_root, groups):
    """Write <group>/summary.csv and campaign_index.csv from the run folders on disk."""
    all_rows = []
    for g in groups:
        rows = [summary_row(output_root, cfg) for cfg in g.runs]
        all_rows.extend(rows)
        group_dir = output_root / g.dirname
        if group_dir.is_dir():
            _write_csv(group_dir / "summary.csv", rows)
    _write_csv(output_root / "campaign_index.csv", all_rows)


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in SUMMARY_COLUMNS})


def child_command(cfg, args, output_root):
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--data-mode",
        args.data_mode,
        "--output-root",
        str(output_root),
        "--single-run",
        cfg.name,
    ]
    if args.quiet:
        command.append("--quiet")
    return command


# -----------------------------------------------------------------------------
# Training of one run (child process)
# -----------------------------------------------------------------------------


class RunLogger:
    """Print and append messages to <run_dir>/train.log."""

    def __init__(self, path):
        self.path = path

    def __call__(self, message):
        print(message, flush=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(f"[{now_iso()}] {message}\n")


def environment_info():
    import numpy as np
    import tensorflow as tf
    from tensorflow import keras

    return {
        "python": platform.python_version(),
        "tensorflow": tf.__version__,
        "keras": keras.__version__,
        "numpy": np.__version__,
        "host": socket.gethostname(),
        "gpus": [gpu.name for gpu in tf.config.list_physical_devices("GPU")],
        "pnn_py_sha256": pnn.sha256_file(Path(pnn.__file__)),
        "numerics_version": pnn.NUMERICS_VERSION,
    }


def derived_info(cfg, detector, params, splits):
    info = {
        "mask_pixels": params["mask_pixels"],
        "mask_grid_samples": params["mask_grid_samples"],
        "delta_rho": params["delta_rho"],
        "delta_z": params["delta_z"],
        "domain_size": params["domain_size"],
        "effective_phase_pixel_lambda": cfg.phase_mask_size_lambda / params["mask_pixels"],
        "trainable_phase_parameters": cfg.num_phase_layers * params["mask_pixels"] ** 2,
        "detector": {
            **cfg.detector,
            "mask_sha256": pnn.array_sha256(detector),
            "active_samples_per_class": [int(v) for v in detector.sum(axis=(1, 2))],
        },
        "dataset_sizes": {name: int(len(values)) for name, values in splits.items()},
    }
    if cfg.detector["kind"] == "standard":
        path = pnn.resolve_project_path(cfg.detector["path"])
        info["detector"]["resolved_path"] = str(path)
        info["detector"]["file_sha256"] = pnn.sha256_file(path)
        info["detector"]["region_side"] = pnn.standard_detector_region_side(cfg.grid_points, cfg.domain_size)
    return info


def train_single_run(cfg, run_dir, quiet):
    import gc

    import numpy as np
    from tensorflow import keras

    run_dir.mkdir(parents=True, exist_ok=True)
    if any(run_dir.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {run_dir}")
    log = RunLogger(run_dir / pnn.LOG_FILE)
    started_at = now_iso()
    log(
        f"=== {cfg.name} | data_mode={cfg.data_mode} | loss={cfg.loss_mode} "
        f"| alpha={cfg.alpha_focus} | detector={cfg.detector['kind']} | L={cfg.num_phase_layers} "
        f"| px={cfg.phase_pixel_lambda:g} | M={cfg.optical_parameters()['mask_pixels']} | epochs={cfg.epochs}"
    )

    keras.backend.clear_session()
    pnn.set_seeds(cfg.seed)
    model, detector, params = pnn.build_model_from_config(cfg)
    x_train, y_train, x_val, y_val, x_test, _ = pnn.load_mnist_splits(cfg.data_mode, cfg.seed)
    splits = {"train": y_train, "val": y_val, "test": x_test}

    pnn.write_json(
        run_dir / pnn.CONFIG_FILE,
        {
            "schema_version": pnn.CONFIG_SCHEMA_VERSION,
            "run": cfg.to_dict(),
            "derived": derived_info(cfg, detector, params, splits),
            "environment": environment_info(),
        },
    )
    np.savez_compressed(run_dir / pnn.DETECTOR_FILE, detector=detector)
    del x_test

    trainer, observables = pnn.build_trainer_from_config(cfg, model, detector, params)
    gradient_balance = None
    if cfg.loss_mode == "focus":
        gradient_balance = pnn.measure_gradient_balance(trainer, x_train[: cfg.batch_size], y_train[: cfg.batch_size])
        log(f"Initial gradient balance: {gradient_balance}")

    weights_path = run_dir / pnn.WEIGHTS_FILE
    best = pnn.SaveBestBaseWeights(model, weights_path)
    timer = pnn.EpochTimer()
    epoch_logger = keras.callbacks.LambdaCallback(
        on_epoch_end=lambda epoch, logs: log(
            f"epoch {epoch + 1}/{cfg.epochs} " + " ".join(f"{k}={float(v):.6f}" for k, v in (logs or {}).items())
        )
    )

    start = time.perf_counter()
    history = trainer.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        batch_size=cfg.batch_size,
        epochs=cfg.epochs,
        shuffle=True,
        callbacks=[best, timer, epoch_logger, keras.callbacks.TerminateOnNaN()],
        verbose=0 if quiet else 1,
    ).history
    elapsed_seconds = time.perf_counter() - start
    history = {key: [float(v) for v in values] for key, values in history.items()}
    history["epoch_seconds"] = timer.epoch_seconds[: len(next(iter(history.values())))]
    pnn.write_history(run_dir / pnn.HISTORY_FILE, history)
    if best.best_epoch is None or not weights_path.is_file():
        raise RuntimeError("No finite validation accuracy was recorded; no best weights saved.")

    model.load_weights(weights_path)
    restored = trainer.evaluate(x_val, y_val, batch_size=cfg.batch_size, return_dict=True, verbose=0)
    val_obs = pnn.collect_observables(observables, x_val, y_val, params["delta_rho"], cfg.batch_size)
    np.savez_compressed(run_dir / pnn.VAL_PREDICTIONS_FILE, **val_obs)
    optical_accuracy = float(np.mean(val_obs["predicted_label"] == val_obs["true_label"]))
    if abs(optical_accuracy - float(restored["accuracy"])) > 1e-6:
        log(f"WARNING: optical accuracy {optical_accuracy:.6f} != evaluated accuracy {restored['accuracy']:.6f}")

    b = best.best_epoch - 1
    summary = {
        "status": "completed",
        "started_at": started_at,
        "finished_at": now_iso(),
        "epochs_completed": len(history["loss"]),
        "terminated_early": len(history["loss"]) < cfg.epochs,
        "best_epoch": best.best_epoch,
        "best_val_accuracy": best.best_value,
        "train_accuracy_at_best_epoch": history["accuracy"][b],
        "val_loss_at_best_epoch": history["val_loss"][b],
        "restored_val_metrics": {key: float(value) for key, value in restored.items()},
        "restored_val_accuracy": float(restored["accuracy"]),
        "restored_val_loss": float(restored["loss"]),
        "optical_val_accuracy": optical_accuracy,
        "initial_gradient_balance": gradient_balance,
        "elapsed_seconds": elapsed_seconds,
        "checkpoint": pnn.WEIGHTS_FILE,
        "checkpoint_monitor": "val_accuracy (max)",
    }
    pnn.write_json(run_dir / pnn.SUMMARY_FILE, summary)
    log(
        f"Completed {cfg.name} | best epoch {best.best_epoch} | val_accuracy={best.best_value:.4f} "
        f"| {elapsed_seconds / 60:.1f} min"
    )
    del x_train, y_train, x_val, y_val, trainer, observables, model
    gc.collect()


def child_main(args, groups, output_root):
    cfg = next((c for g in groups for c in g.runs if c.name == args.single_run), None)
    if cfg is None:
        raise SystemExit(f"Unknown run: {args.single_run}")
    run_dir = output_root / cfg.group / cfg.run_id
    try:
        train_single_run(cfg, run_dir, args.quiet)
    except BaseException as error:
        run_dir.mkdir(parents=True, exist_ok=True)
        pnn.write_json(
            run_dir / pnn.SUMMARY_FILE,
            {"status": "failed", "finished_at": now_iso(), "error": repr(error), "traceback": traceback.format_exc()},
        )
        raise


# -----------------------------------------------------------------------------
# Orchestration (parent process)
# -----------------------------------------------------------------------------


def main():
    args = parse_args()
    output_root = (args.output_root or OUTPUT_ROOTS[args.data_mode]).resolve()
    groups = plan_campaign(args.data_mode)

    if args.single_run:
        child_main(args, groups, output_root)
        return

    runs = select_runs(groups, args)
    print(f"Campaign: data_mode={args.data_mode} | output={output_root} | {len(runs)} run(s) selected", flush=True)

    if args.dry_run:
        for index, (_, cfg) in enumerate(runs, start=1):
            state = run_state(output_root / cfg.group / cfg.run_id, cfg)
            extra = f" alpha={cfg.alpha_focus}" if cfg.loss_mode == "focus" else ""
            print(
                f"[{index:02d}/{len(runs)}] {cfg.name:42s} {state:10s} {cfg.detector['kind']:8s} "
                f"{cfg.loss_mode:8s} L={cfg.num_phase_layers} px={cfg.phase_pixel_lambda:g} "
                f"M={cfg.optical_parameters()['mask_pixels']} E={cfg.epochs}{extra}"
            )
            print("    " + shlex.join(child_command(cfg, args, output_root)))
        return

    write_campaign_files(output_root, args.data_mode, groups)
    append_event(output_root, event="campaign_start", command=shlex.join(sys.argv), selected=len(runs))
    counts = {"trained": 0, "skipped": 0, "failed": 0}
    failures = []

    for index, (_, cfg) in enumerate(runs, start=1):
        run_dir = output_root / cfg.group / cfg.run_id
        state = run_state(run_dir, cfg)
        print(f"\n[{index:02d}/{len(runs)}] {cfg.name} ({state})", flush=True)

        if state == "completed":
            print("  skipped: matching completed run", flush=True)
            counts["skipped"] += 1
            continue
        reason = None
        if state == "mismatch":
            reason = "completed with a different configuration; delete or move the folder to retrain"
        elif state == "incomplete":
            if args.overwrite_incomplete:
                target = output_root / "_failed" / f"{cfg.group}__{cfg.run_id}__{datetime.now():%Y%m%d-%H%M%S}"
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(run_dir), target)
                print(f"  moved incomplete run to {target}", flush=True)
            else:
                reason = "incomplete folder exists; use --overwrite-incomplete to retrain it"

        if reason is None:
            append_event(output_root, event="run_start", run=cfg.name)
            start = time.perf_counter()
            result = subprocess.run(child_command(cfg, args, output_root), cwd=ROOT)
            elapsed = time.perf_counter() - start
            if result.returncode == 0:
                counts["trained"] += 1
                append_event(output_root, event="run_done", run=cfg.name, seconds=round(elapsed, 1))
            else:
                reason = f"child process exited with code {result.returncode}"

        if reason is not None:
            counts["failed"] += 1
            failures.append((cfg.name, reason))
            append_event(output_root, event="run_failed", run=cfg.name, reason=reason)
            print(f"  FAILED: {reason}", flush=True)
            if args.fail_fast:
                break
        write_summaries(output_root, groups)

    write_summaries(output_root, groups)
    append_event(output_root, event="campaign_end", **counts)
    print(f"\nCampaign finished: {counts['trained']} trained, {counts['skipped']} skipped, {counts['failed']} failed.")
    print(f"Index: {output_root / 'campaign_index.csv'}")
    for name, reason in failures:
        print(f"  FAILED {name}: {reason}")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
