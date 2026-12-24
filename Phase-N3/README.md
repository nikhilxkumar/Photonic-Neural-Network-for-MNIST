# Photonic Neural Networks Project - Phase 3

**University:** Paderborn University (UPB)

### Team Members
- Ademir Ildefonso
- Aman Maria Blaze
- Nikhil Nikhil

### Instructors
- **Supervisor:** Dr. Dennis Scharwald and Sergei Krasikov
- **Professor:** Prof. Dr. Sina Saravi

---

```text
MNIST -> embedding -> propagation -> [phase mask -> propagation] x L -> detector
```

## Files

```text
Phase-N3/
  pnn.py                    # core: model, detectors, losses, optical observables, RunConfig, load_run()
  train.py                  # training script: the four experiment groups (30 runs)
  requirements.txt          # Python dependencies
  data/10_classes_standard.npy   # supplied standard ten-class detector
  experiments/              # training results (full mode)
  analysis/
    lib/                    # importable analysis modules (package `analysis.lib`)
    notebooks/
      01_architecture_analysis.ipynb    # group 01: layers x phase-pixel size
      02_resolution_analysis.ipynb      # group 02: phase-mask resolution
      03_focus_alpha_analysis.ipynb     # group 03: focus-loss weight alpha
      optical_pipeline_explorer.ipynb   # one test image through a trained run
    outputs/test_cache/     # cached MNIST Test inference
    outputs/pipeline_cache/ # fields captured by the explorer (~13 MB per image, regenerable)
```

## Installation

**Requirements:** Python 3.9 or newer (a version your TensorFlow release supports), pip, and internet access on
first use (Keras downloads MNIST to `~/.keras/datasets/mnist.npz`; copy that file there if offline). An NVIDIA
GPU is strongly recommended for training (~6 h for the full campaign on an RTX 4090); the analysis notebooks
also run on CPU, without TensorFlow, once the test cache exists.

Run from the project folder:

```bash
cd Phase-N3                          # to locate in the folder of the project
python3 -m venv .venv                # try "python -m venv .venv" if doens't work 
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python train.py --data-mode full --dry-run   # lists the 30 planned runs without training
```

`requirements.txt` only sets minimum versions. TensorFlow 2.16 or newer is required (Keras 3, needed by the
`.weights.h5` files). For GPU support on Linux with an NVIDIA driver: `python -m pip install "tensorflow[and-cuda]"`;
check it with `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`.

**Notebooks:** in VS Code select the `.venv` interpreter as the kernel; for JupyterLab run
`python -m pip install jupyterlab` and `jupyter lab`. Start the kernel in `Phase-N3/` or any subfolder; the
notebooks locate `pnn.py` automatically.

### Validated versions

- **Validated** on **Python 3.9 and newer**. The experiments and the analysis were produced and checked with:
  Debian GNU/Linux 12 (kernel 6.1) · Python 3.12.6 · TensorFlow 2.21.0 with Keras 3.15.1 · NumPy 2.5.3 ·
  pandas 3.0.6 · matplotlib 3.11.2 · h5py 3.14.0 · ipykernel 7.3.0 · ipywidgets 8.1.9 · Intel Core i9-14900K ·
  125 GB RAM · NVIDIA GeForce RTX 4090 (24 GB) with driver 595.80 (TensorFlow's bundled CUDA 12.5.1 and cuDNN 9).

### Troubleshooting

- *`ImportError` or an error when loading weights*: TensorFlow older than 2.16 (Keras 2); upgrade it.
- *GPU out of memory, or a second notebook is slow*: TensorFlow keeps the GPU memory until the Python process
  ends. Restart the kernel to free it.

## Training (`train.py`)

All runs use seed 42, batch 8, Adam lr 1e-3, N=500, D=150λ, Δz=30λ, a 60λ phase mask and, for the
focus loss, `power_reference = input`.

| Group (folder) | Sweep | Fixed | `full` epochs | Runs |
|---|---|---|---|---|
| `01_pixel-size_x_layers` | px ∈ {1, 2} × L ∈ {1, 2, 3, 4} | standard, baseline | 10 | 8 |
| `02_mask-pixels_sweep` | M ∈ {10, 20, 30, 40, 50, 60, 80, 100, 150, 200} | standard, baseline, L=2 | 8 | 10 |
| `03_focus-alpha_sweep` | α ∈ {0, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1, 2, 4} | standard, focus, L=3, px=1 | 8 | 10 |
| `04_ring-detector` | baseline, focus α=0.20 | ring, L=3, px=1 | 10 | 2 |

`--data-mode` applies to the whole campaign:

- `full`: 54,000 train / 5,000 validation / 10,000 test images and the epochs in the table. Output in
  `experiments/`.
- `demo`: stratified subsets of 1,000 / 1,000 / 2,000 images and 4 epochs for every run (~10 min). Output in
  `demo_experiments/`.

```bash
python train.py --data-mode demo --dry-run          # plan: name, status and command of every run
python train.py --data-mode demo                    # quick end-to-end check
nohup python train.py --data-mode full --quiet > campaign_full.log 2>&1 &   # full campaign, survives the terminal
python train.py --data-mode full --groups 1 4       # only groups 01 and 04
python train.py --data-mode full --only 03_focus-alpha_sweep/a0p20 04_ring-detector/focus_a0p20
```

To resume after an interruption, repeat the same command: completed runs with the same configuration are
skipped. An incomplete or failed run folder is reported as an error; `--overwrite-incomplete` moves it to
`_failed/` so it is retrained. Other options: `--fail-fast`, `--quiet` and `--output-root PATH`. If a run
fails, the others continue and the script exits with code 1 and the list of failures.

Note: `04_ring-detector/focus_a0p20` uses 10 epochs and `03_focus-alpha_sweep/a0p20` uses 8; keep this in
mind when comparing detectors. `04_ring-detector/baseline` is directly comparable with
`01_pixel-size_x_layers/px1_L3`.

### Output structure

```text
experiments/                      # demo_experiments/ for demo, same structure
  campaign.json                   # data_mode, epochs per group, dataset sizes, plan, last command
  campaign_index.csv              # one row per run (status and validation metrics)
  campaign_log.jsonl              # events: start/end/failure of every run
  _failed/                        # incomplete runs moved by --overwrite-incomplete
  <group>/group.json, summary.csv # sweep axes, fixed parameters, run configs; group summary
  <group>/<run>/                  # e.g. 03_focus-alpha_sweep/a0p20/
```

| File in each run folder | Content |
|---|---|
| `config.json` | full `RunConfig` (rebuilds the model), derived values, environment (versions, GPU, `pnn.py` hash) |
| `detector_masks.npz` | `(10, N, N)` detector masks used in training |
| `history.csv` | per epoch: loss, accuracy, validation metrics, `epoch_seconds`; for focus also `cls_loss` and `focus_loss` (`loss = cls_loss + α·focus_loss`) |
| `best.weights.h5` | weights of the base `Sequential` at the best `val_accuracy` |
| `summary.json` | status, best epoch, restored validation metrics, initial gradient balance (focus), timings |
| `predictions_val.npz` | per validation sample: `true_label`, `predicted_label`, `q`, `p_input`, `p_plane` |
| `train.log` | run log with one line per epoch |

The test set is **not** used during training; it is evaluated in the notebooks.

## Analysis (`analysis/`)

The notebooks read the completed runs in `experiments/` (full mode). Model selection always uses validation
metrics; MNIST Test is only used to evaluate the already fixed models. Shared logic lives in
`analysis/lib/notebook_helpers.py`.

| Notebook | Content |
|---|---|
| `01_architecture_analysis.ipynb` | learning curves, accuracy and epoch time versus L, validation-only selection and test report of the selected run |
| `02_resolution_analysis.ipynb` | accuracy versus M, selection rule (smallest M within 0.5 pp of the best) and test report of the selected run |
| `03_focus_alpha_analysis.ipynb` | effect of α on classification and the six optical metrics, accuracy/efficiency trade-off, per-digit maps, α=0.20 report and comparison with the α=0 control |
| `optical_pipeline_explorer.ipynb` | one test image through a trained run: intensity and phase per plane, learned masks, effect of one mask, detector plane and power budget |

The first cell of each group notebook is its configuration: `TEST_EVALUATION_MODE` (see below),
`FIGURE_FORMATS` (`'png'`, `'svg'`, `'pdf'`; default `('png',)`), `FIGURE_DPI`, `EXPORT_FIGURES` /
`EXPORT_TABLES` (write to `analysis/outputs/{figures,tables}/groupGG/`), `SHOW_FIGURES` and
`ENABLE_CURVE_WIDGET`. Group-specific: `SELECTION_TOLERANCE_PP` (02), `HEATMAP_METRICS` (03) and
`SHOW_MISCLASSIFIED_EXAMPLES` (01, 02).

### Test evaluation and cache

MNIST Test inference (10,000 images) is stored in `analysis/outputs/test_cache/<group>/<run>/`. With the cache,
the notebooks run without TensorFlow or a GPU. Regenerating it takes ~2.5 min per run on an RTX 4090 and ~2 min
on a 32-core CPU.

An entry is valid while the SHA-256 of the run's `best.weights.h5`, `config.json` and `detector_masks.npz` and
the `NUMERICS_VERSION` declared in `pnn.py` are unchanged (the rest of the `pnn.py` source is not part of the
key). Increase `NUMERICS_VERSION` manually, and only when a change alters the computed fields or powers
(propagation, masks, detectors, optical readout or data splits); then regenerate the cache with
`--notebook-runs --recompute`. A mismatch with the version recorded in `config.json`
(`environment.numerics_version`) is reported as a warning.

`TEST_EVALUATION_MODE`:

- `auto`: reuse valid entries and evaluate missing or stale runs, each in a separate process (TensorFlow is
  never loaded in the notebook kernel).
- `cache_only`: never import TensorFlow; runs without a valid cache are reported as pending.
- `recompute`: regenerate the whole cache.

From the terminal (one process per run):

```bash
python -m analysis.lib.analysis_common --notebook-runs                  # everything the notebooks read
python -m analysis.lib.analysis_common --run experiments/01_pixel-size_x_layers/px1_L3
python -m analysis.lib.analysis_common --group 03_focus-alpha_sweep
python -m analysis.lib.analysis_common --notebook-runs --dry-run        # list the runs that would be evaluated
```

`--notebook-runs` applies the validation-only selection of notebooks 01 and 02 (one run each) and adds the ten
runs of group 03. Other options: `--recompute`, `--batch-size`, `--allow-incomplete`, `--experiments-root`,
`--cache-root`.

### Optical pipeline explorer

Configuration of `optical_pipeline_explorer.ipynb`:

| Variable | Purpose |
|---|---|
| `RUN_DIR` | run folder, e.g. `'experiments/03_focus-alpha_sweep/a0p20'` |
| `SAMPLE` | test index, `'first_error'` (first misclassified image in the run's test cache) or `('digit', d[, n])` (n-th image of digit d) |
| `MASK_TO_INSPECT` | phase mask whose effect is shown |
| `INTENSITY` | `'log'` (dB) or `'linear'` |
| `PROPAGATION_STEPS` | `0` off; `N` evaluates N intermediate distances per propagation (contact sheet and GIF) |
| `EXPORT_FIGURES`, `FIGURE_FORMATS` | export to `analysis/outputs/figures/pipeline/<group>/<run>/sample_XXXXX/` |

The fields are captured once in a separate process and cached in `analysis/outputs/pipeline_cache/` (valid
while `best.weights.h5` and `config.json` are unchanged), so the notebook holds no GPU memory. Capture from the
terminal with:

```bash
python -m analysis.lib.pipeline_fields --run experiments/03_focus-alpha_sweep/a0p20 --sample 8
```

### Direct use from Python

```python
import pandas as pd
import pnn

ROOT = "experiments"                                   # or "demo_experiments"
index = pd.read_csv(f"{ROOT}/campaign_index.csv")      # compare runs

run = pnn.load_run(f"{ROOT}/03_focus-alpha_sweep/a0p20")
# run.config (RunConfig), run.derived, run.summary, run.history, run.detector, run.params,
# run.model (Sequential with weights), run.observables (x -> q, P_plane), run.trainer
_, _, _, _, x_test, y_test = pnn.load_mnist_splits(run.config.data_mode, run.config.seed)
test_metrics = run.trainer.evaluate(x_test, y_test, batch_size=8, return_dict=True)
test_obs = pnn.collect_observables(run.observables, x_test, y_test, run.params["delta_rho"])
efficiency = pnn.physical_ratio(test_obs["q"].sum(axis=1), test_obs["p_input"])
```
