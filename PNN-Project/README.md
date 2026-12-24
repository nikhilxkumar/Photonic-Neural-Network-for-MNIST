# PNN-Project — a photonic neural network for MNIST

**University:** Paderborn University (UPB)

### Team Members
- Ademir Ildefonso
- Aman Maria Blaze
- Nikhil Nikhil

### Instructors
- **Supervisor:** Dr. Dennis Scharwald and Sergei Krasikov
- **Professor:** Prof. Dr. Sina Saravi

---

This project simulates a **photonic neural network (PNN)**: a free-space optical classifier for handwritten
digits. An MNIST image becomes the amplitude of a light field, the field crosses a few trainable **phase
masks** separated by free-space propagation (FFT-based direct integration of the Rayleigh-Sommerfeld integral),
and it lands on a plane with **ten detector regions**; the digit is the region that collects the most light.

```text
MNIST image -> embedding -> propagation -> [ phase mask -> propagation ] x L -> detector -> argmax
```

The project provides the model, two training objectives (cross-entropy, and cross-entropy plus a term that
rewards sending light to the correct region), optical metrics, and one notebook that explains and inspects
everything.

## Quick start

1. Set up the environment (see [Installation](#installation)).
2. Open `pnn_inspector.ipynb` with the project folder as working directory and select the environment as kernel.
3. Run the cells in order. By default the notebook **loads** a trained model from `experiments/`; set
   `MODE = "train"` in section 2 to train a new one (`DATA_MODE = "demo"` takes a few seconds per epoch on a GPU).

The notebook is delivered without outputs: run it to see the figures and results. It has seven sections:
embedding, architecture, training or loading, classification, optical metrics, learned phase masks, and
inference on one image.

## Project structure

```text
PNN-Project/
  pnn_inspector.ipynb     # the main document: explains, trains or loads, and inspects a model
  pnn.py                  # model: data, optical layers, detector, losses, builders, observables
  train.py                # train / load / list models, and the run-folder format
  metrics.py              # classification and optical metrics
  plots.py                # the figures used by the notebook
  requirements.txt        # Python dependencies
  data/10_classes_standard.npy   # the detector layout: ten binary regions
  experiments/            # trained models that ship with the project
  runs/                   # models trained from the notebook (created on first training)
```

Every model, trained here or shipped in `experiments/`, is a folder with three files:

| File | Content |
|---|---|
| `config.json` | the full `RunConfig`: everything that defines the model and its training |
| `history.csv` | one row per epoch: `accuracy`, `loss`, `val_accuracy`, `val_loss` (focus models also `cls_loss`, `focus_loss` and their `val_` versions) |
| `best.weights.h5` | the phase masks at the epoch with the best validation accuracy |

The detector is rebuilt from `data/10_classes_standard.npy` and the configuration. A model is named
`<loss>_L<masks>_<data>` (for example `focus-a0.2_L3_full`); new trainings add a timestamp.

## What each component does

- **`pnn.py`**
  - *Data*: `load_mnist(data_mode, seed)` returns the `train`, `val` and `test` splits. `full` is 55,000 training
    images, 5,000 validation images (500 per class) and the 10,000 MNIST test images; `demo` is a balanced subset
    of 1,000 / 1,000 / 2,000 images for quick checks.
  - *Optical layers* (Keras): `Embedding`, `FreeSpacePropagation` (FFT-DI, no trainable parameters), `PhaseMask`
    (M x M trainable phases, `phase = 2*pi*theta`), `ToDetector` and `RawOpticalReadout`.
  - *Configuration*: `RunConfig`, `optical_parameters(cfg)`, `build_detector(cfg)` and `build_model(cfg)`.
  - *Objectives*: `build_trainer(...)`. `loss_mode="baseline"` is the cross-entropy; `loss_mode="focus"` uses
    `L = -log p_y + alpha * (-log(q_y / P_input))`, where `q_y` is the power captured by the correct region
    (`alpha = 0` is the plain cross-entropy).
  - *Observables*: `collect_observables(...)` (captured powers `q`, input power and detector-plane power per image),
    `layer_fields(model, image)` (complex field after every layer) and `phase_masks(model)`.
- **`train.py`**: `train(cfg)` trains a model, saves it in `runs/<name>_<time>/` and returns a `Run`; `load(path)`
  rebuilds a saved run; `read_config(path)` reads only its configuration; `list_runs()` lists the complete runs
  of `experiments/` and `runs/`.
- **`metrics.py`**: `classification(y_true, y_pred)` (accuracy, confusion matrix, per-digit precision, recall, F1)
  and `optical(obs)`, six per-image fractions of the input power `P_input`, the detector-plane power `P_plane`,
  the power `Q` captured by the ten regions and the power `q_true` in the correct region:

  | Metric | Definition |
  |---|---|
  | `window_throughput` | `P_plane / P_input` |
  | `eta_patches_plane` | `Q / P_plane` |
  | `true_class_selectivity` | `q_true / Q` |
  | `eta_patches_input` | `Q / P_input` |
  | `eta_correct_plane` | `q_true / P_plane` |
  | `eta_correct_input` | `q_true / P_input` (end-to-end efficiency) |

  `summary`, `by_class` and `matrix` (10 x 10 selectivity matrices) complete the module. Undefined ratios are NaN
  and are excluded from the summaries.
- **`plots.py`**: one function per figure; each draws and shows it (nothing is saved).

## Installation

**Requirements:** Python 3.9 or newer (a version your TensorFlow release supports), pip, and internet access on
first use (Keras downloads MNIST to `~/.keras/datasets/mnist.npz`; copy that file there if offline). An NVIDIA GPU
is recommended but optional (see the times below).

Run from the project folder:

```bash
cd PNN-Project                       # to locate in the folder of the project
python3 -m venv .venv                # try "python -m venv .venv" if doens't work 
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c "import train; print(len(train.list_runs()), 'trained models found')"   # should print 3
```

`requirements.txt` only sets minimum versions. TensorFlow 2.16 or newer is required (Keras 3, needed by the
`.weights.h5` files). For GPU support on Linux with an NVIDIA driver: `python -m pip install "tensorflow[and-cuda]"`;
check it with `python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"`. An empty list
means TensorFlow runs on the CPU, which also works.

**Notebook:** in VS Code open `pnn_inspector.ipynb` and select the `.venv` interpreter as the kernel; for JupyterLab
run `python -m pip install jupyterlab` and `jupyter lab`. Start the kernel in the project folder, next to `pnn.py`.

### Validated versions

- **Validated** on **Python 3.9 and newer**. All results of this project were produced and checked with:
  Debian GNU/Linux 12 (kernel 6.1) · Python 3.12.6 · TensorFlow 2.21.0 with Keras 3.15.1 · NumPy 2.5.3 ·
  pandas 3.0.6 · matplotlib 3.11.2 · h5py 3.14.0 · ipykernel 7.3.0 · NVIDIA GeForce RTX 4090 with driver 595.80
  (TensorFlow's bundled CUDA 12.5.1 and cuDNN 9) and CPU-only execution.

### Troubleshooting

- *`ImportError` or an error when loading weights*: TensorFlow older than 2.16 (Keras 2); upgrade it.
- *GPU out of memory, or a second notebook is slow*: TensorFlow keeps the GPU memory until the Python process
  ends. Restart the kernel to free it.

## Trained models

Three models ship in `experiments/`, all with the standard detector, L = 3 phase masks of 60 x 60 pixels
(10,800 trainable parameters), the `full` data mode and a seed of 42. Test results are on the 10,000 MNIST test
images; the optical metrics are test means.

| Model | Loss | Epochs | Val. accuracy | Test accuracy | `eta_correct_input` | Training time |
|---|---|---|---|---|---|---|
| `baseline_L3_full` | cross-entropy | 10 | 88.56 % | 89.94 % | 0.03 % | 15.1 min |
| `focus-a0_L3_full` | focus, alpha = 0 | 8 | 88.42 % | 89.92 % | 0.03 % | 11.9 min |
| `focus-a0.2_L3_full` | focus, alpha = 0.2 | 8 | 86.74 % | 88.42 % | 1.00 % | 11.9 min |

`focus-a0_L3_full` is the control of `focus-a0.2_L3_full` (same epochs, same loss code, only alpha changes). The
focus term costs about 1.5 points of accuracy and multiplies the end-to-end efficiency `eta_correct_input` by about
35. `baseline_L3_full` uses 10 epochs, so it is not directly comparable with the two focus models.

They were trained on one workstation (Intel Core i9-14900K, 125 GB RAM, NVIDIA GeForce RTX 4090 with 24 GB,
Debian GNU/Linux 12). Times for L = 3 masks, batch size 8: about 1.5 min per epoch in `full` mode and 3 s in
`demo` mode on the GPU; on the CPU (32 threads) a `demo` epoch takes about 20 s and evaluating 2,000 images about
20 s. A `full` training is only practical on a GPU, and the time grows with the number of masks.

## Training a model

In section 2 of the notebook set `MODE = "train"` and the settings below (they build a `pnn.RunConfig`, which can
also be used directly with `train.train(cfg)` from Python):

| Setting | Default | Meaning |
|---|---|---|
| `data_mode` | `demo` | `demo`: quick functional check, `full`: all of MNIST |
| `loss_mode` | `baseline` | `baseline` (cross-entropy) or `focus` (cross-entropy plus the focus term) |
| `alpha_focus` | 0.2 | weight of the focus term (`focus` only) |
| `power_reference` | `input` | denominator of the focus term: `input` or `detector_plane` |
| `num_phase_layers` | 3 | number of phase masks L |
| `phase_pixel_lambda` | 1.0 | phase-pixel size in wavelengths; the mask has `60 / pixel` pixels per side |
| `epochs`, `batch_size`, `learning_rate`, `seed` | 4, 8, 1e-3, 42 | optimizer settings (Adam) and reproducibility |
| `grid_points`, `domain_size_lambda` | 500, 150 | computational window: samples per side and side in wavelengths |
| `propagation_distance_lambda`, `phase_mask_size_lambda` | 30, 60 | distance of every propagation and size of the masks |

A `demo` model reaches a lower accuracy than the shipped models because it sees 1,000 training images; use `full`
and 8-10 epochs for comparable results. Training is deterministic up to GPU floating-point effects. The test split
is used only to report a finished model; the best epoch is chosen with the validation split.

## Notes

- All lengths are in wavelengths (lambda = 1) and optical powers are relative, not calibrated watts.
- A phase mask changes the phase of the field but not its intensity. Light that leaves the 150-wavelength window at
  an intermediate plane is lost to the simulation (the window acts as an aperture), which is part of the model.
