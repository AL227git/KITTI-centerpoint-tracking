# Independent CenterPoint for KITTI

A from-scratch, CenterPoint-style LiDAR 3D object detector for the [KITTI 3D Object Detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php).

This README is a public, step-by-step guide for setting up the project, preparing KITTI, training the detector, inspecting outputs, and reproducing the evaluation workflow. Commands use paths relative to the repository root; they do not depend on the original developer's computer.

## Contents

- [What this project does](#what-this-project-does)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [1. Get the repository](#1-get-the-repository)
- [2. Create the Python environment](#2-create-the-python-environment)
- [3. Download and prepare KITTI](#3-download-and-prepare-kitti)
- [4. Check the dataset and project](#4-check-the-dataset-and-project)
- [5. Train the model](#5-train-the-model)
- [6. Find checkpoints and training logs](#6-find-checkpoints-and-training-logs)
- [7. Run inference and evaluation](#7-run-inference-and-evaluation)
- [8. Inspect the reported results](#8-inspect-the-reported-results)
- [Configuration reference](#configuration-reference)
- [Troubleshooting](#troubleshooting)
- [Limitations and evaluation notes](#limitations-and-evaluation-notes)

## What this project does

The detector processes LiDAR point clouds and predicts 3D bounding boxes for three KITTI classes:

| Class | Internal class ID |
|---|---:|
| Car | 0 |
| Pedestrian | 1 |
| Cyclist | 2 |

The processing pipeline is:

1. Load a KITTI Velodyne point cloud and its annotations/calibration.
2. Convert labels into the project's LiDAR-coordinate box representation.
3. Divide the point cloud into voxels.
4. Encode points into voxel features.
5. Build a bird's-eye-view (BEV) feature representation.
6. Predict object-centre heatmaps and 3D box attributes.
7. Decode predictions and evaluate them on a fixed validation subset.

The implementation is CenterPoint-style; it is an independent implementation rather than the official CenterPoint codebase.

## Repository layout

Run commands from the top-level project directory (the directory containing `README.md`).

```text
CenterPoint-KITTI/
├── checkpoints/                 # Training checkpoints and logs (created by training)
├── configs/
│   └── kitti.yaml                # Main model/data configuration
├── data/
│   └── kitti/                    # KITTI data (download separately; do not commit)
│       ├── training/
│       │   ├── calib/
│       │   ├── image_2/
│       │   ├── label_2/
│       │   └── velodyne/
│       └── testing/
│           ├── calib/
│           ├── image_2/
│           └── velodyne/
├── datasets/                     # Dataset loading, labels, calibration, transforms
├── evaluation/                   # KITTI and custom evaluation metrics
├── figures/                      # Result charts and LiDAR visualizations
├── models/                       # Voxelization, encoders, BEV backbone, detector head
├── results/
│   ├── baseline/
│   │   └── validation_indices.pt # Fixed validation split
│   └── predictions/              # Example KITTI-format predictions
├── scripts/
│   ├── train.py
│   ├── inference.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── check_dataset.py
├── tests/
├── training/                     # Target assignment, losses, trainer
├── pyproject.toml
└── README.md
```

Some directories (such as `checkpoints/`, voxel caches, and generated evaluation outputs) are created when you run the corresponding workflows. The KITTI dataset itself must be downloaded separately.

## Requirements

The original development environment was:

- Python 3.11
- PyTorch 2.x
- CUDA-enabled PyTorch build (CUDA 12.8 was used in the development environment)
- NVIDIA GPU for practical training
- Conda or another Python environment manager

The original machine used Windows 11 with WSL2/Ubuntu 22.04 and an NVIDIA GeForce RTX 5070 (12 GB). This is the development setup, not a requirement that every user own the same GPU. CPU execution may be useful for checks, but full training will be substantially slower.

Install a PyTorch build compatible with your operating system, Python version, and NVIDIA driver. Use the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) rather than assuming that every system should install the same CUDA wheel.

## 1. Get the repository

Clone the repository using its Git URL:

```bash
git clone <REPOSITORY_URL>
cd CenterPoint-KITTI
```

Replace `<REPOSITORY_URL>` with the clone URL shown on the repository's hosting page. If you downloaded a ZIP instead, extract it and open a terminal in the extracted `CenterPoint-KITTI` directory.

Check that you are in the project root:

```bash
ls
```

You should see `README.md`, `pyproject.toml`, and folders such as `datasets/`, `models/`, `scripts/`, and `training/`.

## 2. Create the Python environment

Create and activate a Python 3.11 Conda environment:

```bash
conda create -n centerpoint-kitti python=3.11 -y
conda activate centerpoint-kitti
```

Install PyTorch for your machine using the command generated by the [official PyTorch selector](https://pytorch.org/get-started/locally/).

Then, from the repository root, install the project and its declared dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

If editable installation reports that the project does not declare installable dependencies or a build configuration, inspect `pyproject.toml` and install the dependencies listed there. Do not install a different PyTorch/CUDA build over the compatible build you selected above.

Verify Python and PyTorch:

```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is unavailable, resolve the PyTorch/driver installation before attempting GPU training.

## 3. Download and prepare KITTI

Download the **KITTI 3D Object Detection** data from the [official KITTI benchmark page](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php). This project uses the KITTI Object Detection dataset, not KITTI-360.

For training and validation, obtain these training components:

- Velodyne point clouds
- Camera calibration files
- Training labels
- Left colour images (`image_2`) if you want to use the image files or the project's visualisation tools

The expected directory layout is:

```text
data/
└── kitti/
    ├── training/
    │   ├── calib/
    │   ├── image_2/
    │   ├── label_2/
    │   └── velodyne/
    └── testing/                  # Optional for unlabeled test-set inference
        ├── calib/
        ├── image_2/
        └── velodyne/
```

Create the directories if needed:

```bash
mkdir -p data/kitti/training/{calib,image_2,label_2,velodyne}
mkdir -p data/kitti/testing/{calib,image_2,velodyne}
```

Extract or copy the downloaded files into the matching folders. Keep each frame's file stem aligned across folders. For example, frame `000123` should have files such as:

```text
training/velodyne/000123.bin
training/label_2/000123.txt
training/calib/000123.txt
training/image_2/000123.png
```

The test split does not provide public 3D ground-truth labels. Do not create fake `label_2` files for the test split. Keep the original test data separate from training and validation data.

**Important:** Do not upload KITTI data to this Git repository unless you have confirmed that redistribution is permitted. Keep the dataset on your local machine and add it to `.gitignore`.

## 4. Check the dataset and project

First, confirm that the required training folders and validation split exist:

```bash
test -d data/kitti/training/velodyne && echo "LiDAR folder found"
test -d data/kitti/training/label_2 && echo "Label folder found"
test -d data/kitti/training/calib && echo "Calibration folder found"
test -f results/baseline/validation_indices.pt && echo "Validation split found"
```

The fixed validation indices are stored at:

```text
results/baseline/validation_indices.pt
```

Keeping this split unchanged is important when comparing experiments.

Run the dataset checker:

```bash
python scripts/check_dataset.py --help
```

Review the available arguments, then run the checker with the dataset-root argument supported by your checkout. The expected dataset root is `data/kitti`.

Check the available training options:

```bash
python scripts/train.py --help
```

Run the project's tests:

```bash
pytest
```

If the test suite reports missing optional dependencies, install the dependencies declared by the project before proceeding.

## 5. Train the model

The documented Car-focused training configuration is:

| Setting | Value |
|---|---:|
| Maximum epochs | 30 |
| Batch size | 1 |
| Optimizer | AdamW |
| Learning rate | `3e-5` |
| Weight decay | `5e-4` |
| Gradient clipping | `1.0` |
| Precision | FP32 |
| DataLoader workers | 2 |
| Maximum voxels | 60,000 |
| AP evaluation interval | Every epoch |
| Early-stopping patience | 5 epochs |
| Minimum AP improvement | `0.001` |

Start a fresh experiment from the repository root:

```bash
python scripts/train.py \
    --root data/kitti \
    --epochs 30 \
    --batch-size 1 \
    --lr 3e-5 \
    --workers 2 \
    --output checkpoints/car_v3 \
    --device cuda \
    --grad-clip 1.0 \
    --max-voxels 60000 \
    --split-file results/baseline/validation_indices.pt \
    --patience 5 \
    --min-delta 0.001 \
    --eval-ap-every 1
```

This command uses repository-relative paths and does not depend on the original developer's home directory.

### Optional voxel cache

The development workflow used cached voxelization at:

```text
data/kitti/voxel_cache_60000/
```

A voxel cache must match the voxel size, point-cloud range, maximum points per voxel, and other voxelization settings. Do not reuse a cache created with different settings. The cache-generation command is not specified in this guide; check the preprocessing/cache utility included in your checkout before using the optional `--voxel-cache` training argument. If you do not have a compatible cache, omit that argument.

### Resume training

To resume a compatible run, use its latest checkpoint:

```bash
python scripts/train.py \
    --root data/kitti \
    --checkpoint checkpoints/car_v3/centerpoint_last.pth \
    --output checkpoints/car_v3
```

When resuming, retain the same architecture and compatible training configuration. If you change model architecture or incompatible voxel settings, start a new experiment directory rather than trying to load an incompatible checkpoint.

## 6. Find checkpoints and training logs

Training outputs are written under the directory supplied with `--output`. With the example command, this is:

```text
checkpoints/car_v3/
├── centerpoint_1.pth
├── centerpoint_2.pth
├── ...
├── centerpoint_best.pth
├── centerpoint_last.pth
├── training_history.csv
└── ap_evaluations/
```

| Output | Meaning |
|---|---|
| `centerpoint_best.pth` | Checkpoint with the best validation Car AP |
| `centerpoint_last.pth` | Most recently completed checkpoint; use for compatible resuming |
| `centerpoint_N.pth` | Checkpoint saved after epoch N |
| `training_history.csv` | Per-epoch training/validation metrics and learning rate |
| `ap_evaluations/` | Per-epoch evaluation outputs |

View the training history:

```bash
column -s, -t < checkpoints/car_v3/training_history.csv | less -S
```

Or open `checkpoints/car_v3/training_history.csv` in a spreadsheet application.

Training may stop before the maximum epoch count because early stopping is enabled. The best checkpoint is selected by validation Car AP, with mAP used as a tie-breaker.

## 7. Run inference and evaluation

The repository includes these scripts:

- `scripts/inference.py` — prediction generation
- `scripts/evaluate.py` — evaluation
- `scripts/visualize.py` — visualisation

The exact command-line options should be taken from the version of the scripts in the repository. Display them before running:

```bash
python scripts/inference.py --help
python scripts/evaluate.py --help
python scripts/visualize.py --help
```

Use the best checkpoint for evaluation or prediction:

```text
checkpoints/car_v3/centerpoint_best.pth
```

Use the testing split only for prediction generation unless you have a separate source of labels. Since KITTI's official test labels are not public, test-set predictions cannot be locally scored against the hidden ground truth.

The project includes example KITTI-format predictions under:

```text
results/predictions/car_v3/
```

These are examples from a previous run, not a substitute for running inference with your own trained checkpoint.

## 8. Inspect the reported results

The `figures/` directory contains charts and selected LiDAR visualisations from the supplied experiment. Paths below are relative to the repository root.

| Figure | What it shows |
|---|---|
| `figures/training_loss.png` | Training and validation loss over the recorded run |
| `figures/ap_by_distance.png` | Custom AP grouped by object distance |
| `figures/ap_by_points.png` | Custom AP grouped by LiDAR points inside ground-truth boxes |
| `figures/ap_by_occlusion.png` | Custom AP grouped by occlusion |
| `figures/recall_by_distance.png` | Recall grouped by distance |
| `figures/recall_by_points.png` | Recall grouped by point count |
| `figures/recall_by_occlusion.png` | Recall grouped by occlusion |
| `figures/heading_error.png` | Mean and median heading error on matched detections |
| `figures/heading_accuracy.png` | Heading accuracy within 5°, 10°, and 20° |
| `figures/class_imbalance.png` | Number of labelled objects per class |
| `figures/class_distribution_percentage.png` | Percentage of labels per class |
| `figures/lidar_visualizations/` | Selected LiDAR scenes, detections, false positives, and missed objects |

### Summary of the supplied experiment

The provided figures report custom 101-point interpolated AP from this project's evaluator, not official KITTI benchmark AP.

**Custom AP by distance**

| Distance | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| 0–20 m | 40.2% | 49.6% | 45.9% |
| 20–40 m | 6.8% | 8.9% | 24.5% |
| 40–60 m | 0.0% | 0.0% | 1.1% |
| 60 m+ | 0.0% | 0.0% | 0.0% |

**Custom AP by LiDAR point count inside the ground-truth box**

| Point count | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| 0–5 | 0.0% | 0.0% | 0.0% |
| 6–15 | 0.0% | 0.0% | 0.2% |
| 16–50 | 0.0% | 2.2% | 10.3% |
| 51+ | 28.2% | 52.0% | 45.2% |

**Heading error on matched detections**

| Class | Mean absolute error | Median absolute error |
|---|---:|---:|
| Car | 5.18° | 1.86° |
| Pedestrian | 52.55° | 20.01° |
| Cyclist | 8.44° | 3.74° |

The experiment performs best on nearby objects and objects with more LiDAR points. Performance decreases substantially for distant, sparse, or occluded objects. Pedestrian heading estimation is a notable weakness in the supplied results.

## Configuration reference

The main configuration file is:

```text
configs/kitti.yaml
```

The documented voxelization configuration is:

| Parameter | Value |
|---|---|
| Voxel size | `(0.05, 0.05, 0.1)` |
| Point-cloud range | `(-1, -40, -3, 70.4, 40, 1)` |
| Maximum points per voxel | `5` |
| Maximum voxels | `60,000` |
| Input point features | `4` |

The project uses LiDAR coordinates with X forward, Y left, and Z up. KITTI camera coordinates use X right, Y down, and Z forward. Coordinate and heading conventions must remain consistent through label conversion, target generation, prediction decoding, and evaluation.

## Troubleshooting

**The dataset checker cannot find files**

- Confirm that you are running commands from the repository root.
- Check that KITTI files are inside `data/kitti/training/` and not nested inside an additional extracted directory.
- Confirm that each frame's point cloud, label, and calibration files use matching numeric file names.

**The fixed validation split is missing**

- Confirm that `results/baseline/validation_indices.pt` is present in your checkout.
- If it is not included, do not silently create a different split and compare its metrics with the supplied results. Create and document a new split using the project's supported split workflow.

**CUDA is unavailable**

- Check `nvidia-smi` (on an NVIDIA system).
- Confirm that the installed PyTorch build supports the CUDA runtime appropriate for your driver.
- Reinstall PyTorch using the official selector if the build and system are incompatible.

**A checkpoint fails to load**

- Confirm that it belongs to this model implementation.
- Confirm that the architecture and relevant configuration match the checkpoint's training run.
- Start a new experiment after incompatible architecture changes.

**Validation loss and AP do not improve**

- Review both training and validation metrics; lower training loss alone does not mean better detection.
- Keep the validation split and evaluation settings fixed.
- Check class imbalance, object distance, point density, and occlusion when interpreting results.

## Limitations and evaluation notes

- The supplied AP-by-distance, AP-by-point-count, and AP-by-occlusion charts use the project's custom 101-point interpolated evaluator. They are not official KITTI leaderboard scores.
- The supplied artifacts do not provide one verified aggregate official KITTI 3D AP or mAP result. This guide therefore does not claim one.
- The official KITTI test split has no publicly available 3D labels. Use a held-out labelled validation split for local comparisons.
- The supplied training-loss plot covers approximately 48 epochs, while the example training command above documents a 30-epoch run. Check the original run's configuration/log before claiming the plot was produced by the example command.
- The exact inference/evaluation CLI options and voxel-cache creation command should be checked against the scripts in the repository; this guide deliberately does not invent undocumented flags.
- The model is a research implementation and is not presented as a production-ready autonomous-driving system.

## Acknowledgements and references

- [KITTI Vision Benchmark Suite — 3D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php): dataset downloads, benchmark information, and evaluation details.
- [PyTorch — Local Installation](https://pytorch.org/get-started/locally/): select a compatible PyTorch installation for your system.
