# Independent CenterPoint-Style LiDAR 3D Object Detection on KITTI: Performance Analysis by Distance, Point Density, and Occlusion

CenterPoint-style LiDAR 3D object detector for the
[KITTI 3D Object Detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php).

This document has two parts:

- **Part I: Research Presentation** describes the method, experiment, and results.
- **Part II: Installation and Reproduction** is a step-by-step guide to set up, train, and evaluate.

## Contents

**Part I: Research Presentation**
1. [Abstract](#1-abstract)
2. [Research objectives](#2-research-objectives)
3. [Model architecture and methodology](#3-model-architecture-and-methodology)
4. [KITTI dataset and class distribution](#4-kitti-dataset-and-class-distribution)
5. [Experimental configuration](#5-experimental-configuration)
6. [Detection results](#6-detection-results)
7. [Heading estimation results](#7-heading-estimation-results)
8. [Training and validation loss analysis](#8-training-and-validation-loss-analysis)
9. [Discussion and limitations](#9-discussion-and-limitations)
10. [Conclusion](#10-conclusion)
11. [Research figures and references](#11-research-figures-and-references)

**Part II: Installation and Reproduction**

12. [Repository structure](#12-repository-structure)
13. [Hardware and software requirements](#13-hardware-and-software-requirements)
14. [Clone the repository](#14-clone-the-repository)
15. [Install Python and PyTorch](#15-install-python-and-pytorch)
16. [Download and prepare KITTI](#16-download-and-prepare-kitti)
17. [Verify the dataset](#17-verify-the-dataset)
18. [Train the model](#18-train-the-model)
19. [Resume training](#19-resume-training)
20. [Run inference](#20-run-inference)
21. [Evaluate predictions](#21-evaluate-predictions)
22. [View checkpoints and results](#22-view-checkpoints-and-results)
23. [Troubleshooting](#23-troubleshooting)

---

# Part I: Research Presentation

## 1. Abstract

This project is an independent, from-scratch implementation of a CenterPoint-style
LiDAR 3D object detector for the KITTI 3D Object Detection dataset. The detector
voxelizes a LiDAR point cloud, encodes voxels into features, builds a bird's-eye-view
(BEV) representation, and predicts object-centre heatmaps with 3D box attributes for
three classes: Car, Pedestrian, and Cyclist.

Evaluation uses a fixed validation subset and a custom 101-point interpolated AP
evaluator, broken down by object distance, LiDAR point count, and occlusion. The
results show strong performance on nearby, densely observed objects and a steep drop
for distant, sparse, or occluded ones. Pedestrian heading estimation is a notable
weakness. The reported numbers are **not** official KITTI benchmark scores.

## 2. Research objectives

1. Implement a CenterPoint-style 3D detector end to end, independently of the
   official CenterPoint codebase.
2. Train and evaluate it on KITTI using a fixed, reproducible validation split.
3. Analyse how detection quality depends on distance, point density, and occlusion.
4. Measure heading (orientation) accuracy per class.
5. Provide a reproducible workflow that others can run from the repository root.

## 3. Model architecture and methodology

Processing pipeline:

1. Load a KITTI Velodyne point cloud with its annotations and calibration.
2. Convert labels into the project's LiDAR-coordinate box representation.
3. Divide the point cloud into voxels.
4. Encode points into voxel features.
5. Build a bird's-eye-view (BEV) feature representation.
6. Predict object-centre heatmaps and 3D box attributes.
7. Decode predictions and evaluate them on a fixed validation subset.

Code organisation: `models/` (voxelization, encoders, BEV backbone, detector head),
`training/` (target assignment, losses, trainer), `evaluation/` (KITTI and custom
metrics).

**Coordinate conventions.** The project uses LiDAR coordinates (X forward, Y left,
Z up). KITTI camera coordinates are X right, Y down, Z forward. Coordinate and
heading conventions must stay consistent through label conversion, target
generation, prediction decoding, and evaluation.

## 4. KITTI dataset and class distribution

The project uses the **KITTI 3D Object Detection** dataset (not KITTI-360), with
Velodyne point clouds, calibration, and labels. Detected classes:

| Class | Internal class ID |
|---|---:|
| Car | 0 |
| Pedestrian | 1 |
| Cyclist | 2 |

Class imbalance is an important factor when interpreting results.

> Fill in from `figures/class_imbalance.png` and
> `figures/class_distribution_percentage.png`.

![Class imbalance](figures/class_imbalance.png)
![Class distribution](figures/class_distribution_percentage.png)

The official KITTI test split has no public 3D labels, so all local evaluation uses
a held-out validation subset stored in `results/baseline/validation_indices.pt`.

## 5. Experimental configuration

**Training configuration (Car-focused run)**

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

Best checkpoint selection: validation Car AP, with mAP as tie-breaker.

**Voxelization (`configs/kitti.yaml`)**

| Parameter | Value |
|---|---|
| Voxel size | `(0.05, 0.05, 0.1)` |
| Point-cloud range | `(-1, -40, -3, 70.4, 40, 1)` |
| Maximum points per voxel | `5` |
| Maximum voxels | `60,000` |
| Input point features | `4` |

**Development hardware:** Windows 11 with WSL2/Ubuntu 22.04, NVIDIA GeForce
RTX 5070 (12 GB), Python 3.11, PyTorch 2.x, CUDA 12.8.

## 6. Detection results

All AP values below come from this project's **custom 101-point interpolated AP
evaluator**, not official KITTI benchmark AP.

### 6.1 AP by distance

| Distance | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| 0–20 m | 40.2% | 49.6% | 45.9% |
| 20–40 m | 6.8% | 8.9% | 24.5% |
| 40–60 m | 0.0% | 0.0% | 1.1% |
| 60 m+ | 0.0% | 0.0% | 0.0% |

![AP by distance](figures/ap_by_distance.png)
![Recall by distance](figures/recall_by_distance.png)

### 6.2 AP by LiDAR point density

Point count refers to LiDAR points inside the ground-truth box.

| Point count | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| 0–5 | 0.0% | 0.0% | 0.0% |
| 6–15 | 0.0% | 0.0% | 0.2% |
| 16–50 | 0.0% | 2.2% | 10.3% |
| 51+ | 28.2% | 52.0% | 45.2% |

![AP by points](figures/ap_by_points.png)
![Recall by points](figures/recall_by_points.png)

### 6.3 AP by occlusion

| Occlusion level | Car | Pedestrian | Cyclist |
|---|---:|---:|---:|
| TODO | TODO | TODO | TODO |

> Fill in from `figures/ap_by_occlusion.png`.

![AP by occlusion](figures/ap_by_occlusion.png)
![Recall by occlusion](figures/recall_by_occlusion.png)

## 7. Heading estimation results

Heading error on matched detections:

| Class | Mean absolute error | Median absolute error |
|---|---:|---:|
| Car | 5.18° | 1.86° |
| Pedestrian | 52.55° | 20.01° |
| Cyclist | 8.44° | 3.74° |

Car and Cyclist headings are estimated well, with median errors under 4°.
Pedestrian heading is a clear weakness: the large gap between mean (52.55°) and
median (20.01°) suggests a heavy tail of large errors, which may include
front/back (180°) flips. This interpretation has not been verified against the
per-sample errors.

![Heading error](figures/heading_error.png)
![Heading accuracy within 5°, 10°, 20°](figures/heading_accuracy.png)

## 8. Training and validation loss analysis

![Training and validation loss](figures/training_loss.png)

The plot shows training and validation loss over the recorded run. Lower training
loss alone does not imply better detection, so loss should be read together with
the per-epoch validation AP in `training_history.csv`.

> **Note:** the supplied plot covers approximately 48 epochs, whereas the documented
> command in [Section 18](#18-train-the-model) is a 30-epoch run. Check the original
> run's configuration or log before attributing the plot to that command.

TODO: add the epoch of the best checkpoint, final train/validation loss, and
best validation Car AP from `training_history.csv`.

## 9. Discussion and limitations

**Observations**

- Performance is strongest for nearby objects (0–20 m) and objects with 51+ LiDAR
  points, and falls sharply beyond 20 m and below 50 points.
- Distant objects beyond 40 m are almost never detected for any class.
- Cyclists hold up better at 20–40 m (24.5%) than Cars (6.8%) or Pedestrians (8.9%).
- Pedestrian heading estimation is weak.

**Limitations**

- The AP-by-distance, point-count, and occlusion charts use a custom evaluator.
  They are not official KITTI leaderboard scores.
- The supplied artifacts do not provide one verified aggregate official KITTI 3D AP
  or mAP, so none is claimed here.
- Official KITTI test labels are hidden. Use a held-out labelled validation split
  for local comparisons.
- Class imbalance affects Pedestrian and Cyclist statistics.
- The training-loss plot and the documented training command may not correspond
  to the same run (see Section 8).
- This is a research implementation, not a production-ready autonomous-driving system.

## 10. Conclusion

The project delivers a working, independent CenterPoint-style detector for KITTI
with a reproducible training workflow and a fixed validation split. Results show
reliable detection of near, well-observed objects and accurate Car and Cyclist
headings, while sparse, distant, and occluded objects, and Pedestrian orientation,
remain open problems. Natural next steps are an official-protocol KITTI evaluation,
sparsity-aware improvements for distant objects, and better pedestrian heading
handling.

## 11. Research figures and references

| Figure | What it shows |
|---|---|
| `figures/training_loss.png` | Training and validation loss over the recorded run |
| `figures/ap_by_distance.png` | Custom AP by object distance |
| `figures/ap_by_points.png` | Custom AP by LiDAR points in the ground-truth box |
| `figures/ap_by_occlusion.png` | Custom AP by occlusion |
| `figures/recall_by_distance.png` | Recall by distance |
| `figures/recall_by_points.png` | Recall by point count |
| `figures/recall_by_occlusion.png` | Recall by occlusion |
| `figures/heading_error.png` | Mean and median heading error on matched detections |
| `figures/heading_accuracy.png` | Heading accuracy within 5°, 10°, and 20° |
| `figures/class_imbalance.png` | Labelled objects per class |
| `figures/class_distribution_percentage.png` | Percentage of labels per class |
| `figures/lidar_visualizations/` | Selected LiDAR scenes, detections, false positives, misses |

**References**

- [KITTI Vision Benchmark Suite: 3D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php)
- [PyTorch: Local Installation](https://pytorch.org/get-started/locally/)

---

# Part II: Installation and Reproduction

## 12. Repository structure

Run commands from the top-level project directory (the one containing `README.md`).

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

Directories such as `checkpoints/`, voxel caches, and generated evaluation outputs
are created when you run the corresponding workflows. KITTI itself must be
downloaded separately.

## 13. Hardware and software requirements

- Python 3.11
- PyTorch 2.x with a CUDA-enabled build (CUDA 12.8 in the development environment)
- NVIDIA GPU for practical training
- Conda or another Python environment manager

The development machine (Windows 11 + WSL2/Ubuntu 22.04, RTX 5070 12 GB) is an
example, not a requirement. CPU execution may be useful for checks, but full
training will be much slower.

## 14. Clone the repository

```bash
git clone <REPOSITORY_URL>
cd CenterPoint-KITTI
ls
```

Replace `<REPOSITORY_URL>` with the clone URL from the hosting page. If you
downloaded a ZIP, extract it and open a terminal in the `CenterPoint-KITTI`
directory. You should see `README.md`, `pyproject.toml`, and folders such as
`datasets/`, `models/`, `scripts/`, and `training/`.

## 15. Install Python and PyTorch

```bash
conda create -n centerpoint-kitti python=3.11 -y
conda activate centerpoint-kitti
```

Install PyTorch using the command from the
[official PyTorch selector](https://pytorch.org/get-started/locally/), then install
the project:

```bash
python -m pip install --upgrade pip
python -m pip install -e .
```

If editable installation reports missing dependency or build configuration,
inspect `pyproject.toml` and install the listed dependencies. Do not overwrite the
compatible PyTorch/CUDA build you selected.

Verify the installation:

```bash
python --version
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If CUDA is unavailable, fix the PyTorch/driver installation before GPU training.

## 16. Download and prepare KITTI

Download the **KITTI 3D Object Detection** data from the
[official benchmark page](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php).
Training and validation need:

- Velodyne point clouds
- Camera calibration files
- Training labels
- Left colour images (`image_2`), optional, for image files and visualisation tools

```bash
mkdir -p data/kitti/training/{calib,image_2,label_2,velodyne}
mkdir -p data/kitti/testing/{calib,image_2,velodyne}
```

Extract the files into the matching folders. File stems must align across folders,
for example frame `000123`:

```text
training/velodyne/000123.bin
training/label_2/000123.txt
training/calib/000123.txt
training/image_2/000123.png
```

The test split has no public 3D labels. Do not create fake `label_2` files for it,
and keep it separate from training and validation data.

**Important:** do not upload KITTI data to this repository unless you have
confirmed redistribution is permitted. Keep it local and add it to `.gitignore`.

## 17. Verify the dataset

```bash
test -d data/kitti/training/velodyne && echo "LiDAR folder found"
test -d data/kitti/training/label_2 && echo "Label folder found"
test -d data/kitti/training/calib && echo "Calibration folder found"
test -f results/baseline/validation_indices.pt && echo "Validation split found"
```

Keep the fixed split `results/baseline/validation_indices.pt` unchanged when
comparing experiments.

```bash
python scripts/check_dataset.py --help   # then run with the dataset-root argument; root is data/kitti
python scripts/train.py --help
pytest
```

If tests report missing optional dependencies, install those declared by the project.

## 18. Train the model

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

### Optional voxel cache

The development workflow used a cache at `data/kitti/voxel_cache_60000/`. A cache
must match the voxel size, point-cloud range, maximum points per voxel, and other
voxelization settings. Never reuse one built with different settings. The
cache-generation command is not specified here, so check the preprocessing utility
in your checkout before using `--voxel-cache`. If you have no compatible cache,
omit the argument.

## 19. Resume training

```bash
python scripts/train.py \
    --root data/kitti \
    --checkpoint checkpoints/car_v3/centerpoint_last.pth \
    --output checkpoints/car_v3
```

Keep the same architecture and a compatible training configuration. If you change
the architecture or voxel settings, start a new experiment directory.

## 20. Run inference

Display the options supported by your checkout:

```bash
python scripts/inference.py --help
python scripts/visualize.py --help
```

Use the best checkpoint:

```text
checkpoints/car_v3/centerpoint_best.pth
```

Use the testing split only for prediction generation, since its labels are hidden.
Example KITTI-format predictions from a previous run are in
`results/predictions/car_v3/`. They are examples, not a substitute for running
inference with your own checkpoint.

## 21. Evaluate predictions

```bash
python scripts/evaluate.py --help
```

Take the exact options from this output; this guide deliberately does not invent
undocumented flags. Evaluate only against labelled data (the fixed validation
split). Results from the project's custom evaluator are not official KITTI scores.

## 22. View checkpoints and results

Training outputs are written under `--output`:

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
| `centerpoint_best.pth` | Best validation Car AP |
| `centerpoint_last.pth` | Most recent checkpoint; use for resuming |
| `centerpoint_N.pth` | Checkpoint after epoch N |
| `training_history.csv` | Per-epoch metrics and learning rate |
| `ap_evaluations/` | Per-epoch evaluation outputs |

```bash
column -s, -t < checkpoints/car_v3/training_history.csv | less -S
```

Training may stop before the maximum epoch because early stopping is enabled.
Charts and LiDAR visualisations are in `figures/` (see Section 11).

## 23. Troubleshooting

**The dataset checker cannot find files**
- Run commands from the repository root.
- Make sure files are directly in `data/kitti/training/`, not in an extra nested folder.
- Confirm point cloud, label, and calibration files share matching numeric names.

**The fixed validation split is missing**
- Confirm `results/baseline/validation_indices.pt` is in your checkout.
- If not, do not silently create a different split and compare it with the supplied
  results. Create and document a new split using the project's supported workflow.

**CUDA is unavailable**
- Check `nvidia-smi` on NVIDIA systems.
- Confirm the PyTorch build supports the CUDA runtime for your driver.
- Reinstall PyTorch with the official selector if they are incompatible.

**A checkpoint fails to load**
- Confirm it belongs to this model implementation.
- Confirm architecture and configuration match the checkpoint's training run.
- Start a new experiment after incompatible architecture changes.

**Validation loss and AP do not improve**
- Review both training and validation metrics; lower training loss alone does not
  mean better detection.
- Keep the validation split and evaluation settings fixed.
- Check class imbalance, distance, point density, and occlusion when interpreting results.