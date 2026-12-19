# CenterPoint LiDAR 3D Object Detection on KITTI with OpenPCDet: Performance Analysis by Distance, Point Density, and Occlusion

CenterPoint-based LiDAR 3D object detection for the
[KITTI 3D Object Detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php),
implemented using the official [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) framework.

This revision replaces the original handwritten CenterPoint-style detection pipeline
with OpenPCDet's implementation while preserving the original research split,
legacy implementation, and analysis of detection performance under different
LiDAR observation conditions. The original implementation is documented in
[README_LEGACY.md](README_LEGACY.md).

This document has two parts:

- **Part I: Research Presentation** describes the method, experiment, and results.
- **Part II: Installation and Reproduction** is a step-by-step guide to set up,
  train, resume, evaluate, and visualize the OpenPCDet model.

## Contents

**Part I: Research Presentation**
1. [Abstract](#1-abstract)
2. [Research objectives](#2-research-objectives)
3. [Model architecture and methodology](#3-model-architecture-and-methodology)
4. [KITTI dataset and class distribution](#4-kitti-dataset-and-class-distribution)
5. [Experimental configuration](#5-experimental-configuration)
6. [Detection results](#6-detection-results)
7. [Heading estimation results](#7-heading-estimation-results)
8. [Training and validation performance](#8-training-and-validation-performance)
9. [Discussion and limitations](#9-discussion-and-limitations)
10. [Conclusion](#10-conclusion)
11. [Research figures and references](#11-research-figures-and-references)

**Part II: Installation and Reproduction**

12. [Repository structure](#12-repository-structure)
13. [Hardware and software requirements](#13-hardware-and-software-requirements)
14. [Clone the repository](#14-clone-the-repository)
15. [Install Python, PyTorch, and OpenPCDet](#15-install-python-pytorch-and-openpcdet)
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

This project uses OpenPCDet's voxel-based CenterPoint architecture for multiclass
LiDAR 3D object detection on the KITTI Object Detection dataset. The detector
encodes voxelized point clouds with a sparse 3D backbone, constructs a bird's-eye-view
(BEV) feature representation, and predicts object-centre heatmaps and continuous 3D
bounding-box attributes for Car, Pedestrian, and Cyclist.

The upgraded workflow uses a fixed 5,984-frame training split and 1,497-frame
validation split inherited from the original experiment. Detection quality is
assessed with the KITTI evaluation protocol implemented in OpenPCDet, including
40-recall-position average precision (AP_R40). Separate diagnostic analyses
examine AP and recall by object distance, LiDAR point density, and occlusion,
as well as heading estimation accuracy. All 1,497 validation frames were analyzed
for the new research figures, and representative scenes were selected automatically
from the resulting detections.

The result is a reproducible framework-based detection experiment with official-protocol
validation, per-epoch training history, and qualitative detection visualizations.
The earlier handwritten implementation is retained as a separate research baseline.

## 2. Research objectives

1. Replace the handwritten detection pipeline with OpenPCDet's native CenterPoint
   implementation, including preprocessing, augmentation, target assignment,
   optimization, decoding, and non-maximum suppression.
2. Train a multiclass 3D detector on the same fixed KITTI split used by the original project.
3. Evaluate Car, Pedestrian, and Cyclist with KITTI AP_R40 for 3D and BEV detection.
4. Analyze how detection performance varies with distance, LiDAR point density, and occlusion.
5. Quantify heading estimation accuracy and identify characteristic detection failures.
6. Improve practical training and evaluation throughput while maintaining stable training
   and recording the loss, learning rate, and evaluation metrics for comparison.
7. Provide a reproducible method for generating quantitative plots and qualitative LiDAR scenes.

## 3. Model architecture and methodology

### 3.1 CenterPoint processing pipeline

1. Load KITTI Velodyne point clouds, calibration, and labels; retain the configured
   camera field of view (FOV) and point-cloud range.
2. Apply training-only ground-truth database sampling, random flips, rotations, and scaling.
3. Voxelize point clouds and aggregate their four point features (x, y, z, intensity)
   using `MeanVFE`.
4. Extract sparse 3D features using `VoxelResBackBone8x`.
5. Compress the height dimension with `HeightCompression` to construct BEV features.
6. Refine BEV features with `BaseBEVBackbone`.
7. Predict class-specific centre heatmaps and regression attributes with `CenterHead`.
8. Decode 3D boxes, apply confidence filtering and GPU rotated NMS, and convert
   predictions to the KITTI evaluation format.

| Module | OpenPCDet component |
|---|---|
| Voxel feature encoder | MeanVFE |
| Sparse 3D backbone | VoxelResBackBone8x |
| BEV mapping | HeightCompression |
| BEV backbone | BaseBEVBackbone |
| Detection head | CenterHead (one head per class) |
| Box regression | Centre x/y, centre z, dimensions, cosine/sine of yaw |
| Feature-map stride | 8 |
| Post-processing | Native box decoding and rotated GPU NMS |

KITTI Object Detection does not provide velocity supervision, so the adapted
CenterPoint head predicts eight regression codes without velocity. The main
configuration is `configs/openpcdet/centerpoint_kitti_project.yaml`, adapted
from the OpenPCDet voxel CenterPoint configuration for KITTI.

### 3.2 Coordinate conventions

The detector uses LiDAR coordinates (X forward, Y left, Z up) internally. The
KITTI evaluator uses camera-coordinate boxes (X right, Y down, Z forward), with
KITTI's corresponding dimensions, location, and rotation conventions. Native
OpenPCDet calibration and box conversion support official evaluation. The
research analysis uses LiDAR-coordinate boxes and consistent yaw conventions.

### 3.3 Changes from the original implementation

| Aspect | Original baseline | OpenPCDet revision |
|---|---|---|
| Detector | Handwritten CenterPoint-style model | Native OpenPCDet CenterPoint |
| Voxelization and backbone | Project-specific modules | GPU-compatible sparse voxel pipeline |
| Target generation and losses | Custom implementation | Native CenterHead assignment and losses |
| Optimization | AdamW, original Car-focused settings | Adam OneCycle, three-class training |
| Main evaluation | Custom 101-point AP | KITTI AP_R40 |
| Research diagnostics | Distance, points, occlusion, heading | Retained with OpenPCDet predictions |
| Training history | Original training logs | Per-epoch CSV/JSON, native logs, optional TensorBoard |

The original weights are not compatible with the new architecture. The OpenPCDet
model is trained from scratch; no original handwritten-model weights are reused.

## 4. KITTI dataset and class distribution

The project uses the **KITTI 3D Object Detection** dataset, not KITTI Tracking or
KITTI-360. Data include Velodyne point clouds, camera calibration, images, and
training annotations.

| Class | Class ID in OpenPCDet predictions |
|---|---:|
| Car | 1 |
| Pedestrian | 2 |
| Cyclist | 3 |

| Dataset partition | Number of frames | Purpose |
|---|---:|---|
| Training | 5,984 | Training and ground-truth augmentation database |
| Validation | 1,497 | Local labeled evaluation and research analysis |
| Total labeled frames | 7,481 | Original dataset before partition |
| Official test | 7,518 | Prediction export; public labels unavailable |

The split is unchanged from the original experiment. The preparation workflow
uses the fixed IDs in `configs/openpcdet/splits/train.txt` and `val.txt`, derived
from `results/baseline/validation_indices.pt`. The newest figure-generation log
explicitly confirms that the analyzed validation IDs match the original split.

Class imbalance is an important factor when comparing the three classes. The
following figures show the dataset label counts and class distribution, not
predicted detection counts.

![Class imbalance](figures/openpcdet/centerpoint_ap40_fp32/class_imbalance.png)
![Class distribution percentage](figures/openpcdet/centerpoint_ap40_fp32/class_distribution_percentage.png)

## 5. Experimental configuration

**Training configuration (OpenPCDet FP32 experiment)**

| Setting | Value |
|---|---:|
| Model | CenterPoint |
| Target epochs | 30 |
| Batch size | 2 (single GPU) |
| DataLoader workers | 4 |
| Optimizer | Adam OneCycle |
| Peak learning rate | `0.001` |
| Precision | FP32 |
| Detection classes | 3 |
| Evaluation confidence threshold | `0.01` |
| Diagnostic scene confidence threshold | `0.20` |
| Checkpoint selection | Labeled validation performance |

The peak learning rate is a OneCycle schedule parameter, not a constant learning
rate throughout training. FP32 is used because the initial AMP smoke experiment
showed non-finite loss, whereas the FP32 smoke run completed. Batch size 2 and
four workers improve GPU and input-pipeline utilization relative to the original
batch-size-1/two-worker setup. The learning rate is a stable experimental choice,
not a proven global optimum or a guarantee against overfitting.

**Voxelization and model configuration**

| Parameter | Value |
|---|---|
| Configuration | `configs/openpcdet/centerpoint_kitti_project.yaml` |
| Voxel size | `(0.05, 0.05, 0.1)` m |
| Point-cloud range | `(0, -40, -3, 70.4, 40, 1)` m |
| Input point features | 4 (x, y, z, intensity) |
| Feature-map stride | 8 |
| NMS IoU threshold | 0.2 |
| Augmentation | GT sampling, flip, rotation, scaling |

**Development hardware:** Windows 11, WSL2/Ubuntu 22.04, NVIDIA GeForce RTX 5070
(12 GB), Python 3.11, a CUDA 12.8-compatible PyTorch environment, and OpenPCDet
0.6-style source (the recorded build identified itself as `0.6.0+233f849`).

## 6. Detection results

The new results and charts below are from the OpenPCDet workflow, stored in
[`figures/openpcdet/centerpoint_ap40_fp32/`](figures/openpcdet/centerpoint_ap40_fp32/).
The figure-generation process successfully analyzed **1,497 of 1,497** validation
frames and confirmed identical validation IDs to the original experiment. The
original results in `figures/` are not used as the new model's measurements.

### 6.1 Official KITTI 3D AP_R40

The primary detection metric is AP_R40, obtained using OpenPCDet's KITTI evaluator.
The strict class-specific 3D and BEV IoU thresholds are 0.70 for Car and 0.50 for
Pedestrian and Cyclist. KITTI reports results by Easy, Moderate, and Hard difficulty
levels, derived from object image height, truncation, and occlusion.

![Official KITTI 3D AP40 by class and difficulty](figures/openpcdet/centerpoint_ap40_fp32/official_3d_ap40.png)

The chart is the generated official-protocol result for the project's labeled
validation split. The native evaluation log also reports BEV AP_R40, image-box AP
and AOS where supported. Use the strict AP_R40 rows for primary comparison, not
AP_R11, relaxed-IoU rows, or the custom stratified AP charts below.

The exact numeric AP_R40 scores are shown in the generated chart and evaluation
logs; they are not transcribed here without the underlying numeric output. The
validation split is project-specific, so these are **not KITTI leaderboard scores**
on the official hidden-label test set.

### 6.2 AP and recall by distance

The following custom diagnostic charts examine how detection changes with distance
from the LiDAR sensor, using bins 0–20 m, 20–40 m, 40–60 m, and 60 m or farther.
They help assess degradation as objects become more distant and harder to observe.

![AP by distance](figures/openpcdet/centerpoint_ap40_fp32/ap_by_distance.png)
![Recall by distance](figures/openpcdet/centerpoint_ap40_fp32/recall_by_distance.png)

### 6.3 AP and recall by LiDAR point density

Point count refers to the number of LiDAR returns within a ground-truth box.
The diagnostic bins are 0–5, 6–15, 16–50, and 51 or more points. These plots
separate sparse observations from well-observed objects.

![AP by points](figures/openpcdet/centerpoint_ap40_fp32/ap_by_points.png)
![Recall by points](figures/openpcdet/centerpoint_ap40_fp32/recall_by_points.png)

### 6.4 AP and recall by occlusion

The KITTI occlusion levels range from fully visible (0), partly occluded (1),
largely occluded (2), to unknown (3). The final category should not be interpreted
as a measured higher degree of occlusion.

![AP by occlusion](figures/openpcdet/centerpoint_ap40_fp32/ap_by_occlusion.png)
![Recall by occlusion](figures/openpcdet/centerpoint_ap40_fp32/recall_by_occlusion.png)

**Metric distinction.** Sections 6.2–6.4 use the project's custom, 101-point
interpolated AP and diagnostic recall, not the official KITTI AP_R40 evaluator.
They use class-aware 3D IoU matching and stratum-specific ground truth. The
handling of out-of-stratum detections, unmatched false positives, ignored labels,
and difficult objects differs from KITTI's official protocol. The fixed validation
split is necessary for fair comparison but does not by itself make different
metric definitions interchangeable. Recompute the original-model results with
the same diagnostic evaluator and bins before claiming numerical improvements.

### 6.5 Qualitative LiDAR detection results

Representative examples are selected from the actual validation predictions using
a diagnostic scene score threshold of 0.20, rather than reusing the original
handwritten model's selected frame IDs. Ground-truth and predicted 3D boxes are
shown according to the legend in each visualization.

#### Car detection — frame 003219

![Car example](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/car_example_003219.png)

#### Pedestrian detection — frame 006583

![Pedestrian example](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/pedestrian_example_006583.png)

#### Cyclist detection — frame 004384

![Cyclist example](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/cyclist_example_004384.png)

#### Multi-class scene — frame 004747

![Multi-class scene](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/multi_class_scene_004747.png)

#### Scene with the most missed objects — frame 001426

![Most missed objects](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/most_missed_objects_001426.png)

#### Scene with the most false positives — frame 002792

![Most false positives](figures/openpcdet/centerpoint_ap40_fp32/lidar_visualizations/most_false_positives_002792.png)

The last two scenes are examples of failure cases under the research script's
matching and score threshold, not necessarily the official KITTI evaluator's
highest-error frames. The selection metadata in `lidar_visualizations/selected_samples.csv`
records how to identify and reproduce the chosen examples.

## 7. Heading estimation results

Heading accuracy is evaluated on class-matched detections using the wrapped
absolute angular difference between predicted and ground-truth LiDAR yaw angles.
The mean and median angular errors describe the error distribution, while accuracy
within 5°, 10°, and 20° emphasizes tighter heading alignment.

![Mean and median heading error](figures/openpcdet/centerpoint_ap40_fp32/heading_error.png)
![Heading accuracy within 5°, 10°, and 20°](figures/openpcdet/centerpoint_ap40_fp32/heading_accuracy.png)

The heading results should be interpreted jointly with detection recall. Unmatched
objects are excluded from the orientation statistics, meaning strong heading
accuracy does not imply that all objects were detected. Directed heading errors
can also reflect front/back ambiguity, particularly for sparsely observed objects.
The numerical heading results are available in the generated figures and analysis
data; the old handwritten model's heading-error numbers are not reused here.

## 8. Training and validation performance

### 8.1 Training loss

![OpenPCDet training loss](figures/openpcdet/centerpoint_ap40_fp32/training_loss.png)

The FP32 one-epoch compatibility test (`smoke_ap40_fp32`) completed all 2,992
training batches (5,984 frames at batch size 2). Its final logged batch loss
was 7.057 and running mean training loss was 11.1. Epoch time was 12 minutes
53 seconds. This smoke run verified native model training, but is not the final
accuracy experiment.

A separate history-enabled run (`centerpoint_ap40_history`) recorded the following
late-epoch training summaries before the initial interruption:

| Epoch | Logged mean training loss | Final learning rate |
|---:|---:|---:|
| 17 | 3.85 | 0.0008214 |
| 18 | 3.72 | 0.0007500 |
| 19 | 3.60 | 0.0006710 |
| 20 | 3.47 | 0.0005869 |
| 21 | 3.33 | 0.0005000 |

The history indicates decreasing late-epoch training loss and the decay phase
of the OneCycle learning rate. These values are from the separate history run;
they should not be treated as the underlying points of the FP32 figure above.
The initial interruption occurred after the history recorded epoch 21; Section 19
explains resuming from the latest verified checkpoint.

### 8.2 Validation and inference performance

The FP32 validation evaluations generated predictions for the same 1,497 frames.
The native OpenPCDet detector recall and prediction-generation times reported for
the smoke run and the full FP32 experiment are summarized below:

| Metric | FP32 smoke (epoch 1) | FP32 full run (epoch 30) |
|---|---:|---:|
| Recall at 3D IoU 0.3 | 89.72% | 96.04% |
| Recall at 3D IoU 0.5 | 79.75% | 92.27% |
| Recall at 3D IoU 0.7 | 48.53% | 74.80% |
| Prediction-generation time per frame | 53.7 ms | 51.5 ms |

The reported recall values are higher for the full run, particularly at the
stricter 0.7 IoU threshold. This is consistent with improved box localization
as training progresses; these are comparisons between the reported smoke and
full-run results, not an isolated benchmarking experiment. Prediction-generation
time is the native evaluator's average per frame, not a separately measured
standalone real-time latency. These recall figures are class-agnostic native
detector statistics, not official class-specific AP_R40 or the custom stratified
recall metrics.

The smoke evaluation initially encountered a Numba compatibility issue after
prediction generation. The later successful figure output includes the official
3D AP40 chart, in addition to the research diagnostics.

The newer research-figure run completed all validation frames and produced the
AP_R40 and diagnostic charts in Section 6. The history collector records native
logs and any available validation metrics. OpenPCDet's standard workflow does not
compute a conventional per-epoch validation loss; the training-loss plot should
therefore be interpreted with checkpoint validation AP_R40, rather than assuming
an unrecorded validation-loss curve.

## 9. Discussion and limitations

**Observations**

- The workflow now uses native CenterPoint training and KITTI-compatible evaluation
  rather than the handwritten detection/optimization pipeline.
- The original validation IDs were preserved and every validation frame was analyzed,
  allowing consistent frame-level comparisons with the original baseline.
- The FP32 smoke experiment completed successfully, and the separate history-enabled
  run showed decreasing logged training loss through the recorded epoch 21.
- The diagnostic figures allow the analysis of range, sparsity, occlusion, and
  orientation to extend beyond a single aggregate AP score.
- Automatically selected false-positive and missed-object scenes provide concrete
  examples for investigating error modes alongside successful class-specific detections.

**Limitations**

- Official-protocol results are reported on the project's own held-out validation
  split, not on the official test server or the standard published training split.
- The custom diagnostic AP is not KITTI AP_R40. The original and new custom results
  require identical matching, bins, score filtering, and ignore handling for a fair comparison.
- The exact final numeric AP_R40, heading, and stratum results are not transcribed
  from the charts without the numeric evaluation logs or CSV files. Consult the
  generated result figures and the underlying recorded outputs.
- Class imbalance and low support in certain strata can make the individual metrics unstable.
- A decrease in training loss does not establish generalization or the absence of
  overfitting. Compare checkpoints using validation AP, especially Moderate 3D AP_R40.
- The checkpoint cadence and available metric history depend on the training run.
  Not every epoch necessarily has a saved checkpoint or official validation AP; no
  missing metrics are replaced by invented values.
- Throughput depends on GPU, sparse convolution build, storage, batch size, and
  evaluator configuration; results from one machine should not be generalized.
- This project focuses on 3D object detection, not multi-object tracking, and is
  not a production-ready autonomous-driving system.

## 10. Conclusion

The revised project integrates OpenPCDet's CenterPoint implementation into the
original KITTI research workflow, adding native 3D detection training, official-protocol
AP_R40 evaluation, and repeatable research visualization. It retains the original
fixed validation split and extends analysis beyond aggregate precision to distance,
point density, occlusion, heading, and representative detection scenes. The new
FP32 result figures cover the entire 1,497-frame validation set, with separate
per-epoch training logs available for monitored experiments.

Future work includes quantitative comparison with the handwritten baseline under
an identical evaluator, checkpoint selection based on held-out AP_R40, and improved
robustness to sparse, distant, and occluded objects with particular attention to
orientation and small-object detection.

## 11. Research figures and references

All new figure paths below are relative to
[`figures/openpcdet/centerpoint_ap40_fp32/`](figures/openpcdet/centerpoint_ap40_fp32/).
They correspond to the latest successful figure-generation output.

| Figure | What it shows |
|---|---|
| `official_3d_ap40.png` | Official-protocol KITTI 3D AP_R40 by class and difficulty |
| `training_loss.png` | Recorded OpenPCDet training loss |
| `ap_by_distance.png` | Custom AP by distance |
| `recall_by_distance.png` | Diagnostic recall by distance |
| `ap_by_points.png` | Custom AP by LiDAR point count |
| `recall_by_points.png` | Diagnostic recall by point count |
| `ap_by_occlusion.png` | Custom AP by occlusion |
| `recall_by_occlusion.png` | Diagnostic recall by occlusion |
| `heading_error.png` | Mean and median heading error on matched detections |
| `heading_accuracy.png` | Heading accuracy within 5°, 10°, and 20° |
| `class_imbalance.png` | Labeled objects per class |
| `class_distribution_percentage.png` | Percentage of labels per class |
| `lidar_visualizations/` | Six class-specific, multi-class, and failure-case scenes |

**References**

- Yin, T., Zhou, X., and Krähenbühl, P. [Center-based 3D Object Detection and Tracking](https://arxiv.org/abs/2006.11275), CVPR 2021.
- [KITTI Vision Benchmark Suite: 3D Object Detection](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php).
- [OpenPCDet official repository](https://github.com/open-mmlab/OpenPCDet).
- [OpenPCDet installation](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md).
- [OpenPCDet dataset preparation, training, and testing](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md).
- [OpenPCDet CenterPoint model configuration](https://github.com/open-mmlab/OpenPCDet/blob/master/tools/cfgs/waymo_models/centerpoint.yaml).
- [PyTorch installation](https://pytorch.org/get-started/locally/).

---

# Part II: Installation and Reproduction

## 12. Repository structure

Run commands from the project root, the directory containing `README.md`.
The following layout includes the OpenPCDet integration, original baseline,
and generated directories. The upstream checkout, raw KITTI data, checkpoints,
and generated results must be installed or created separately as needed.

```text
KITTI-centerpoint-tracking/
├── configs/
│   ├── kitti.yaml                          # Original model configuration
│   └── openpcdet/
│       ├── centerpoint_kitti_project.yaml   # Main OpenPCDet configuration
│       └── splits/
│           ├── train.txt
│           └── val.txt
├── data/kitti/
│   ├── training/{calib,image_2,label_2,velodyne}/
│   └── testing/{calib,image_2,velodyne}/
├── datasets/, models/, training/           # Legacy implementation
├── evaluation/                             # Legacy evaluation tools
├── figures/
│   ├── ...                                 # Original baseline figures
│   └── openpcdet/centerpoint_ap40_fp32/
│       ├── official_3d_ap40.png
│       ├── training_loss.png
│       ├── ap_by_*.png
│       ├── recall_by_*.png
│       ├── heading_*.png
│       ├── class_*.png
│       └── lidar_visualizations/
├── results/
│   ├── baseline/validation_indices.pt       # Original fixed split
│   └── openpcdet/                          # Generated inference/analysis
├── scripts/
│   ├── openpcdet_kitti.py                   # Check, prepare, train, test, infer
│   ├── openpcdet_analysis.py                # Legacy-compatible prediction export
│   ├── openpcdet_epoch_history.py            # Epoch-history collector
│   ├── openpcdet_plot_history.py             # Training-history figures
│   ├── openpcdet_visualize.py                # Individual detection visualizations
│   ├── openpcdet_research_figures.py         # Research plots and scene selection
│   └── ...                                 # Original training/evaluation scripts
├── OpenPCDet/                              # Upstream checkout (install separately)
│   ├── pcdet/
│   ├── tools/cfgs/kitti_models/
│   │   └── centerpoint_kitti_project.yaml   # Synced project configuration
│   ├── data/kitti_centerpoint_project/      # Generated data staging directory
│   └── output/kitti_models/centerpoint_kitti_project/
│       └── <run-tag>/
│           ├── ckpt/
│           ├── eval/
│           └── history/
├── tests/
├── README_LEGACY.md
└── README.md
```

Keep the old model and results intact. New OpenPCDet outputs are isolated from
legacy checkpoints and plotting paths.

## 13. Hardware and software requirements

- Linux or WSL2 with Ubuntu 22.04 (development setup).
- Python 3.11 in an isolated Conda environment: `centerpoint-openpcdet`.
- NVIDIA CUDA GPU; the development GPU is an RTX 5070 (Blackwell, 12 GB).
- A compatible CUDA-enabled PyTorch build, CUDA toolkit including `nvcc`, and
  GPU-capable `spconv`/`cumm` builds supporting the actual GPU architecture.
- Git, a C++ compiler, and build tooling for OpenPCDet's CUDA extensions.
- Sufficient storage for KITTI, generated GT database, checkpoints, and results.

Training and the native KITTI evaluation require a working CUDA environment.
The Windows NVIDIA driver supplies GPU access to WSL; do not replace it with a
Linux display driver inside WSL.

## 14. Clone the repository

On Windows, enter WSL first from PowerShell:

```powershell
wsl -d Ubuntu-22.04
```

Then, for a new checkout in the Ubuntu shell:

```bash
# Install Git in Ubuntu if not already present.
sudo apt update
sudo apt install -y git build-essential

git clone https://github.com/AL227git/KITTI-centerpoint-tracking.git
cd KITTI-centerpoint-tracking
```

For the existing Windows project, skip cloning it and change directory instead:

```bash
cd /mnt/c/Users/227/Documents/GitHub/KITTI-centerpoint-tracking
```

Clone OpenPCDet into the project root if it is not already installed:

```bash
git clone https://github.com/open-mmlab/OpenPCDet.git OpenPCDet
git -C OpenPCDet rev-parse HEAD
```

Record the exact upstream commit for reproducibility. The development logs identify
an OpenPCDet build ending in `233f849`; the latest upstream branch may differ.
Do not overwrite an existing, working checkout and its local compatibility fixes.

## 15. Install Python, PyTorch, and OpenPCDet

Use the existing working environment if available. Otherwise, install Conda in
WSL and create an isolated environment:

```bash
conda create -n centerpoint-openpcdet python=3.11 -y
conda activate centerpoint-openpcdet
python -m pip install --upgrade pip setuptools wheel ninja
```

Do not install the new packages into the original handwritten-model environment.
The commands are Linux/WSL commands, not native Windows PowerShell commands.

### CUDA and PyTorch

For the RTX 5070, use a Blackwell-compatible PyTorch wheel and matching CUDA
toolkit. One example compatible PyTorch/CUDA combination is:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128
```

Install the CUDA 12.8 toolkit using the appropriate NVIDIA WSL/Linux instructions,
then verify the compiler path. The following environment variables assume it is
installed at `/usr/local/cuda-12.8`; adjust them to match the installation.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4

nvidia-smi
which nvcc
nvcc --version
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))'
```

### Dependencies and sparse convolutions

```bash
python -m pip install PyYAML easydict tensorboardX tensorboard scikit-image \
  tqdm SharedArray scipy numba pyquaternion opencv-python-headless matplotlib gpustat
```

Install a mutually compatible `spconv` and `cumm` pair with CUDA and SM 12.0
support for Blackwell. Follow the relevant [spconv build instructions](https://github.com/traveller59/spconv#install)
and [Blackwell compatibility discussion](https://github.com/traveller59/spconv/issues/746).
The exact compatible binary/source-build combination depends on the GPU and
CUDA/PyTorch environment; do not blindly install an older CUDA 12.0 wheel. Pin the
working package versions after verifying the full model, and keep them for future
reproduction. The example PyTorch install above is not a complete lockfile for
the recorded experiment.

After the matching spconv/cumm installation:

```bash
cd OpenPCDet
python -m pip install -v --no-build-isolation -e .
cd ..
python scripts/openpcdet_kitti.py check
```

The `check` command verifies the model's required imports, CUDA kernels, sparse
convolution forward/backward, and rotated NMS. Resolve any errors before preparing
or training the dataset. See Section 23 for the compatibility issues encountered
in the development environment.

## 16. Download and prepare KITTI

Download the [KITTI Object Detection dataset](https://www.cvlibs.net/datasets/kitti/eval_3dobject.php):

- Velodyne point clouds (`velodyne/`)
- Calibration (`calib/`)
- Training labels (`label_2/`)
- Left color images (`image_2/`)

The image PNGs are required by the native KITTI loader for image dimensions and FOV
filtering even though the detector uses LiDAR input. Road planes are not required
for the supplied configuration. The testing directory is only required for
prediction export on the official unlabeled test set.

```bash
mkdir -p data/kitti/training/{calib,image_2,label_2,velodyne}
mkdir -p data/kitti/testing/{calib,image_2,velodyne}
```

Extract the dataset, preserving the matching file IDs (for example `000123.bin`,
`000123.txt`, and `000123.png`). Do not commit raw KITTI data or redistribute it
without appropriate permission.

```bash
python scripts/openpcdet_kitti.py prepare \
  --root data/kitti \
  --workers 4
```

The native OpenPCDet preparation creates metadata, ImageSets, and a **training-only**
ground-truth database for augmentation. It stages the dataset through symbolic
links, copies the project YAML into OpenPCDet, and preserves the original fixed
split. If preparation fails, resolve the underlying error and use `--rebuild`
when necessary. If configuration or dataset location changes, rebuild the metadata
rather than using incompatible generated artifacts.

## 17. Verify the dataset

```bash
DATA=OpenPCDet/data/kitti_centerpoint_project
wc -l "$DATA/ImageSets/train.txt" "$DATA/ImageSets/val.txt"
ls -lh "$DATA"
ls -ld "$DATA/gt_database"
```

Expected counts: 5,984 train, 1,497 validation (and 7,518 official test if installed).
Completed preparation should include the generated files:

```text
ImageSets/
kitti_infos_train.pkl
kitti_infos_val.pkl
kitti_infos_trainval.pkl
kitti_infos_test.pkl          # If official test data is present
kitti_dbinfos_train.pkl
gt_database/
prepared.json
```

The presence of `training/`, `testing/`, or even the info pickle files alone does
not prove successful preparation: the GT database and completion marker must also
exist. Inspect the last lines of the preparation log for failures.

```bash
python -m unittest discover -s tests -p test_openpcdet_integration.py -v
python scripts/openpcdet_kitti.py check
```

## 18. Train the model

### 18.1 One-epoch smoke test

```bash
conda activate centerpoint-openpcdet

# WSL GPU driver path for the Numba KITTI evaluator.
export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_kitti.py train \
  --epochs 1 --batch-size 2 --workers 4 --lr 0.001 \
  --tag smoke_ap40_fp32_check
```

Set `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` only for commands loading trusted,
locally created checkpoints (PyTorch 2.6+ checkpoint compatibility). Do not use
this option for files of unknown provenance. A fresh tag avoids overwriting an
existing smoke run.

The smoke test runs one full epoch of 2,992 batches, followed by native validation
where configured. Do not use `--amp` unless it has been tested for finite losses
with your software and GPU builds. The AMP smoke run initially produced Inf loss;
the FP32 smoke run finished with finite loss.

### 18.2 Full 30-epoch training with per-epoch history

Start a new tagged experiment (the reported figure run is preserved):

```bash
TAG=centerpoint_ap40_reproduction
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/$TAG

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_epoch_history.py \
  --run-dir "$RUN" \
  --batch-size 2 \
  --run \
  python scripts/openpcdet_kitti.py train \
    --epochs 30 \
    --batch-size 2 \
    --workers 4 \
    --lr 0.001 \
    --tag "$TAG"
```

Use `python scripts/openpcdet_kitti.py train --help` to inspect available flags for
checkpoint interval, retention, and evaluation. The history collector records
per-epoch native log summaries and TensorBoard information when available. It
can produce the history even when TensorBoard is not installed. Per-epoch training
history is independent of the checkpoint-save interval: the history-enabled run
initially saved numbered checkpoints every five epochs and `latest_model.pth`;
retaining every checkpoint requires an appropriate save interval and disk space.

Native validation at the end of training is useful for checking evaluator compatibility.
For overfitting analysis, evaluate multiple saved epochs with the same official AP_R40
protocol, compare validation Moderate 3D AP_R40 per class or their macro-average,
and select the desired checkpoint. A 30-epoch budget is not automatic early stopping.

## 19. Resume training

If training is interrupted, reuse the same run tag and training configuration;
OpenPCDet checkpoints include training state where saved by the native trainer.
For the history-enabled experiment:

```bash
TAG=centerpoint_ap40_history
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/$TAG

ls -lh "$RUN/ckpt"
tail -5 "$RUN/history/epoch_history.csv"
pgrep -af 'train.py|openpcdet_epoch_history.py' || true
```

Do not start a second training process for the same experiment. If no training is
running, verify the most recent trusted checkpoint, then resume explicitly:

```bash
CKPT=$(realpath "$RUN/ckpt/latest_model.pth")

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_epoch_history.py \
  --run-dir "$RUN" \
  --batch-size 2 \
  --run \
  python scripts/openpcdet_kitti.py train \
    --epochs 30 \
    --batch-size 2 \
    --workers 4 \
    --lr 0.001 \
    --tag "$TAG" \
    --ckpt "$CKPT"
```

If `latest_model.pth` is missing or incomplete, use the last valid numbered
checkpoint instead (e.g., `checkpoint_epoch_20.pth`). A time-based latest checkpoint
may be from a partially completed epoch; check the resumed start epoch and iteration
in the native log rather than inferring them solely from the history CSV.
`--epochs 30` is the target total number of epochs, not 30 additional epochs.
Do not change the architecture, split, batch size, or LR schedule during this resume.

## 20. Run inference

Use the checkpoint from the relevant trained run. The example below refers to the
FP32 figure experiment; change the tag and checkpoint filename to the actual saved
checkpoint if using a reproduction or history-enabled run.

```bash
TAG=centerpoint_ap40_fp32
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/$TAG
CKPT="$RUN/ckpt/checkpoint_epoch_30.pth"
ls -lh "$CKPT"

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_kitti.py infer \
  --split val --sample-id 003219 \
  --ckpt "$CKPT" \
  --output results/openpcdet/frame_003219
```

This exports the native predicted 3D boxes and KITTI-format detection records for
one validation frame. The sample ID must belong to the selected split. For PNG
visualizations of multiple frames, see Section 22.

## 21. Evaluate predictions

### 21.1 Official KITTI AP_R40 on the labeled validation split

```bash
TAG=centerpoint_ap40_fp32
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/$TAG
CKPT="$RUN/ckpt/checkpoint_epoch_30.pth"

export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_kitti.py test \
  --split val \
  --ckpt "$CKPT" \
  --tag "$TAG" \
  --batch-size 2 \
  --workers 4 \
  --eval-tag official_ap40_epoch30 \
  --no-text
```

The validation command produces predictions, then runs the native KITTI evaluator.
The low evaluation score threshold preserves more detections for the precision–recall
curve; `--no-text` avoids unnecessary per-frame text writes during local evaluation.
The `result.pkl` file retains predictions for later analysis. Change `--eval-tag`
for another evaluation of the same checkpoint rather than overwriting existing outputs.

Search the evaluation log for `AP_R40` and inspect the 3D and BEV rows for each class
and difficulty. AP_R40 uses 40 recall positions under KITTI's evaluation protocol;
it is not the same metric as custom AP101 or the native class-agnostic recall log.

### 21.2 Official unlabeled KITTI test split

Prepare the official testing data first, and then export predictions:

```bash
TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
python scripts/openpcdet_kitti.py test \
  --split test --ckpt "$CKPT" --tag "$TAG" \
  --batch-size 2 --workers 4 --eval-tag official_test
```

Do not use `--no-text` for official submission export. The test set has no public
3D ground-truth labels; this produces predictions for possible submission, not
local test AP scores. Do not use the test set to select hyperparameters.

### 21.3 Research diagnostics and regenerated figures

Use the same trusted OpenPCDet `result.pkl` from the official validation run; this
avoids repeating inference or introducing another detection decoder. Set the
result path from the evaluation that should be analyzed (check it exists):

```bash
RESULT="$RUN/eval/epoch_30/val/official_ap40_epoch30/result.pkl"
OUT=figures/openpcdet/$TAG
ls -lh "$RESULT"

python scripts/openpcdet_research_figures.py \
  --split val \
  --predictions "$RESULT" \
  --run-dir "$RUN" \
  --output "$OUT" \
  --scene-score 0.20 \
  --batch-size 2
```

If an existing evaluation used a different tag, locate its result with
`find "$RUN/eval" -name result.pkl` and set `RESULT` to the desired validation
checkpoint's file. The supplied figure-generation log confirms this workflow
completed all 1,497 frames and saved the exact PNGs shown in Part I.

The analysis generates custom AP/recall by distance, point count, and occlusion;
heading metrics; class distribution; training loss and available official AP40 charts;
and representative LiDAR detections and failure cases. The official AP40 chart requires
an available, successfully completed evaluation log for the corresponding run.
Do not use a test-set result file for analysis against validation labels.

The research script can also generate predictions directly from a trusted checkpoint
if a cached `result.pkl` is not available; inspect its options with `--help`.

## 22. View checkpoints and results

For a run tag such as `centerpoint_ap40_fp32` or `centerpoint_ap40_history`,
OpenPCDet stores outputs under:

```text
OpenPCDet/output/kitti_models/centerpoint_kitti_project/<run-tag>/
├── cfg and training log files
├── ckpt/
│   ├── checkpoint_epoch_5.pth       # Example retained numbered checkpoint
│   ├── ...
│   ├── checkpoint_epoch_30.pth     # When saved at final epoch
│   └── latest_model.pth            # If produced by native trainer
├── history/
│   ├── epoch_history.csv
│   ├── epoch_history.json
│   └── plots/                     # After plotting history
└── eval/
    └── epoch_30/val/<eval-tag>/
        ├── log_eval_*.txt
        ├── result.pkl
        └── final_result/data/     # Text results when enabled
```

| Output | Meaning |
|---|---|
| `checkpoint_epoch_N.pth` | Model and training state saved at epoch N |
| `latest_model.pth` | Most recent native saved training state, if available |
| `epoch_history.csv` / `.json` | Recorded loss, LR, timing, checkpoint/evaluation information |
| `log_eval_*.txt` | Official native KITTI evaluation results, including AP_R40 |
| `result.pkl` | Native predictions for each evaluated frame |
| `final_result/data/*.txt` | KITTI-format predictions when text export is enabled |
| `figures/openpcdet/<run-tag>/` | Generated research figures and analysis outputs |
| `lidar_visualizations/selected_samples.csv` | Automatically selected diagnostic frames |

### 22.1 Plot per-epoch training history

```bash
python scripts/openpcdet_plot_history.py --run-dir "$RUN"
column -s, -t < "$RUN/history/epoch_history.csv" | less -S
```

Use the history-enabled run directory when plotting that run. Training history can
be produced from native logs when TensorBoard is unavailable. Unrecorded validation
metrics remain missing rather than being treated as zero. Checkpoint selection
should be supported by official evaluation outputs, not training loss alone.

### 22.2 Generate additional qualitative detection PNGs

```bash
python scripts/openpcdet_visualize.py \
  --split val \
  --ckpt "$CKPT" \
  --trust-checkpoint \
  --count 20 \
  --score-threshold 0.30 \
  --seed 42 \
  --output results/openpcdet/visualizations/val
```

This is for additional sample-level PNG visualization. To reproduce the six
selected representative categories in Part I, use the research-figure workflow
from Section 21.3 instead. Refer to `--help` for the available split and cached
prediction options. Only load trusted local checkpoints or pickle files.

## 23. Troubleshooting

**`git` or `conda` is not recognized in PowerShell**

Enter WSL with `wsl -d Ubuntu-22.04`, then use Git and Conda installed in that
Linux environment. Activate `centerpoint-openpcdet` before running the scripts.

**`No such file or directory: /usr/local/cuda-12.8/bin/nvcc`**

Verify `which nvcc`, `nvcc --version`, and `torch.version.cuda`. The CUDA runtime
included with PyTorch is not a complete compiler toolkit. A previously installed
Ubuntu `nvcc` 11.5 is not the intended CUDA 12.8 toolkit. Install the matching
compiler toolkit, correct `CUDA_HOME` and `PATH`, and rebuild OpenPCDet's extensions.

**OpenPCDet import or sparse convolution failure**

Confirm the active environment and compatible PyTorch, CUDA, and spconv/cumm
builds for the actual GPU. Install missing package dependencies (`pyquaternion`,
OpenCV, etc.). The upstream package may import dataset classes unrelated to KITTI;
if an Argo2/Kornia TorchScript compatibility issue blocks KITTI, use a compatible
Kornia version or consistently disable the unused Argo2 import **and** its dataset
registry entry in the local checkout. Record any local changes and verify the KITTI
import before preparation:

```bash
python -c "from pcdet.datasets.kitti.kitti_dataset import create_kitti_infos; print('KITTI import successful')"
```

**`No completed preparation. Run the prepare command first.`**

Info files alone are insufficient. Check the ground-truth database, its metadata,
and `prepared.json`. Fix the reported error and rebuild preparation from the
project root if needed:

```bash
set -o pipefail
python scripts/openpcdet_kitti.py prepare \
  --root data/kitti --workers 4 --rebuild 2>&1 | tee prepare.log
```

If database creation fails after writing the info `.pkl` files, check the native
point-in-box CUDA/CPU extension and inspect the full traceback instead of manually
creating the completion marker.

**`Loss: inf`, NaN, or Inf warnings during AMP training**

Stop the unstable run, omit `--amp`, and start a fresh FP32 tag. Check that later
loss values are finite and that the model executes backward passes successfully.
Do not treat a run with non-finite loss as a validated trained model.

**`Weights only load failed` with PyTorch 2.6 or newer**

The native OpenPCDet checkpoint may contain training-state objects beyond tensors.
For a trusted checkpoint created locally by this experiment, prefix the relevant
training/evaluation command with `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1`. Never use
this workaround for untrusted downloaded checkpoints because full pickle loading
can execute arbitrary code. An evaluation loading error does not by itself require
retraining; verify the saved checkpoint and rerun evaluation.

**`CUDA_ERROR_NO_DEVICE` from Numba during KITTI AP evaluation on WSL**

OpenPCDet training and Numba's rotated-IoU evaluator use different CUDA paths.
Verify Numba is using WSL's GPU driver library:

```bash
export NUMBA_CUDA_DRIVER=/usr/lib/wsl/lib/libcuda.so.1
export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python -c 'from numba import cuda; print(cuda.is_available()); print(cuda.get_current_device())'
```

If Numba finds the device but fails to compile the evaluator, check the installed
Numba/CUDA versions and the OpenPCDet `kitti_object_eval_python/rotate_iou.py`
implementation for compatibility. Preserve the evaluator's mathematical behavior;
verify and document any local compatibility patch before reporting AP_R40. A failure
at this stage can occur after inference is complete and does not necessarily
invalidate the model checkpoint.

**`This run already contains checkpoints. Use --ckpt to resume or choose a new --tag.`**

Use Section 19 to resume with an explicit same-run checkpoint, or choose a new
experiment tag for fresh training. Never remove an existing run just to clear this
message.

**`TensorBoard unavailable` or `gpustat: not found`**

Install the optional packages if needed. The history collector can use native log
summaries without TensorBoard. `gpustat` is for logging GPU statistics and its
absence does not by itself prevent training.

**Training is slow or GPU memory is insufficient**

Use the recorded stable batch size 2 and four workers as a starting point. Reduce
batch size to 1 when memory is insufficient. Monitor data time versus forward time
in native logs. For I/O bottlenecks on WSL, consider moving a working copy of the
repository and dataset to the Linux filesystem; update staging paths accordingly.
Changes in voxel size or range require compatible preprocessing and a new experiment.

**Validation AP does not improve**

Examine per-epoch losses and multiple held-out AP_R40 evaluations. Check per-class
imbalance, sparse/distant detections, and calibration. Avoid selecting hyperparameters
from the hidden-label test set. Use a fresh run tag when changing learning rate or
other substantive settings.

**Figures do not appear on GitHub**

The Markdown links in Part I point to the exact new PNG filenames reported by the
successful `centerpoint_ap40_fp32` generation run. Commit those PNGs and their
relative directory structure with the updated README (only if redistribution is
permitted). If you regenerate results for a different run tag, update the figure
links, reported results, and checkpoint provenance together. Do not substitute
legacy PNGs for the new model's results.
