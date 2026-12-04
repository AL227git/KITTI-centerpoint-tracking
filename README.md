# Independent CenterPoint for KITTI

A from-scratch implementation of a LiDAR-based 3D object detector for the KITTI Object Detection benchmark.

The project implements a CenterPoint-style detection pipeline, including KITTI data ingestion, coordinate transformations, voxelization, voxel feature encoding, BEV feature extraction, object detection, target assignment, loss computation, training, validation, and KITTI-format evaluation.

The primary research objective is to improve 3D detection performance, particularly **Car Average Precision (AP)**, through controlled architecture and training experiments.

---

## 1. Development Environment

The project is developed using the following environment:

| Component | Configuration |
|---|---|
| Operating system | Windows 11 + WSL2 |
| Linux distribution | Ubuntu 22.04 |
| GPU | NVIDIA GeForce RTX 5070 (12 GB) |
| NVIDIA driver | 577.02 |
| Python | 3.11 |
| PyTorch | 2.x |
| CUDA wheel | CUDA 12.8 |
| IDE | Visual Studio Code |
| Environment | Conda: `centerpoint311-env` |

Activate the Conda environment:

```bash
conda activate centerpoint311-env
```

Verify PyTorch and GPU availability:

```bash
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Unavailable')"
```

**Note:** The CUDA version displayed by `nvidia-smi` represents the maximum CUDA version supported by the installed driver. A separate Linux NVIDIA display driver should not be installed inside WSL.

---

## 2. KITTI Dataset

This project uses the KITTI 3D Object Detection dataset, not KITTI-360.

The expected directory structure is:

```text
data/
└── kitti/
    └── training/
        ├── image_2/
        ├── label_2/
        ├── calib/
        └── velodyne/
```

The dataset loader supports:

- KITTI frame discovery and file validation.
- Velodyne `.bin` point-cloud loading.
- KITTI `label_2` annotation parsing.
- Calibration file parsing.
- Camera-to-LiDAR coordinate transformations.
- Point-cloud and annotation loading.

The official KITTI test split does not provide public 3D labels. The original benchmark split should be preserved for eventual benchmark evaluation and submission.

---

## 3. Project Structure

```text
CenterPoint-KITTI/
│
├── checkpoints
│   ├── car_v3
│   ├── voxel40000
│   └── voxel60000
├── configs
│   └── kitti.yaml
├── data
│   └── kitti
│       ├── testing
│       │   ├── calib
│       │   ├── image_2
│       │   └── velodyne
│       ├── training
│       │   ├── calib
│       │   ├── image_2
│       │   ├── label_2
│       │   └── velodyne
│       ├── voxel_cache_40000
│       └── voxel_cache_60000
├── datasets
│   ├── calibration.py
│   ├── kitti_dataset.py
│   ├── kitti_labels.py
│   └── transforms.py
├── evaluation
│   ├── bev_metrics.py
│   ├── efficiency.py
│   ├── heading_metrics.py
│   ├── kitti_eval.py
│   ├── metrics.py
│   ├── split.py
│   ├── stratified_eval.py
│   └── tracking_metrics.py
├── figures
│   └── lidar_visualizations
├── models
│   ├── centerpoint.py
│   ├── backbone.py
│   ├── bev_backbone.py
│   ├── voxelization.py
│   ├── voxel_encoder.py
│   └── center_head.py
├── results
│   ├── analysis
│   ├── baseline
│   ├── dataset
│   ├── evaluation
│   ├── experiments
│   ├── predictions
│   └── training
├── scripts
│   ├── train.py
│   ├── inference.py
│   ├── evaluate.py
│   ├── visualize.py
│   └── check_dataset.py
├── tests
└── training
│   ├── targets.py
│   ├── loss.py
│   └── trainer.py
│
├── README.md
└── pyproject.toml
```

---

## 4. Coordinate Systems

The project uses KITTI Velodyne coordinates:

| Axis | Direction |
|---|---|
| X | Forward |
| Y | Left |
| Z | Up |

KITTI camera coordinates use:

| Axis | Direction |
|---|---|
| X | Right |
| Y | Down |
| Z | Forward |

Calibration transformations are implemented in:

```text
datasets/calibration.py
```

The target-generation pipeline converts KITTI camera-coordinate 3D bounding boxes into LiDAR coordinates.

The box representation uses:

- Dimensions: length, width, height.
- Position: LiDAR geometric center.
- Heading: LiDAR yaw convention.

Coordinate and heading conventions must remain consistent across target generation, prediction decoding, and KITTI evaluation.

---

## 5. Detector Architecture

The main detector is implemented in:

```text
models/centerpoint.py
```

The model follows a CenterPoint-style LiDAR detection architecture.

### Processing pipeline

1. **Voxelization**
   - Converts raw LiDAR point clouds into voxels.
   - Supports configurable maximum voxel counts.
   - Supports cached voxelization to reduce repeated preprocessing.

2. **Voxel Feature Encoding**
   - Extracts feature representations from points within each voxel.

3. **Voxel-to-BEV Backbone**
   - Projects voxel features into a bird's-eye-view representation.
   - Aggregates spatial features using voxel coordinates.

4. **BEV Backbone**
   - Extracts spatial features using convolutional and residual feature processing.

5. **Center Head**
   - Predicts object center heatmaps.
   - Predicts bounding-box position, dimensions, and rotation.

### Detection classes

The detector supports three KITTI classes:

| Class | Class ID |
|---|---:|
| Car | 0 |
| Pedestrian | 1 |
| Cyclist | 2 |

---

## 6. Voxelization Configuration

The current training configuration uses:

| Parameter | Value |
|---|---|
| Voxel size | `(0.05, 0.05, 0.1)` |
| Point cloud range | `(-1, -40, -3, 70.4, 40, 1)` |
| Maximum points per voxel | `5` |
| Maximum voxels | `60,000` |
| Input point features | `4` |

Voxelization is implemented in:

```text
models/voxelization.py
```

### Voxel cache

Cached voxelization is used to avoid repeating voxel preprocessing during training.

Default cache location:

```text
data/kitti/voxel_cache_60000/
```

The cache must match the voxelization configuration. If voxel size, point cloud range, maximum points, or other voxelization settings change, verify the cache metadata or rebuild the cache.

Changes to the model architecture alone do not require rebuilding the voxel cache.

---

## 7. Training Pipeline

The main training script is:

```text
scripts/train.py
```

It manages the complete training and validation process.

### Training features

- Training and validation dataset construction.
- Fixed validation split loading.
- Cached voxelization.
- Model initialization.
- CenterPoint target generation.
- Heatmap and bounding-box regression losses.
- FP32 training.
- Gradient clipping.
- Validation loss computation.
- KITTI AP evaluation.
- Learning-rate scheduling.
- Best-checkpoint selection.
- Per-epoch checkpoint saving.
- CSV training history logging.
- Early stopping.

### Training and validation split

The fixed validation indices are stored in:

```text
results/baseline/validation_indices.pt
```

The split is loaded using:

```python
get_validation_split(...)
```

Training and validation samples are kept separate.

The same validation subset is used throughout training to ensure consistent AP comparisons between epochs and experiments.

### Loss functions

Loss computation is implemented in:

```text
training/loss.py
```

The loss includes:

- Focal heatmap loss.
- Masked bounding-box regression loss.
- Height regression loss.
- Dimension regression loss.
- Rotation similarity loss.

Training and validation losses are recorded independently.

### Training configuration

The current recommended experiment configuration is:

| Parameter | Value |
|---|---:|
| Maximum epochs | 30 |
| Batch size | 1 |
| Learning rate | `3e-5` |
| Optimizer | AdamW |
| Weight decay | `5e-4` |
| Gradient clipping | `1.0` |
| Maximum voxels | 60,000 |
| DataLoader workers | 2 |
| Precision | FP32 |
| AP evaluation frequency | Every epoch |
| Early stopping patience | 5 |
| Minimum AP improvement | 0.001 |

The learning-rate scheduler uses `ReduceLROnPlateau` and monitors Car AP.

Checkpoint selection prioritizes Car AP, using mAP as a tie-breaker.

**Early stopping:** Training may stop before epoch 30 if Car AP does not improve sufficiently. Therefore, 30 is the maximum epoch count, not a guarantee that all 30 epochs will complete.

---

## 8. Running Training

Navigate to the project root:

```bash
cd /mnt/c/Users/227/Desktop/CenterPoint-KITTI
```

Activate the environment:

```bash
conda activate centerpoint311-env
```

Check the required dataset, voxel cache, and validation split:

```bash
test -d data/kitti || echo "KITTI dataset missing"
test -d data/kitti/voxel_cache_60000 || echo "Voxel cache missing"
test -f results/baseline/validation_indices.pt || echo "Validation split missing"
```

Check Python syntax:

```bash
python -m py_compile \
    models/backbone.py \
    models/bev_backbone.py \
    models/centerpoint.py \
    training/loss.py \
    training/targets.py \
    scripts/train.py
```

Start a fresh training experiment:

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
    --voxel-cache data/kitti/voxel_cache_60000 \
    --split-file results/baseline/validation_indices.pt \
    --patience 5 \
    --min-delta 0.001 \
    --eval-ap-every 1
```

Do not provide the `--checkpoint` argument when starting a fresh experiment.

To resume a compatible AP-monitored experiment, provide the latest checkpoint:

```bash
--checkpoint checkpoints/car_v3/centerpoint_last.pth
```

---

## 9. Checkpoint Management

All checkpoints for the Car-focused experiment are stored in:

```text
checkpoints/car_v3/
```

### Checkpoint naming convention

```text
checkpoints/
└── car_v3/
    ├── centerpoint_1.pth
    ├── centerpoint_2.pth
    ├── centerpoint_3.pth
    ├── ...
    ├── centerpoint_30.pth
    ├── centerpoint_best.pth
    ├── centerpoint_last.pth
    ├── training_history.csv
    └── ap_evaluations/
        ├── epoch_001/
        ├── epoch_002/
        └── ...
```

### Checkpoint descriptions

| File | Description |
|---|---|
| `centerpoint_1.pth` | Completed epoch 1 |
| `centerpoint_2.pth` | Completed epoch 2 |
| `centerpoint_N.pth` | Completed epoch N |
| `centerpoint_best.pth` | Checkpoint with the best Car AP |
| `centerpoint_last.pth` | Most recently completed epoch |
| `training_history.csv` | Training, validation, AP, and learning-rate history |

Each epoch checkpoint stores:

- Epoch number.
- Model state.
- Optimizer state.
- Scheduler state.
- Training loss.
- Validation loss.
- Car AP.
- Pedestrian AP.
- Cyclist AP.
- mAP.
- Best Car AP.
- Early-stopping counter.
- Training arguments.

Checkpoint saving uses atomic file replacement to reduce the risk of incomplete checkpoint files.

Inspect saved checkpoints:

```bash
ls -lh checkpoints/car_v3/*.pth
```

---

## 10. Training History and Metrics

Training history is stored in:

```text
checkpoints/car_v3/training_history.csv
```

The CSV records:

| Column | Description |
|---|---|
| `epoch` | Completed epoch |
| `train_loss` | Average training loss |
| `val_loss` | Average validation loss |
| `car_ap` | Car AP |
| `pedestrian_ap` | Pedestrian AP |
| `cyclist_ap` | Cyclist AP |
| `map` | Mean AP |
| `learning_rate` | Learning rate |
| `best_car_ap` | Best Car AP so far |
| `epochs_without_improvement` | Early-stopping counter |
| `minutes` | Epoch duration |

AP is evaluated every epoch when using:

```bash
--eval-ap-every 1
```

AP evaluation outputs are stored in:

```text
checkpoints/car_v3/ap_evaluations/
```

Training and validation losses are recorded for every completed epoch, regardless of AP evaluation frequency.

View the training history:

```bash
cat checkpoints/car_v3/training_history.csv
```

Display it in aligned columns:

```bash
column -s, -t < checkpoints/car_v3/training_history.csv | less -S
```

---

## 11. Evaluation and Inference

Prediction decoding is implemented in:

```text
scripts/inference.py
```

The training script uses:

```python
decode_predictions(...)
evaluate_kitti(...)
```

KITTI evaluation is implemented in:

```text
evaluation/kitti_eval.py
```

The fixed validation subset is used for consistent experiment comparisons.

When comparing experiments, maintain the same:

- Validation indices.
- Evaluation configuration.
- Class definitions.
- Bounding-box coordinate conventions.
- IoU thresholds.
- KITTI difficulty settings.

AP values from different validation subsets should not be treated as directly comparable.

---

## 12. Experiment Management

Follow these rules when conducting experiments:

1. Use a separate output directory for each experiment.
2. Do not overwrite an existing experiment's `training_history.csv`.
3. Do not mix checkpoints from different model architectures.
4. Start a fresh experiment when changing incompatible model architecture parameters.
5. Use `centerpoint_best.pth` for inference with the best validation performance.
6. Use `centerpoint_last.pth` to resume a compatible training run.
7. Keep the validation split fixed when comparing experiments.
8. Keep the voxel cache consistent with the voxelization configuration.
9. Preserve the original KITTI test split for eventual benchmark evaluation.
10. Record architecture and training configuration changes between experiments.

Architecture changes, such as modifying the BEV backbone, can make older checkpoints incompatible with the updated model.

---

## 13. Development Status

| Component | Status |
|---|---|
| KITTI dataset ingestion | Implemented |
| Velodyne point-cloud loading | Implemented |
| Calibration parsing | Implemented |
| Camera/LiDAR transformations | Implemented |
| KITTI label parsing | Implemented |
| LiDAR box target conversion | Implemented |
| Voxelization | Implemented |
| Cached voxelization | Implemented |
| Voxel feature encoding | Implemented |
| BEV backbone | Implemented |
| CenterPoint-style detection head | Implemented |
| Heatmap and regression losses | Implemented |
| Training loop | Implemented |
| Fixed training/validation split | Implemented |
| Validation loss tracking | Implemented |
| KITTI AP evaluation integration | Implemented |
| Per-epoch checkpoints | Implemented |
| Best and latest checkpoints | Implemented |
| Training history CSV | Implemented |
| Video sequence inference | Not yet integrated |

---

## 14. Performance Objectives

The primary objective is to improve KITTI 3D detection performance, especially for the Car class.

Experiments are evaluated using:

- Car AP.
- Pedestrian AP.
- Cyclist AP.
- Overall mAP.
- Training loss.
- Validation loss.

A lower training loss does not necessarily indicate better detection AP.

Car AP on the fixed validation subset is the primary checkpoint-selection metric.

No architecture or training configuration can guarantee an AP increase. Improvements must be verified through consistent validation and evaluation.

---

## 15. Useful Commands

**Navigate to the project:**

```bash
cd /mnt/c/Users/227/Desktop/CenterPoint-KITTI
```

**Activate the environment:**

```bash
conda activate centerpoint311-env
```

**Check GPU availability:**

```bash
nvidia-smi
```

**Check checkpoint files:**

```bash
ls -lh checkpoints/car_v3/
```

**View training history:**

```bash
cat checkpoints/car_v3/training_history.csv
```

**Compile the training script:**

```bash
python -m py_compile scripts/train.py
```

**Run tests:**

```bash
pytest
```

---

## Project Goal

Build a reproducible, independently implemented CenterPoint-style 3D object detector for KITTI.

The project prioritizes correct coordinate transformations, reliable training and evaluation, consistent experiment management, and measurable improvements in Car detection performance through controlled architecture and training experiments.