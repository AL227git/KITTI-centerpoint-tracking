# CenterPoint on KITTI — OpenPCDet integration

This revision uses the **official [OpenPCDet](https://github.com/open-mmlab/OpenPCDet)**
framework for 3D LiDAR object detection on KITTI Object Detection. It preserves
the original project, figures, results, and handwritten model for research comparison.
The old reproduction guide is in [README_LEGACY.md](README_LEGACY.md).

The new workflow calls OpenPCDet for dataset preprocessing/augmentation, voxelization,
sparse 3D backbone, BEV backbone, CenterHead targets/losses, training, box decoding,
GPU NMS, and KITTI-format evaluation. It does not call the handwritten model or use
its weights. The supplied archive contains no KITTI images/point clouds, trained
OpenPCDet checkpoints, or upstream repository checkout; install those separately.

## 1. Where to put the files

**Recommended:** extract this updated archive beside your existing project, or merge
its top-level `KITTI-centerpoint-tracking-main/` folder into your existing project
root. Do not delete your existing `data/kitti`, `checkpoints`, or `results`.
Do not put the new source inside `models/` or replace upstream model classes.

If merging only the new code, copy these paths relative to your original project root:

- `configs/openpcdet/centerpoint_kitti_project.yaml`
- `configs/openpcdet/splits/train.txt` and `val.txt`
- `scripts/openpcdet_kitti.py` (prepare/check/train/test/infer)
- `scripts/openpcdet_analysis.py` (optional compatibility export/analysis)
- `tests/test_openpcdet_integration.py` (CPU tests)
- `README.md`, `README_LEGACY.md`, and optionally the updated `.gitignore`

Expected layout after setup:

```text
KITTI-centerpoint-tracking-main/
├── configs/
│   ├── kitti.yaml                         # legacy
│   └── openpcdet/
│       ├── centerpoint_kitti_project.yaml  # edit this for the new experiment
│       └── splits/{train,val}.txt
├── scripts/
│   ├── openpcdet_kitti.py                  # new entry point
│   ├── openpcdet_analysis.py
│   └── train.py, inference.py, ...        # original baseline only
├── data/kitti/
│   ├── training/{velodyne,calib,label_2,image_2}/
│   └── testing/{velodyne,calib,image_2}/   # optional until official test
├── OpenPCDet/                            # clone the upstream repository here
│   ├── data/kitti_centerpoint_project/    # generated; links to your dataset
│   ├── pcdet/
│   ├── tools/cfgs/kitti_models/centerpoint_kitti_project.yaml  # generated
│   └── output/kitti_models/centerpoint_kitti_project/
├── models/, training/, datasets/, evaluation/ # original baseline and research metrics
├── results/
└── README.md
```

The launcher always runs the upstream tools from the appropriate working directory.
The preparation command copies the YAML into the upstream checkout and creates a
separate data staging directory with symlinks, so neither your original data nor
OpenPCDet's default KITTI ImageSets are overwritten.

## 2. Install OpenPCDet (Linux/WSL2)

Use the WSL2 Ubuntu shell or native Linux with an NVIDIA CUDA GPU. In the original
README you list an RTX 5070 (12 GB), WSL2, and CUDA 12.8. The commands below are for
that setup; use a clean environment rather than changing your working legacy one.

From the project root:

```bash
git clone https://github.com/open-mmlab/OpenPCDet.git OpenPCDet
git -C OpenPCDet rev-parse HEAD  # record this commit with each experiment
python3.11 -m venv .venv-openpcdet
source .venv-openpcdet/bin/activate
python -m pip install --upgrade pip wheel setuptools ninja
nvidia-smi
nvcc --version
```

If Python 3.11 is unavailable, install it and its venv package or use an equivalent
Python 3.11 conda environment. Install the CUDA **toolkit** (including nvcc), not
just the PyTorch runtime. For WSL2 use the Windows NVIDIA driver and Linux CUDA
toolkit; do not replace the WSL GPU driver with a Linux display driver.

### RTX 5070 / CUDA 12.8

The RTX 50 series uses Blackwell (compute capability 12.0). Use a Blackwell-enabled
PyTorch wheel and matching toolkit. For example:

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install "numpy==1.26.4" "numba" "llvmlite" "PyYAML" easydict tensorboardX scikit-image tqdm SharedArray scipy opencv-python
export CUDA_HOME=/usr/local/cuda-12.8   # adjust if nvcc is elsewhere
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS=4
```

**Important — spconv/cumm are the main hardware-dependent blocker.**
OpenPCDet's voxel CenterPoint requires a GPU-capable spconv 2.x build. The official
spconv installation matrix does not list native sm_120 support in its older CUDA
12.0 wheels: installing `spconv-cu120` blindly on RTX 5070 is not a validated
solution. Use a compatible CUDA 12.8/sm_120 build of both cumm and spconv
(the source-build guidance is linked below), or a compatible CUDA GPU/environment.
Remove conflicting CPU/other-CUDA spconv and cumm packages in this new environment
before installing the matching pair. Do not proceed until the diagnostic below passes.

- Official [spconv install / source compilation](https://github.com/traveller59/spconv#install).
- Blackwell-specific [spconv compatibility issue #746](https://github.com/traveller59/spconv/issues/746),
  with source-build reports and discussion, including a
  [community CUDA 12.8 build reference](https://github.com/davidzha712/spconv-blackwell-cu128).
  These are community workarounds, not verified by this project; review source/build
  instructions before executing them. A working sparse-convolution training/backward
  pass is required, not merely successful imports.
- [PyTorch Blackwell support](https://pytorch.org/blog/pytorch-2-7/).
- Follow [OpenPCDet installation](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/INSTALL.md)
  for its dependencies and toolkit compatibility.

After installing the compatible spconv/cumm pair:

```bash
cd OpenPCDet
python -m pip install -v --no-build-isolation -e .
cd ..
python scripts/openpcdet_kitti.py check
```

The check tests OpenPCDet imports, CUDA, sparse convolution forward/backward and
rotated GPU NMS. A successful result is a necessary preflight; actual full
CenterPoint training and KITTI evaluation are the next checks. If installing the
latest OpenPCDet master in a newer PyTorch environment fails to compile, consult
the upstream issue tracker for the relevant compiler/API error. The launcher
targets the upstream 0.6-style API as found on master, not an arbitrary fork.

**Different/familiar hardware:** on older CUDA GPUs such as Ampere/Ada, a compatible
PyTorch/CUDA 11.8 environment and `pip install spconv-cu118` is an alternative
based on the spconv install matrix. Match the local toolkit, PyTorch wheel,
spconv/cumm, driver and GPU architecture; don't use this CUDA 11.8 option on RTX 5070.

## 3. Prepare KITTI

Download the [KITTI 3D Object Detection dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d):
Velodyne point clouds, camera 2 images, calibration, training labels. Arrange the
directories as shown in section 1. Image PNGs are needed for the upstream KITTI
loader (image dimensions and camera FOV), even though the model inputs are LiDAR.
No road planes are required because the config disables road-plane GT sampling.

This is KITTI Object Detection, not KITTI Tracking sequence-format data or KITTI-360.
The original saved `results/baseline/validation_indices.pt` contains exactly 7,481
training-frame IDs and 1,497 validation indices. The new text files are extracted
from it without changing the split: 5,984 train, 1,497 validation. No train/val
overlap. The original order of validation IDs is retained.

```bash
python scripts/openpcdet_kitti.py prepare --root data/kitti --workers 4
```

For a dataset elsewhere, supply an absolute path. To use an existing OpenPCDet
checkout pass `--pcdet /path/to/OpenPCDet` **before** the command:

```bash
python scripts/openpcdet_kitti.py --pcdet /path/to/OpenPCDet prepare --root /path/to/kitti
```

The prepare command verifies the original split and all required files, writes
ImageSets, calls OpenPCDet's `create_kitti_infos` and creates a **train-only**
GT database. It supports training-only downloads; if testing/ is added later,
rerun with `--rebuild`. It will refuse mismatching/missing frame IDs rather than
silently change the research split. Re-run with `--rebuild` after changing the YAML.
If you relocate your dataset and the old staging symlink points elsewhere, move
the generated staging directory aside and run prepare again. No raw data is copied.

Outputs under `OpenPCDet/data/kitti_centerpoint_project/` include:
`ImageSets/`, `kitti_infos_train.pkl`, `kitti_infos_val.pkl`,
`kitti_infos_trainval.pkl`, `kitti_infos_test.pkl`, `kitti_dbinfos_train.pkl`,
`gt_database/`, and `prepared.json`.

## 4. Train CenterPoint

First run the included CPU integration checks, then a separate one-epoch GPU run
(the latter processes the full training split and also tests real model/evaluator
compatibility; it is not an accuracy comparison):

```bash
python -m unittest discover -s tests -p test_openpcdet_integration.py -v

CUDA_VISIBLE_DEVICES=0 python scripts/openpcdet_kitti.py train \
  --epochs 1 --batch-size 1 --workers 2 --tag smoke
```

Full training from scratch, using a fresh tag:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/openpcdet_kitti.py train \
  --epochs 30 --batch-size 1 --workers 2 --tag centerpoint_kitti
```

The YAML is adapted from OpenPCDet's Waymo-style voxel CenterPoint config for
the KITTI data contract. It uses:
- 3 classes: Car, Pedestrian, Cyclist (one head per class).
- KITTI front-facing/FOV LiDAR inputs, x/y/z/intensity; range
  `[0, -40, -3, 70.4, 40, 1]` metres, voxel size `[0.05, 0.05, 0.1]` m.
- MeanVFE, VoxelResBackBone8x, HeightCompression, BaseBEVBackbone, CenterHead.
- Downsampling/feature map stride 8; 8 regression codes (center xy, center z, dimensions,
  cosine/sine yaw). KITTI does not supply velocity; no velocity prediction.
- Train-only GT sampling, flip/rotation/scaling; Adam one-cycle (peak LR 0.001),
  30 epochs, batch size 1 per GPU, FP32 native training, NMS IoU 0.2 and score
  threshold 0.1. These are starting settings, not tuned or benchmark-validated.

OpenPCDet writes checkpoint files by epoch and evaluates the last epoch (where
supported by its train entry point). Use a new tag for each new run. The new
configuration differs from the old manual model in range, FOV filtering,
backbone stride, augmentation, optimizer and decoding, and should be trained
from scratch. Use the same split and evaluation definition for fair comparison.

Checkpoints:
```text
OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_kitti/ckpt/
    checkpoint_epoch_1.pth
    ...
    checkpoint_epoch_30.pth
```

Inspect saved logs, TensorBoard files, and validation evaluation logs in the run
directory. The launcher keeps up to 30 checkpoints by default (`--keep 5` for
less disk use). If memory runs out, keep batch size 1, reduce workers, and consider
lower voxel limits/coarser voxel size as a *new* experiment after editing the YAML
and rebuilding preparation. Do not report the smoke model as a trained result.

### Resume (same experiment and same architecture)

```bash
python scripts/openpcdet_kitti.py train --tag centerpoint_kitti \
  --epochs 30 --batch-size 1 --workers 2 \
  --ckpt OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_kitti/ckpt/checkpoint_epoch_10.pth
```

`--epochs 30` is the target total epoch count, not 30 additional epochs.
Use only a genuine checkpoint from the same OpenPCDet experiment and same
configuration. Original manually written model checkpoints cannot be loaded into
this architecture directly.

## 5. Test and evaluate the trained model

Set the path to the checkpoint you actually trained:

```bash
CKPT=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_kitti/ckpt/checkpoint_epoch_30.pth

python scripts/openpcdet_kitti.py test --split val --tag centerpoint_kitti \
  --ckpt "$CKPT" --batch-size 1 --workers 2 --eval-tag official
```

This evaluates on the same labeled 1,497 validation frames. OpenPCDet writes KITTI
AP_R40 and other available 3D/BEV/2D/AOS/recall metrics to its evaluation log.
Choose the best checkpoint on validation, not on official test. Because this is the
project's original split, the metrics are not directly comparable to results on
the usual published KITTI train/val split.

Expected output:
```text
OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_kitti/
└── eval/epoch_30/val/official/
    ├── log_eval_*.txt
    ├── result.pkl
    └── final_result/data/000xxx.txt (official KITTI camera label format)
```

For a different checkpoint or rerun, use a different `--eval-tag` if the target
folder already exists. To evaluate an earlier checkpoint, change `CKPT` above.

### Official unlabeled test split

After downloading `testing/` and preparing it, run:

```bash
python scripts/openpcdet_kitti.py test --split test --tag centerpoint_kitti \
  --ckpt "$CKPT" --batch-size 1 --workers 2 --eval-tag official
```

The official test set does not have publicly available 3D annotations; predictions
are exported beneath `eval/epoch_30/test/official/final_result/data/` for possible
KITTI submission. Local AP is available only on the labeled validation split.

### Single-frame inference

```bash
python scripts/openpcdet_kitti.py infer --split val --sample-id 006002 \
  --ckpt "$CKPT" --output results/openpcdet/frame_006002
```

This uses the same model, preprocessing and native KITTI conversion as full
evaluation; it writes a KITTI-format text file and `result.pkl` without requiring
an interactive GUI. The frame must belong to the requested split.

## 6. Preserve your existing research analysis (optional)

The old evaluation functions expect LiDAR center coordinates and 9-field text
records, not OpenPCDet's official KITTI camera-coordinate 16-field records.
The new optional converter uses native `boxes_lidar`, scores and class names
from OpenPCDet's `result.pkl`, preserving geometric centers, l/w/h and yaw.
It creates one file per frame (including empty detections) without another
decoder or NMS. Use only trusted result files generated locally (pickle format).

```bash
python scripts/openpcdet_analysis.py \
  --result OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_kitti/eval/epoch_30/val/official/result.pkl \
  --output results/openpcdet/epoch_30_analysis --root data/kitti --analyze --threshold 0.2
```

This writes:
- `results/openpcdet/epoch_30_analysis/predictions/*.txt` — legacy-compatible
  LiDAR-coordinate predictions; no extra filtering.
- `custom_metrics/metrics.json` — original custom AP/precision/recall.
- `custom_metrics/stratified_metrics.csv` — original distance, density, occlusion breakdown.
- `custom_metrics/heading_metrics.json` — original orientation errors.
- `custom_metrics/analysis_metadata.json` — score threshold and evaluation split.

Omit `--analyze` to export predictions only. The custom threshold defaults to 0.2,
matching the original config; the upstream score threshold of 0.1 is applied first.
For fair research comparisons, use the same effective score threshold and evaluator
for both models. The original custom evaluation includes its previous definitions
and limitations, including stratum handling; the official KITTI AP is a separate metric.
Do not mix official and custom predictions or AP. The old results and figures have
not been regenerated, and the new program does not overwrite them.

## 7. Troubleshooting and validation status

- **ModuleNotFoundError: pcdet/spconv:** activate the new environment, install
  matching sparse-convolution dependencies and compile OpenPCDet in that environment.
- **CUDA error / invalid device function / no kernel image:** check architecture and
  CUDA toolkit/wheel compatibility. On RTX 50 series verify native sm_120 support
  for PyTorch, spconv/cumm, and OpenPCDet's compiled operators. Run `check` again.
- **KITTI AP evaluator CUDA/Numba errors:** official KITTI evaluator uses CUDA for
  rotated IoU; verify Numba/CUDA toolkit/driver compatibility. This is distinct
  from whether training can execute.
- **Missing PNG or calibration:** use the official KITTI Object Detection layout,
  not a tracking dataset. KITTI test labels are not required.
- **No prepared data:** rerun prepare; only training files and the optional testing
  directory are linked. Metadata is rebuilt with the native API.
- **Checkpoint shape mismatch:** use a new OpenPCDet .pth from this same architecture,
  not a manually implemented checkpoint.
- **Out of memory:** see training section. Changing YAML requires a new experiment;
  do not resume an incompatible checkpoint.
- **Existing result directory:** use a new tag/eval tag/output to avoid overwriting.
- `python scripts/openpcdet_kitti.py --help` lists all commands.

The source was checked against upstream OpenPCDet documentation/configuration
and its KITTI dataset and testing interfaces. Six CPU-only tests of configuration,
split integrity, staging/command assembly and prediction conversion passed.
The OpenPCDet checkout, CUDA GPU, spconv, PyTorch and raw dataset were not available
in the editing environment, so actual GPU compilation, training, evaluation and
accuracy have **not** been verified. Run the diagnostic and a 1-epoch smoke test
on your machine first. No new accuracy, timing or trained weights are claimed.

This revision focuses on **3D detection**; it does not add a multi-object tracking
model or KITTI Tracking benchmark evaluation.

## References

- [OpenPCDet official repository](https://github.com/open-mmlab/OpenPCDet)
- [OpenPCDet dataset preparation, training and testing](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md)
- [OpenPCDet upstream CenterPoint configuration (Waymo)](https://github.com/open-mmlab/OpenPCDet/blob/master/tools/cfgs/waymo_models/centerpoint.yaml)
- [OpenPCDet KITTI dataset configuration](https://github.com/open-mmlab/OpenPCDet/blob/master/tools/cfgs/dataset_configs/kitti_dataset.yaml)
- [KITTI adaptation discussion](https://github.com/open-mmlab/OpenPCDet/issues/750)
- [CenterPoint paper](https://arxiv.org/abs/2006.11275)
