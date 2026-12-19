# KITTI AP_R40 and efficient training update

This is an **overlay** for the previously delivered OpenPCDet integration.
Extract its four files directly into your existing project root (the directory
with `scripts/`, `configs/`, and `OpenPCDet/`). Replace the original launcher and
test file, and add `scripts/openpcdet_ap40.py` and this guide.

Do not replace the dataset or delete existing checkpoints. The YAML and fixed
split are unchanged, so previously generated KITTI metadata can be reused.
Continue to use the existing `centerpoint-openpcdet` Conda environment.

## 1. Preflight

From your project root inside Ubuntu/WSL2:

```bash
conda activate centerpoint-openpcdet
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=12.0

python scripts/openpcdet_kitti.py check
python -m unittest discover -s tests -p test_openpcdet_integration.py -v
```

If you've not prepared KITTI yet, run:

```bash
python scripts/openpcdet_kitti.py prepare --root data/kitti --workers 4
```

The CUDA 12.8, OpenPCDet and spconv/cumm Blackwell-compatible installation
requirements in the earlier README still apply. If the check fails, solve the
dependency problem first. Four workers and batch size two may not improve throughput
if the system is I/O-bound or GPU memory-limited. In WSL2, consider holding raw data,
metadata and the checkout on the Linux filesystem rather than /mnt/c (only if disk
space permits). If you relocate them, reinstall the checkout and prepare with the
correct --pcdet and --root paths; do not blindly move generated symlinks.

## 2. A fast training smoke test

Start with batch size one and four workers. The AMP flag calls native OpenPCDet
mixed precision only if the checkout advertises --use_amp.

```bash
python scripts/openpcdet_kitti.py train --tag smoke_ap40 \
  --epochs 1 --batch-size 1 --workers 4 --amp --lr 0.001
```

If AMP throws an incompatible sparse-convolution/FP16 or nonfinite loss error,
use a **new** tag and omit --amp. A smoke test covers the entire one-epoch split,
not just one minibatch. Batch size 2 should be tested separately, because the RTX
5070's 12 GB may not fit all scenes. The default remains batch 1 for safety.

## 3. Training run and validation choices

A conservative full-run starting point for the RTX 5070:

```bash
python scripts/openpcdet_kitti.py train --tag ap40_lr001 \
  --epochs 30 --batch-size 1 --workers 4 --amp --lr 0.001 \
  --ckpt-interval 5 --keep 6
```

If memory permits, benchmark batch size 2 in a fresh smoke tag first, then use
this optional throughput/LR candidate (not a proven accuracy improvement):

```bash
python scripts/openpcdet_kitti.py train --tag ap40_lr0015_b2 \
  --epochs 30 --batch-size 2 --workers 4 --amp --lr 0.0015 \
  --ckpt-interval 5 --keep 6
```

If you specifically want to isolate learning-rate effects, keep batch size, AMP,
augmentation, seed, split, and all other settings identical across trials. Try
0.001 versus 0.0015; don't assume the larger LR is better. OneCycle treats this
as a peak learning rate and anneals it. The underlying YAML already includes
GT sampling, world flip/rotation/scaling, weight decay 0.01, and gradient clipping 1.0.
These are useful regularization settings, not a guarantee against overfitting.

Batch sizes >1 and AMP are optional and unverified on your machine. Use native
training logs to compare seconds/iteration and samples/second, GPU memory, and
validation scores. If workers=4 is slower than workers=2, reduce it. If loss
diverges or AMP is unstable, remove AMP and reduce LR instead of continuing.

Checkpoint interval is now five (automatically one for a one-epoch run);
on a 30-epoch run that saves 5, 10, 15, 20, 25, 30. This saves checkpoint disk
writes. The interval must divide the target number of epochs. For the new
launcher, a resumed experiment must use the same total epochs, batch size,
--lr override, AMP and threshold options recorded in training_options.json.
The existing config, metadata and architecture do not change when passing overrides.

## 4. Select the best checkpoint with official KITTI AP_R40

```bash
python scripts/openpcdet_kitti.py select --tag ap40_lr001 \
  --epochs 5 10 15 20 25 30 --batch-size 2 --workers 4 --eval-tag ap40
```

If batch 2 does not fit, use --batch-size 1. Omit --epochs to evaluate *all*
saved checkpoints (slower for older runs that saved every epoch). Only the
1,497 labeled held-out validation frames are used. This is native
OpenPCDet `eval_utils.eval_one_epoch`, reusing the model and dataloader across
checkpoints. No manual metric implementation, no per-frame text output
during selection, and no repeated Python start/Numba initialization for each
checkpoint. Results and timing are saved after each candidate. A complete
selection writes:

```text
OpenPCDet/output/kitti_models/centerpoint_kitti_project/ap40_lr001/
    ap40_selection/ap40/
        epoch_5/metrics_ap40.json + metrics_ap40.csv + result.pkl
        ...
        epoch_30/metrics_ap40.json + metrics_ap40.csv + result.pkl
        checkpoint_scores.json
        checkpoint_scores.csv
        best_checkpoint.json
        best_checkpoint.txt
        selection.log
```

The criteria is unweighted mean **3D AP_R40, Moderate difficulty**, across
Car (IoU 0.70), Pedestrian (IoU 0.50), Cyclist (IoU 0.50), using the strict overlap
thresholds from the official KITTI evaluator. Each class also has Easy/Moderate/Hard
AP_R40 for 3D, BEV and image boxes, plus AOS when available.
All values are percentages, as emitted by upstream. AP11/relaxed-IoU results
are not used for selection. The three-class average is an explicitly computed
research summary of the official per-class values, not a separate KITTI leaderboard score.

Choosing a checkpoint on held-out validation reduces the risk of using a late
overfit checkpoint. It is **post-training selection**, not online early stopping.
A higher validation score than another epoch is not proof of better test accuracy,
and repeated LR/model tuning on the same validation set can itself overfit.
Keep a separate untouched evaluation split or use the official test server for
final generalization assessment; this fixed split is not the common KITTI split.

## 5. Run evaluation/export of the selected checkpoint

```bash
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/ap40_lr001
CKPT="$(cat "$RUN/ap40_selection/ap40/best_checkpoint.txt")"

python scripts/openpcdet_kitti.py test --tag ap40_lr001 --split val \
  --ckpt "$CKPT" --batch-size 2 --workers 4 --eval-tag best_ap40 --no-text
```

The validation report is saved next to result.pkl as metrics_ap40.csv and
metrics_ap40.json. This command uses tools/test.py and extracts its printed
strict AP_R40 blocks; it does not call the metric a second time.
Omit --no-text to also save the official per-frame camera-coordinate text.
If you don't need another inference, the sweep's best epoch directory already
contains native result.pkl and AP_R40 metrics; **do not rerun validation**
unnecessarily. The existing optional research analysis tool can read that
result.pkl directly.

The cutoff defaults to 0.01 (instead of 0.1) in train's built-in eval, test and
selection. This retains lower-scoring detections for AP ranking and may improve
recall; it can also increase evaluation time. Use the same cutoff across all
comparisons. No extra NMS or custom AP is applied. The YAML's score cutoff
is unchanged; the single-frame infer command still uses its normal 0.1.
The threshold is configurable with --score-threshold.

For KITTI official test predictions (requires prepared testing/):

```bash
python scripts/openpcdet_kitti.py test --tag ap40_lr001 --split test \
  --ckpt "$CKPT" --batch-size 2 --workers 4 --eval-tag best_ap40
```

The test split has hidden labels, so no local AP is computed. Text output is
always saved for the test split.

## 6. Verification and limitations

9 CPU-only tests passed, including official log parsing, strict overlap and AP_R40
filtering, macro-average selection, split integrity, mock checkpoint selection,
and command validation. They do not verify the CUDA execution path.
Actual accuracy, GPU memory, elapsed time and train-vs-validation behavior must
be measured on your machine. No new trained model, AP scores or timing
measurements were produced here.

References:
- [OpenPCDet KITTI evaluator](https://github.com/open-mmlab/OpenPCDet/blob/master/pcdet/datasets/kitti/kitti_object_eval_python/eval.py)
- [OpenPCDet training and testing](https://github.com/open-mmlab/OpenPCDet/blob/master/docs/GETTING_STARTED.md)
- [KITTI 3D object detection evaluation](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d)
