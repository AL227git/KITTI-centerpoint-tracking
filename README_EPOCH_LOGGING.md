# KITTI CenterPoint epoch history exporter

This is an add-on for the existing OpenPCDet project. It does not replace OpenPCDet's trainer, loss, evaluator, data split, or configuration. It requires no new packages for reading native text logs; when TensorBoard is installed, it also exports scalar statistics recorded by OpenPCDet. The script never loads checkpoints or pickles.

## Install

Extract this ZIP into the main `KITTI-centerpoint-tracking/` directory so the new file sits at `scripts/openpcdet_epoch_history.py`, alongside `scripts/openpcdet_kitti.py`. No existing Python files need to be overwritten.

Run commands from the project root in WSL, in the `centerpoint-openpcdet` environment.

## Recover history from completed training (no retraining)

```bash
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_ap40_fp32
python scripts/openpcdet_epoch_history.py --run-dir "$RUN" --batch-size 2
```

The output is `$RUN/history/epoch_history.csv` and `epoch_history.json`. There will be one row for each complete training epoch identified in the original logs, plus any evaluation-only epochs identified in evaluation logs. If the original logs are incomplete, the exporter does not fabricate missing epochs. It uses the final `Loss: current (average)` line per epoch; if complete per-step TensorBoard loss scalars exist, it computes their mean and marks the source. Non-finite loss is not turned into a numeric training mean. TensorBoard aggregates have a sample count and a nonfinite count; if sparse, their averages represent observed events only. On resumed training runs, the latest event per global step wins. Use a new tag for a new independent run; do not mix independent runs under the same tag.

## Save metrics automatically while training

You can wrap your normal command, which keeps the same training flags and runs the exporter periodically. The wrapper forwards the command's exit status and exports one final time even if the subsequent evaluation fails. Use a fresh tag for the new run.

```bash
TAG=centerpoint_ap40_history
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/$TAG
python scripts/openpcdet_epoch_history.py --run-dir "$RUN" --batch-size 2 --run \
  python scripts/openpcdet_kitti.py train --epochs 30 --batch-size 2 --workers 4 --lr 0.001 --tag "$TAG"
```

Or start a watcher in another WSL terminal while the original training command runs:

```bash
python scripts/openpcdet_epoch_history.py --run-dir "$RUN" --batch-size 2 --watch
```

Stop the watcher with Ctrl+C after training/evaluation ends. It does not stop training started in another terminal. Do not launch multiple exporters for the same run simultaneously. The exporter updates about every 20 seconds (configurable via `--interval`) and periodically refreshes TensorBoard data; final TensorBoard events may appear slightly later due to writer buffering. `--no-tensorboard` restricts export to native logs.

## Metrics saved

- Epoch number, completed steps, global step, mean and last training loss, loss source.
- End-of-epoch learning rate plus mean/min/max when complete LR events are available.
- Elapsed training time, mean data/forward/batch time, estimated training frames/second (global batch size must be correct and batches full).
- All scalar TensorBoard tags, including CenterPoint loss components if written by upstream OpenPCDet. Every tag includes observed mean (finite values), last value, count and nonfinite count.
- Checkpoint availability at time of export.
- Validation recall at IoU 0.3/0.5/0.7 (fraction), inference speed, and mean predicted objects if logged.
- Strict KITTI AP_R40 values (percent), for Car at IoU 0.70 and Pedestrian/Cyclist at 0.50, Easy/Moderate/Hard, 2D/BEV/3D and AOS when logged. Mean 3D AP40 Moderate is calculated only if all three class values are available. No AP calculation is rewritten.

The default OpenPCDet workflow does **not** calculate validation loss during standard inference evaluation. AP40/recall stay blank for epochs that have not been evaluated. Existing checkpoints at 5, 10, 15, 20, 25, 30 can be evaluated without retraining. If you need AP40 at all 30 epochs, those 30 weights must have been saved; logs cannot reconstruct discarded checkpoints. Native `tools/train.py` supports `--ckpt_save_interval 1 --max_ckpt_save_num 30 --num_epochs_to_eval 30`; its default post-training evaluation then attempts evaluation of the retained checkpoints. This consumes additional disk space and inference/evaluation time. Fix the KITTI Numba evaluator first. Retaining checkpoints every epoch is optional and not required for training-loss history.

After you evaluate a checkpoint later, run the export command again to fill AP40 fields. It reads native evaluation logs under `eval/`, including `official_ap40.txt` inside `epoch_N` directories; reports outside those folders are not automatically imported.

## View raw TensorBoard metrics

```bash
tensorboard --logdir "$RUN/tensorboard" --port 6006
```

Open http://localhost:6006 in your Windows browser. No extra training needed.
