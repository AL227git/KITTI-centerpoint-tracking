# OpenPCDet CenterPoint KITTI visualization add-on

Extract into the root of `KITTI-centerpoint-tracking/`, next to the existing `scripts/openpcdet_kitti.py`. This adds two independent scripts; it changes neither the trained model nor the official KITTI evaluator. Run in WSL from the project root. NumPy, Matplotlib and Pillow are needed for plotting. If an import is missing, install only the missing plotting package into the existing environment.

## 1. Detection images from your trained checkpoint

```bash
conda activate centerpoint-openpcdet
CKPT=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_ap40_fp32/ckpt/checkpoint_epoch_30.pth
```

Generate 20 PNGs for each split:

```bash
for SPLIT in train val test; do
  python scripts/openpcdet_visualize.py --split "$SPLIT" \
    --ckpt "$CKPT" --trust-checkpoint --count 20 --seed 42 \
    --score-threshold 0.30 --output "results/openpcdet/visualizations/$SPLIT" || break
done
```

`--trust-checkpoint` is for trusted, locally trained checkpoints only. The script loads your native OpenPCDet model and performs inference on selected frames in eval mode with no gradients. It does not call KITTI AP evaluation, so the previously reported Numba AP40 compilation issue does not block PNG generation. `train` means inference on training frames, not measuring generalization; use `val` for labeled held-out examples. The official `test` split has no public ground truth, so it shows predictions only. By default the script uses the prepared dataset root and YAML from your earlier setup. Use `--data-root`, `--config` and `--openpcdet` if those paths differ. Select individual frames with `--sample-id 000123 000234` (IDs must belong to the split). Random selection is reproducible with `--seed`. A score cutoff of 0.30 is only for visualization; it neither changes nor substitutes for official AP40 evaluation. If camera images are not present, a LiDAR-only PNG is generated. Optional `--no-gt`, `--x-max`, `--y-range`, and `--max-points` control display.

PNG format: a camera image with projected 3D boxes and a bird's-eye LiDAR plot with oriented boxes and heading indicators. Car predictions are blue, pedestrians orange, cyclists purple, and ground truth green/dashed. Class and score appear on predictions. Counts reflect all above-threshold model predictions even if some are outside the plotting range.

## 2. Reuse existing validation detections without CUDA inference

Find your saved native prediction file:

```bash
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_ap40_fp32
find "$RUN/eval" -path '*/epoch_30/val/*' -name result.pkl
```

Choose the correct result.pkl printed by the command (if present):

```bash
RESULT=$(find "$RUN/eval" -path '*/epoch_30/val/*' -name result.pkl -print -quit)
if [ -n "$RESULT" ]; then
  python scripts/openpcdet_visualize.py --split val --predictions "$RESULT" \
    --count 20 --score-threshold 0.30 --output results/openpcdet/visualizations/val
fi
```

Only load your locally generated trusted pickles. Cached mode does not require OpenPCDet, torch or a GPU for rendering (it still requires the prepared KITTI metadata and original point clouds, and optionally camera images/calibration). Make sure the cached predictions are for the chosen split: KITTI train and test frame IDs can overlap. The result pickle must contain frame IDs, scores, names and LiDAR boxes; native OpenPCDet KITTI result.pkl includes these fields.

## 3. Performance curves

First install and run the separate epoch history exporter from the previous patch (if it is not already installed). Then:

```bash
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_ap40_fp32
python scripts/openpcdet_epoch_history.py --run-dir "$RUN" --batch-size 2
python scripts/openpcdet_plot_history.py --run-dir "$RUN"
```

Plots are saved under `$RUN/history/plots/`: training loss, available loss components, learning rate, epoch time, batch timing, throughput, recall, AP40 curves and latest available AP40 by class/difficulty. AP40 plots only appear if the epoch history contains the metrics from successful evaluation; missing metrics are never fabricated. Re-run the exporter and plotter after evaluating more checkpoints. Sparse observed epoch points are connected to guide the eye, not interpolated measurements.

## Verified scope

The scripts were syntax-checked. Cached prediction rendering was exercised on a synthetic KITTI-format sample (including camera calibration, LiDAR boxes and GT). History plotting was exercised with a sample history CSV. The actual RTX GPU inference path has not been run here because your local model weights, PyTorch installation and original KITTI assets are not present in this workspace. No mock detection images are included in the patch.
