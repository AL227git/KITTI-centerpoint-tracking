# OpenPCDet KITTI research figures

This add-on reproduces the categories from `AL227git/KITTI-centerpoint-tracking/figures` using your new OpenPCDet CenterPoint predictions. It does not replace the original scripts, figures, dataset, or trained model. No training is necessary. Extract the ZIP into the project root and activate `centerpoint-openpcdet` in WSL. The patch includes its own read-only native-log history exporter so the previous logging patch is optional. NumPy, Matplotlib, PyTorch and the compiled OpenPCDet IoU operators are required. The same working OpenPCDet environment used for training is expected.

## Recommended: reuse validation predictions

```bash
conda activate centerpoint-openpcdet
RUN=OpenPCDet/output/kitti_models/centerpoint_kitti_project/centerpoint_ap40_fp32
OUT=figures/openpcdet/centerpoint_ap40_fp32
find "$RUN/eval" -path '*/epoch_30/val/*' -name result.pkl
```

Choose the correct epoch-30 validation result.pkl. If there is exactly one, the following selects it automatically:

```bash
RESULT=$(find "$RUN/eval" -path '*/epoch_30/val/*' -name result.pkl -print -quit)
if [ -n "$RESULT" ]; then
  python scripts/openpcdet_research_figures.py \
    --split val --predictions "$RESULT" --run-dir "$RUN" \
    --output "$OUT" --scene-score 0.20 --batch-size 2
fi
```

The cached detections are read along with the prepared KITTI metadata and point clouds; no inference or Numba AP evaluation is repeated. The script checks that prediction frame IDs match the entire selected labeled split exactly. It also attempts to verify the older project’s fixed `results/baseline/validation_indices.pt` when available. Only use trusted locally generated pickle files.

## If result.pkl is missing

The add-on can generate the full validation prediction cache using the native OpenPCDet model and skipping the failing Numba AP40 evaluator. It uses your existing epoch-30 weights, not training. The new cache is saved in the output folder, and can be reused next time with `--predictions "$OUT/native_predictions.pkl"`.

```bash
CKPT="$RUN/ckpt/checkpoint_epoch_30.pth"
python scripts/openpcdet_research_figures.py \
  --split val --ckpt "$CKPT" --trust-checkpoint \
  --run-dir "$RUN" --output "$OUT" \
  --batch-size 2 --workers 4 --inference-score 0.01 --scene-score 0.20
```

`--trust-checkpoint` enables legacy torch.load only for your locally trained trusted checkpoint. The inference score is low to retain detections for AP ranking; the scene score is a separate display/diagnostic cutoff (0.20 as in your old selection script). Cache mode does not change the predictions. If GPU IoU is unavailable, try `--iou-device cpu` (uses OpenPCDet's compiled CPU rotated BEV IoU and height overlap, not Numba). The entire official KITTI test set does not have public labels, so these ground-truth-based research diagnostics use `val`; optional `--split train` requires predictions from the training split and is an in-sample diagnostic, not a generalization score.

## Output files

The new results stay separate from the original thesis figures.

```
figures/openpcdet/centerpoint_ap40_fp32/
    ap_by_distance.png
    ap_by_occlusion.png
    ap_by_points.png
    recall_by_distance.png
    recall_by_occlusion.png
    recall_by_points.png
    class_distribution_percentage.png
    class_imbalance.png
    dataset_statistics_summary.txt
    figure_captions.txt
    heading_accuracy.png
    heading_error.png
    training_loss.png                  (when complete-epoch loss logs are available)
    official_3d_ap40.png                (only when official AP40 evaluation succeeded)
    stratified_metrics.csv
    recall_by_distance.csv
    recall_by_occlusion.csv
    recall_by_points.csv
    class_distribution.csv
    dataset_statistics.csv
    heading_metrics.csv
    frame_metrics.csv
    analysis_settings.json
    lidar_visualizations/
        car_example_<selected ID>.png
        cyclist_example_<selected ID>.png
        pedestrian_example_<selected ID>.png
        most_false_positives_<selected ID>.png
        most_missed_objects_<selected ID>.png
        multi_class_scene_<selected ID>.png
        selected_samples.csv
```

Each class example maximizes the count of correctly matched objects of that class, then precision, recall, and matched IoU. Most-missed and most-FP prioritize actual FN and FP counts. Multi-class prioritizes the number of classes with successful matches and then ground-truth class variety. The selection is without replacement, consistent with the old script; rankings apply among unused frames. If a category has no qualifying unused frame, it is honestly omitted. The CSV contains the actual scene statistics. Scene labels show score and TP/FP/FN status: blue prediction TP, red prediction FP, green matched GT, orange missed GT. Counts include items outside the displayed range. No extra NMS is applied to native OpenPCDet predictions, because they have already undergone model postprocessing; this is a deliberate difference from the old custom visualization pipeline, which applied 3D NMS at 0.20.

## Evaluation and comparability

The original repository's `figure_captions.txt`, `evaluation/stratified_eval.py`, `evaluation/heading_metrics.py`, `scripts/generate_figures.py` and `scripts/select_lidar_samples.py` define the old figures. This add-on preserves the custom 101-point interpolated 3D AP curve, the planar distance bins (0–20, 20–40, 40–60, 60+ m), KITTI occlusion levels 0–3, directed heading errors, and matching IoU thresholds 0.70 for Car and 0.50 for Pedestrian/Cyclist. For conditional AP, matches to ground-truth instances outside the stratum are ignored; unassigned detections count as FP in every stratum as the original did. No official difficulty or DontCare suppression is applied to these diagnostics. They are not the official KITTI evaluation, and per-stratum false positives do not form a partition. The CSV also reports a diagnostic 40-recall-point AP value, which is explicitly **not official KITTI AP40**. `official_3d_ap40.png`, if generated, is based only on native evaluation logs. Use the official KITTI validation evaluator separately for paper benchmark AP40.

Point population is all raw LiDAR points inside each native ground-truth box (not the FOV-limited metadata count). By default bins are inclusive integer ranges 0–5, 6–15, 16–50, 51+, fixing a legacy gap at exactly 5, 15 and 50. Add `--legacy-point-bins` for the original half-open behavior. Coordinates come from native KITTI info boxes; small differences in ground-truth conversion and IoU near thresholds can affect comparison with the original implementation. Use matching split, prediction threshold, and method when comparing. A missing metric is blank, never interpreted as zero.

Dataset class plots use the full labeled KITTI training partition (train + validation = 7,481) by default, matching the old data-statistics script's population. Add `--dataset-scope train` to chart only the 5,984 fitted training samples. The exporter uses metadata and file sizes instead of reading all point-cloud files to count dataset points. Standard OpenPCDet evaluation does not yield validation loss; only observed training loss is plotted unless you separately produce validation-loss data. Native log/TensorBoard history is recovered when `--run-dir` is set; if there is not enough history, no plot is fabricated.

## Tested scope

Unit tests exercise point boundaries, custom AP interpolation, class-specific one-to-one matching, scenario ranking, and PNG/CSV generation using synthetic records and a test IoU matrix. The real GPU inference/IoU code requires your local checkpoint, compiled OpenPCDet and KITTI dataset and was not runnable in the authoring environment. No fabricated detection scenes or AP scores are included in the ZIP.
