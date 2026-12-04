#!/usr/bin/env bash

set -u

OUTPUT="car_ap_evaluation_code.txt"

FILES=(
    "scripts/inference.py"
    "evaluation/kitti_eval.py"
    "evaluation/metrics.py"
    "datasets/calibration.py"
    "datasets/kitti_labels.py"
    "datasets/kitti_dataset.py"
    "models/centerhead.py"
    "models/voxelization.py"
    "tests/test_inference.py"
    "tests/test_targets.py"
    "tests/test_centerhead.py"
    "tests/test_calibration.py"
    "scripts/threshold_nms_experiment.py"
)

{
    echo "CENTERPOINT KITTI - AP EVALUATION DIAGNOSTICS"
    echo "Generated: $(date)"
    echo "Project: $(pwd)"

    for FILE in "${FILES[@]}"; do
        echo
        echo "=================================================="
        echo "FILE: $FILE"
        echo "=================================================="

        if [ -f "$FILE" ]; then
            cat "$FILE"
        else
            echo "FILE NOT FOUND"
        fi
    done
} > "$OUTPUT"

echo "Created: $(realpath "$OUTPUT")"
du -h "$OUTPUT"
