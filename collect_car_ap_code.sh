#!/usr/bin/env bash

set -u

OUTPUT="car_ap_diagnostic_bundle.txt"

FILES=(
    "training/targets.py"
    "training/loss.py"
    "training/trainer.py"
    "models/centerpoint.py"
    "models/backbone.py"
    "models/bev_backbone.py"
    "scripts/train.py"
)

{
    echo "=================================================="
    echo "CENTERPOINT KITTI - CAR AP DIAGNOSTIC CODE BUNDLE"
    echo "Generated: $(date)"
    echo "Project: $(pwd)"
    echo "=================================================="

    echo
    echo "========== PROJECT STRUCTURE =========="
    find . -maxdepth 3 -type f \
        \( -name "*.py" -o -name "*.yaml" -o -name "*.yml" \
           -o -name "*.json" -o -name "*.toml" \) \
        ! -path "./.git/*" \
        ! -path "./.venv/*" \
        ! -path "./venv/*" \
        ! -path "./__pycache__/*" \
        | sort

    for FILE in "${FILES[@]}"; do
        echo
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

    echo
    echo
    echo "=================================================="
    echo "EVALUATION CODE SEARCH"
    echo "=================================================="

    grep -RInE \
        --include="*.py" \
        --exclude-dir=".git" \
        --exclude-dir="__pycache__" \
        --exclude-dir=".venv" \
        --exclude-dir="venv" \
        "average_precision|compute_ap|3d.?iou|bev.?iou|nms|evaluate|camera_to_lidar|lidar_to_camera|decode|post_process|postprocess" \
        . || true

} > "$OUTPUT"

echo
echo "Diagnostic bundle created:"
realpath "$OUTPUT"
echo
echo "File size:"
du -h "$OUTPUT"
