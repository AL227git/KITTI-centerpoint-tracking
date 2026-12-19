"""Export native OpenPCDet KITTI results for the project's original analysis.

Only load result.pkl files that you generated yourself (pickle is executable).
No handwritten model, voxelization, target assignment, NMS or inference is used.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CLASS_NAMES = ("Car", "Pedestrian", "Cyclist")


def convert(annos: list[dict]) -> dict[str, list[list[float]]]:
    """OpenPCDet's boxes_lidar: [x,y,z,dx,dy,dz,heading], centered in LiDAR.
    Class comes from the emitted name, avoiding an off-by-one on class labels.
    Original project rows: [x,y,z,l,w,h,yaw,score,zero-based class_id].
    """
    if not isinstance(annos, list):
        raise ValueError("Expected the list of KITTI annotation dicts in OpenPCDet result.pkl.")
    predictions = {}
    for item in annos:
        sid = str(item["frame_id"])
        if not re.fullmatch(r"[0-9]{6}", sid) or sid in predictions:
            raise ValueError(f"Invalid/duplicate OpenPCDet frame ID: {sid}")
        names = np.asarray(item["name"])
        scores = np.asarray(item["score"], dtype=float)
        boxes = np.asarray(item["boxes_lidar"], dtype=float)
        if names.ndim != 1 or scores.shape != (len(names),) or boxes.shape != (len(names), 7):
            raise ValueError(f"Unexpected annotation array dimensions for frame {sid}")
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError(f"Non-finite detection values in frame {sid}")
        if (boxes[:, 3:6] <= 0).any() or (scores < 0).any() or (scores > 1).any():
            raise ValueError(f"Invalid detection dimensions or scores in frame {sid}")
        rows = []
        for name, score, box in zip(names, scores, boxes):
            name = str(name)
            if name not in CLASS_NAMES:
                raise ValueError(f"Unexpected class {name!r} in frame {sid}")
            rows.append([*box.tolist(), float(score), CLASS_NAMES.index(name)])
        predictions[sid] = rows
    if not predictions:
        raise ValueError("No frames found in result.pkl.")
    return predictions


def load_result(path: Path):
    with path.open("rb") as file:
        return convert(pickle.load(file))


def export_text(predictions, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    if any(output.glob("*.txt")):
        raise ValueError(f"Output already contains predictions: {output}. Choose a new directory.")
    for sid, boxes in predictions.items():
        # Include empty files for zero-detection frames, as the original evaluator expects.
        with (output / f"{sid}.txt").open("w") as file:
            for x, y, z, length, width, height, yaw, score, cls in boxes:
                file.write(f"{CLASS_NAMES[cls]} {score:.8f} {x:.6f} {y:.6f} {z:.6f} "
                           f"{length:.6f} {width:.6f} {height:.6f} {yaw:.6f}\n")


def analyze(predictions, root: Path, output: Path, score_threshold: float) -> None:
    # Lazy imports: export-only works with numpy, without torch/OpenPCDet.
    from datasets.kitti_dataset import KittiDataset
    from evaluation.kitti_eval import evaluate_kitti
    from evaluation.stratified_eval import evaluate_strata
    from evaluation.heading_metrics import evaluate_heading

    val_ids = (ROOT / "configs/openpcdet/splits/val.txt").read_text().splitlines()
    if set(predictions) != set(val_ids):
        raise ValueError("Analysis requires the exact held-out validation frames. "
                         "Official test predictions have no labels.")
    dataset = KittiDataset(root, split="training", indices=val_ids,
                           load_labels=True, require_images=False)
    filtered = {sid: [box for box in boxes if box[7] >= score_threshold]
                for sid, boxes in predictions.items()}
    output.mkdir(parents=True, exist_ok=True)
    # Everything below is intentionally the project's legacy research evaluator,
    # NOT official KITTI AP. Compare like with like for the original baseline.
    evaluate_kitti(dataset, filtered, output_dir=output)
    strata = evaluate_strata(dataset, filtered)
    with (output / "stratified_metrics.csv").open("w", newline="") as file:
        fields = ["class", "dimension", "bin", *sorted({k for row in strata.values() for k in row})]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for key, row in strata.items():
            name, dimension, bin_name = key.split("/", 2)
            writer.writerow({"class": name, "dimension": dimension, "bin": bin_name, **row})
    heading = evaluate_heading(dataset, filtered)
    (output / "heading_metrics.json").write_text(json.dumps(heading, indent=2) + "\n")
    (output / "analysis_metadata.json").write_text(json.dumps({
        "evaluator": "legacy custom 101-point AP, not official KITTI",
        "score_threshold": score_threshold,
        "validation_frames": len(val_ids),
    }, indent=2) + "\n")
    print(f"Original research metrics (separate from official KITTI metrics): {output}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--result", type=Path, required=True, help="Trusted OpenPCDet result.pkl")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--analyze", action="store_true", help="Compute original research metrics")
    p.add_argument("--root", type=Path, default=ROOT / "data/kitti")
    p.add_argument("--threshold", type=float, default=0.2, help="Custom analysis only")
    args = p.parse_args()
    if not 0 <= args.threshold <= 1:
        p.error("--threshold must be in [0,1]")
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        p.error("Output must be a new or empty directory; old results will not be overwritten.")
    try:
        predictions = load_result(args.result)
        if args.analyze:
            val_ids = (ROOT / "configs/openpcdet/splits/val.txt").read_text().splitlines()
            if set(predictions) != set(val_ids):
                raise ValueError("Analysis requires the exact validation split.")
        export_text(predictions, output / "predictions")
        print(f"Exported {len(predictions)} frames: {output / 'predictions'}")
        if args.analyze:
            analyze(predictions, args.root, output / "custom_metrics", args.threshold)
    except (OSError, ValueError, KeyError, pickle.UnpicklingError) as exc:
        p.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
