import argparse
import json
from pathlib import Path

from datasets.kitti_dataset import KittiDataset
from evaluation.split import get_validation_split
from evaluation.kitti_eval import KittiEvaluator, load_predictions
from evaluation.bev_metrics import evaluate_bev_detections


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate existing KITTI predictions using custom BEV AP."
    )
    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--predictions", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/evaluation/bev_metrics.json"))
    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("results/baseline/validation_indices.pt"),
    )
    args = parser.parse_args()

    dataset = KittiDataset(
        args.root,
        split="training",
        load_labels=True,
        require_images=False,
    )

    val_dataset = get_validation_split(
        dataset,
        split_file=args.split_file,
        seed=42,
    )

    sample_ids = [
        str(val_dataset[i]["sample_id"])
        for i in range(len(val_dataset))
    ]

    print(f"Validation samples: {len(sample_ids)}")

    predictions = load_predictions(args.predictions, sample_ids)
    evaluator = KittiEvaluator(val_dataset)
    ground_truth = evaluator.ground_truth()

    report = evaluate_bev_detections(predictions, ground_truth)

    print("\nCustom BEV evaluation")
    print("---------------------")
    for name in ("Car", "Pedestrian", "Cyclist"):
        values = report[name]
        print(
            f"{name:12s} "
            f"BEV AP={values['ap']:.4f} "
            f"P={values['precision']:.4f} "
            f"R={values['recall']:.4f} "
            f"GT={values['ground_truth']}"
        )

    print(f"BEV mAP: {report['mAP']:.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(f"\nSaved: {args.output}")


if __name__ == "__main__":
    main()
