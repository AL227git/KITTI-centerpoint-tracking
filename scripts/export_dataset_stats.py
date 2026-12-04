import csv
from collections import Counter
from pathlib import Path

import numpy as np

from datasets.kitti_dataset import KittiDataset

ROOT = Path("data/kitti")
OUT = Path("results")
FIG = Path("figures")

CLASSES = ["Car", "Pedestrian", "Cyclist"]


def write_csv(path, rows):
    if not rows:
        print(f"No rows to write: {path}")
        return
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)

    dataset = KittiDataset(
        root=str(ROOT),
        split="training",
        load_labels=True,
        require_images=False,
    )

    class_counts = Counter()
    occlusion_counts = Counter()
    difficulty_counts = Counter()
    total_points = 0
    total_objects = 0
    point_counts = []
    frame_object_counts = []

    for i in range(len(dataset)):
        sample = dataset[i]
        points = sample["points"]
        objects = sample["objects"]

        n_points = int(len(points))
        total_points += n_points
        point_counts.append(n_points)

        valid_objects = [
            obj for obj in objects
            if obj.name in CLASSES
        ]
        frame_object_counts.append(len(valid_objects))

        for obj in valid_objects:
            class_counts[obj.name] += 1
            total_objects += 1

            occ = int(obj.occlusion)
            occlusion_counts[(obj.name, occ)] += 1

            # KITTI difficulty eligibility thresholds.
            # These are object-count statistics, not official AP.
            height = float(obj.height)
            trunc = float(obj.truncation)

            if height >= 40 and occ <= 0 and trunc <= 0.15:
                difficulty_counts[(obj.name, "Easy")] += 1
            if height >= 25 and occ <= 1 and trunc <= 0.30:
                difficulty_counts[(obj.name, "Moderate")] += 1
            if height >= 25 and occ <= 2 and trunc <= 0.50:
                difficulty_counts[(obj.name, "Hard")] += 1

        if (i + 1) % 500 == 0:
            print(f"Scanned {i + 1}/{len(dataset)} frames")

    class_rows = []
    for name in CLASSES:
        count = class_counts[name]
        class_rows.append({
            "class": name,
            "object_count": count,
            "percentage": (
                round(100.0 * count / total_objects, 3)
                if total_objects else 0.0
            ),
            "easy_eligible": difficulty_counts[(name, "Easy")],
            "moderate_eligible": difficulty_counts[(name, "Moderate")],
            "hard_eligible": difficulty_counts[(name, "Hard")],
            "occlusion_0": occlusion_counts[(name, 0)],
            "occlusion_1": occlusion_counts[(name, 1)],
            "occlusion_2": occlusion_counts[(name, 2)],
            "occlusion_3": occlusion_counts[(name, 3)],
        })

    stats_rows = [
        {"metric": "split", "value": "training"},
        {"metric": "frames", "value": len(dataset)},
        {"metric": "total_lidar_points", "value": total_points},
        {"metric": "mean_points_per_frame",
         "value": round(float(np.mean(point_counts)), 2) if point_counts else 0},
        {"metric": "median_points_per_frame",
         "value": round(float(np.median(point_counts)), 2) if point_counts else 0},
        {"metric": "total_labeled_objects", "value": total_objects},
        {"metric": "mean_objects_per_frame",
         "value": round(float(np.mean(frame_object_counts)), 3)
         if frame_object_counts else 0},
    ]

    write_csv(OUT / "dataset_statistics.csv", stats_rows)
    write_csv(OUT / "class_distribution.csv", class_rows)

    counts = [class_counts[name] for name in CLASSES]
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 5))
    bars = plt.bar(CLASSES, counts)
    plt.ylabel("Number of labeled objects")
    plt.title("KITTI Training Split — Class Distribution")
    plt.grid(axis="y", alpha=0.25)

    for bar, count in zip(bars, counts):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count:,}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()
    plt.savefig(FIG / "class_imbalance.png", dpi=200)
    plt.close()

    print(f"Saved {OUT / 'dataset_statistics.csv'}")
    print(f"Saved {OUT / 'class_distribution.csv'}")
    print(f"Saved {FIG / 'class_imbalance.png'}")
    print("Class counts:", dict(class_counts))


if __name__ == "__main__":
    main()
