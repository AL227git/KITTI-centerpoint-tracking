import csv
from pathlib import Path
from datetime import datetime

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = Path("results")
F = Path("figures")
F.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
    "figure.dpi": 120,
    "savefig.dpi": 300,
})


def read_csv(name):
    p = R / name
    if not p.exists():
        print(f"Missing {p}")
        return []
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def n(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def save(name):
    plt.tight_layout()
    plt.savefig(F / name, bbox_inches="tight")
    plt.close()
    print(f"Saved {F / name}")


captions = []


def caption(filename, description):
    captions.append(f"{filename}\n{description}\n")


# 1. Class distribution
rows = read_csv("class_distribution.csv")
if rows:
    names = [r["class"] for r in rows]
    counts = [n(r["object_count"]) for r in rows]
    percentages = [n(r["percentage"]) for r in rows]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, counts)
    ax.set_title("KITTI Training Set: 3D Object Class Distribution")
    ax.set_xlabel("Object class")
    ax.set_ylabel("Number of labelled objects")
    ax.grid(axis="y", alpha=.25)
    ax.bar_label(bars, labels=[f"{int(v):,}" for v in counts], padding=3)
    save("class_imbalance.png")
    caption("class_imbalance.png",
            "Number of labelled Car, Pedestrian, and Cyclist objects in the KITTI training set.")

    if all(v is not None for v in percentages):
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.bar(names, percentages)
        ax.set_title("KITTI Training Set: Object Class Proportions")
        ax.set_xlabel("Object class")
        ax.set_ylabel("Share of all labelled objects (%)")
        ax.set_ylim(0, max(percentages) * 1.18)
        ax.grid(axis="y", alpha=.25)
        ax.bar_label(bars, labels=[f"{v:.2f}%" for v in percentages], padding=3)
        save("class_distribution_percentage.png")
        caption("class_distribution_percentage.png",
                "Percentage of all labelled training objects belonging to each class.")


# 2. Training history
rows = read_csv("training_history.csv")
if rows:
    epochs = [n(r["epoch"]) for r in rows]
    train = [n(r["train_loss"]) for r in rows]
    valid = [n(r["val_loss"]) for r in rows]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    if any(v is not None for v in train):
        ax.plot(epochs, train, marker=".", markersize=4,
                linewidth=1.6, label="Training loss")
    if any(v is not None for v in valid):
        ax.plot(epochs, valid, marker=".", markersize=4,
                linewidth=1.6, label="Validation loss")

    ax.set_title("CenterPoint Training and Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (logarithmic scale)")
    ax.set_yscale("log")
    ax.set_xlim(min(epochs), max(epochs))
    ax.grid(True, which="both", alpha=.25)
    ax.legend()
    save("training_loss.png")
    caption("training_loss.png",
            "Training and validation loss across completed epochs. The vertical axis uses a logarithmic scale to make early high-loss values and later lower-loss values visible together. Values are reconstructed from the supplied training history CSV.")




# 3. AP and recall stratified by points, distance and occlusion
rows = read_csv("stratified_metrics.csv")

bin_labels = {
    "points": {
        "0-5": "0–5\npoints",
        "6-15": "6–15\npoints",
        "16-50": "16–50\npoints",
        "51+": "51+\npoints",
    },
    "distance": {
        "0-20": "0–20 m",
        "20-40": "20–40 m",
        "40-60": "40–60 m",
        "60+": "60+ m",
    },
    "occlusion": {
        "0-0": "0: None",
        "1-1": "1: Partial",
        "2-2": "2: Difficult",
        "3-3": "3: Unknown",
    },
}

dimension_titles = {
    "points": "LiDAR points inside ground-truth 3D box",
    "distance": "Planar distance to ground-truth object",
    "occlusion": "KITTI ground-truth occlusion level",
}

class_order = ["Car", "Pedestrian", "Cyclist"]

for dimension in ("points", "distance", "occlusion"):
    subset = [r for r in rows if r["dimension"] == dimension]
    if not subset:
        continue

    preferred_bins = list(bin_labels[dimension].keys())
    available_bins = list(dict.fromkeys(r["bin"] for r in subset))
    raw_bins = [b for b in preferred_bins if b in available_bins]
    raw_bins += [b for b in available_bins if b not in raw_bins]

    labels = [bin_labels[dimension].get(b, b) for b in raw_bins]

    available_classes = list(dict.fromkeys(r["class"] for r in subset))
    classes = [c for c in class_order if c in available_classes]
    classes += [c for c in available_classes if c not in classes]

    for metric, filename, title, ylabel in [
        (
            "AP",
            f"ap_by_{dimension}.png",
            f"Custom AP by {dimension_titles[dimension]}",
            "Average Precision (%)",
        ),
        (
            "recall",
            f"recall_by_{dimension}.png",
            f"Recall by {dimension_titles[dimension]}",
            "Recall (%)",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(11, 6))

        x = np.arange(len(raw_bins))
        width = 0.8 / len(classes)

        for class_index, cls in enumerate(classes):
            values = []
            counts = []

            for b in raw_bins:
                match = next(
                    (
                        r for r in subset
                        if r["class"] == cls and r["bin"] == b
                    ),
                    None,
                )

                values.append(
                    n(match.get(metric)) * 100
                    if match and n(match.get(metric)) is not None
                    else np.nan
                )
                counts.append(
                    n(match.get("ground_truth")) if match else None
                )

            positions = x + (
                class_index - (len(classes) - 1) / 2
            ) * width

            valid_positions = [
                i for i, v in enumerate(values)
                if np.isfinite(v)
            ]

            bars = ax.bar(
                positions[valid_positions],
                [values[i] for i in valid_positions],
                width=width * 0.9,
                label=cls,
            )

            for bar, i in zip(bars, valid_positions):
                count = counts[i]
                count_text = (
                    f"n={int(count)}"
                    if count is not None
                    else "n/a"
                )

                ax.annotate(
                    f"{values[i]:.1f}%\n{count_text}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_xlabel(dimension_titles[dimension])
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, 122)
        ax.set_yticks(np.arange(0, 101, 10))
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.legend(title="Object class")

        save(filename)

        metric_description = (
            "Custom 101-point interpolated AP from the project's evaluator; this is not official KITTI AP."
            if metric == "AP"
            else "Recall calculated as true positives divided by ground-truth objects in each stratum."
        )

        caption(
            filename,
            f"{metric_description} The vertical axis represents {metric}; the horizontal axis represents separate {dimension} categories. Labels above bars show metric value and ground-truth count (n).",
        )


# 4. Heading errors and heading accuracy
rows = read_csv("heading_metrics.csv")
if rows:
    class_rows = [r for r in rows if r["class"] != "Overall"]
    names = [r["class"] for r in class_rows]
    means = [n(r["mean_error_degrees"]) for r in class_rows]
    medians = [n(r["median_error_degrees"]) for r in class_rows]

    x = np.arange(len(names))
    width = .36

    fig, ax = plt.subplots(figsize=(8, 5.5))
    b1 = ax.bar(x - width / 2, means, width, label="Mean absolute error")
    b2 = ax.bar(x + width / 2, medians, width, label="Median absolute error")
    ax.set_xticks(x, names)
    ax.set_ylabel("Absolute heading error (degrees)")
    ax.set_xlabel("Object class")
    ax.set_title("Heading Estimation Error on Matched Detections")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    ax.bar_label(b1, fmt="%.2f°", padding=3, fontsize=8)
    ax.bar_label(b2, fmt="%.2f°", padding=3, fontsize=8)
    save("heading_error.png")
    caption("heading_error.png",
            "Mean and median absolute directed yaw errors for matched detections. Errors are measured in degrees; smaller values indicate more accurate heading estimates.")

    
    # Heading accuracy: separate grouped bar chart
    fig, ax = plt.subplots(figsize=(9, 6))

    thresholds = [
        ("within_5_degrees", "Within 5°"),
        ("within_10_degrees", "Within 10°"),
        ("within_20_degrees", "Within 20°"),
    ]

    x = np.arange(len(names))
    width = 0.24

    for i, (key, label) in enumerate(thresholds):
        vals = [
            n(r[key]) * 100
            if n(r[key]) is not None
            else 0
            for r in class_rows
        ]

        positions = x + (i - 1) * width

        bars = ax.bar(
            positions,
            vals,
            width,
            label=label,
        )

        ax.bar_label(
            bars,
            labels=[f"{v:.1f}%" for v in vals],
            padding=3,
            fontsize=8,
        )

    ax.set_xticks(x, names)
    ax.set_xlabel("Object class")
    ax.set_ylabel("Matched detections within angular threshold (%)")
    ax.set_ylim(0, 115)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.set_title("Heading Accuracy at Angular Error Thresholds")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(title="Absolute yaw error")

    save("heading_accuracy.png")

    caption(
        "heading_accuracy.png",
        "Grouped bar chart showing the percentage of matched detections with absolute directed heading error within 5, 10, and 20 degrees. Each bar represents a separate angular threshold; no continuous relationship is implied.",
    )


# 5. GPU telemetry: raw file has no header.
path = R / "gpu_telemetry_raw.csv"
if path.exists():
    timestamps, util, memory, power = [], [], [], []

    with path.open(newline="") as f:
        for row in csv.reader(f):
            if len(row) < 5:
                continue
            timestamps.append(row[0].strip())
            util.append(n(row[1]))
            memory.append(n(row[2]))
            power.append(n(row[4]))

    if timestamps:
        try:
            parsed = [
                datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f")
                for t in timestamps
            ]
            start = parsed[0]
            elapsed = [(t - start).total_seconds() for t in parsed]
        except ValueError:
            elapsed = list(range(len(timestamps)))

        telemetry = [
            (util, "GPU utilization (%)", "GPU Utilization Over Time",
             "gpu_utilization.png"),
            (memory, "GPU memory used (MiB)", "GPU Memory Usage Over Time",
             "gpu_memory.png"),
            (power, "GPU power draw (W)", "GPU Power Draw Over Time",
             "gpu_power.png"),
        ]

        for values, ylabel, title, filename in telemetry:
            valid = [(t, v) for t, v in zip(elapsed, values) if v is not None]
            if not valid:
                continue

            fig, ax = plt.subplots(figsize=(10, 4.8))
            ax.plot([a for a, b in valid], [b for a, b in valid],
                    linewidth=1.3)
            ax.set_xlabel("Elapsed time (seconds)")
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=.25)
            save(filename)
            caption(filename,
                    f"GPU telemetry sampled approximately once per second. Vertical axis: {ylabel}. These are measurements during the recorded capture period, not a general hardware specification.")


# 6. Dataset statistics summary text
stats = read_csv("dataset_statistics.csv")
if stats:
    lines = ["Dataset statistics used for the experiment", ""]
    for row in stats:
        lines.append(f"{row['metric']}: {row['value']}")
    (F / "dataset_statistics_summary.txt").write_text("\n".join(lines) + "\n")


# 7. Captions for report/thesis
(F / "figure_captions.txt").write_text(
    "\n".join(captions),
    encoding="utf-8"
)

print("\nFinished. Figures saved to:", F.resolve())
print("Captions saved to:", (F / "figure_captions.txt").resolve())
