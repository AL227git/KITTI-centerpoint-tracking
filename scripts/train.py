from __future__ import annotations

import sys
import time
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from datasets.kitti_dataset import KittiDataset
from models.centerpoint import CenterPoint
from training.targets import build_targets
from training.loss import CenterPointLoss
from models.voxelization import Voxelizer, CachedVoxelizer
from evaluation.split import get_validation_split
from evaluation.kitti_eval import evaluate_kitti
from scripts.inference import decode_predictions, CLASSES


def collate_fn(batch):
    return batch


def prepare_batch(samples, voxelizer, device):
    voxels, coords, counts = [], [], []

    for i, sample in enumerate(samples):
        points = np.asarray(sample["points"])
        if not np.isfinite(points).all():
            raise FloatingPointError(
                f"Non-finite LiDAR points in sample {sample.get('sample_id', 'unknown')}"
            )

        sample_id = sample["sample_id"]
        v, c, n = voxelizer(points, sample_id)

        if len(v):
            if not (np.isfinite(v).all()):
                raise FloatingPointError(
                    f"Non-finite voxel values in sample {sample_id}"
                )
            voxels.append(v)
            coords.append(np.column_stack([
                np.full(len(c), i, dtype=np.int32), c
            ]))
            counts.append(n)

    if voxels:
        voxels = np.concatenate(voxels)
        coords = np.concatenate(coords)
        counts = np.concatenate(counts)
    else:
        voxels = np.zeros(
            (0, voxelizer.max_points, 4), np.float32
        )
        coords = np.zeros((0, 4), np.int32)
        counts = np.zeros(0, np.int32)

    tensors = (
        torch.from_numpy(voxels),
        torch.from_numpy(coords).long(),
        torch.from_numpy(counts).long(),
    )

    if device.type == "cuda":
        tensors = tuple(
            x.pin_memory().to(device, non_blocking=True)
            for x in tensors
        )
    else:
        tensors = tuple(x.to(device) for x in tensors)

    return tensors


def run_epoch(model, loader, voxelizer, criterion,
              optimizer, device, training=True, grad_clip=1.0):

    model.train(training)
    total_loss = 0.0
    successful_batches = 0
    skipped_batches = 0

    progress_bar = tqdm(
        loader,
        desc="Training" if training else "Validation"
    )

    for batch_index, samples in enumerate(progress_bar, 1):
        if training:
            optimizer.zero_grad(set_to_none=True)

        try:
            voxels, coords, counts = prepare_batch(
                samples, voxelizer, device
            )

            # Full FP32 forward pass: deliberately disable FP16 autocast.
            with torch.set_grad_enabled(training):
                predictions = model(
                    voxels, coords, counts,
                    batch_size=len(samples),
                )

                if not all(
                    torch.isfinite(value).all()
                    for value in predictions.values()
                    if torch.is_tensor(value) and value.is_floating_point()
                ):
                    raise FloatingPointError("Non-finite model prediction")

                targets = build_targets(
                    samples,
                    output_size=predictions["heatmap"].shape[-2:],
                    device=device,
                    model=model,
                )

                predictions = {
                    key: value.float()
                    if torch.is_tensor(value) and value.is_floating_point()
                    else value
                    for key, value in predictions.items()
                }

                loss, loss_dict = criterion(predictions, targets)

                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite training loss")

                if training:
                    loss.backward()

                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(),
                        max_norm=grad_clip,
                        error_if_nonfinite=False,
                    )

                    if not torch.isfinite(grad_norm):
                        optimizer.zero_grad(set_to_none=True)
                        raise FloatingPointError(
                            "Non-finite gradient norm; optimizer step skipped"
                        )

                    optimizer.step()

            batch_loss = float(loss.detach().item())
            total_loss += batch_loss
            successful_batches += 1

            progress = {
                "loss": f"{batch_loss:.4f}",
                "avg": f"{total_loss / successful_batches:.4f}",
                "skipped": skipped_batches,
            }
            progress.update({
                key: f"{value.detach().item() if torch.is_tensor(value) else float(value):.3f}"
                for key, value in loss_dict.items()
            })
            progress_bar.set_postfix(progress)

        except FloatingPointError as error:
            skipped_batches += 1
            if training:
                optimizer.zero_grad(set_to_none=True)
            print(
                f"\nWARNING: Skipping {'training' if training else 'validation'} "
                f"batch {batch_index}: {error}",
                flush=True,
            )
            continue

    if successful_batches == 0:
        raise RuntimeError(
            "Every batch in this epoch was invalid. "
            "Check the dataset, voxelizer, model, and loss implementation."
        )

    average_loss = total_loss / successful_batches
    print(
        f"{'Training' if training else 'Validation'} batches: "
        f"{successful_batches} successful, {skipped_batches} skipped",
        flush=True,
    )
    return average_loss


def atomic_save(checkpoint, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(destination)



def evaluate_validation_ap(model, dataset, voxelizer, device, output_dir):
    """
    Evaluate the exact fixed validation subset using the project's
    existing decoder and KITTI evaluator.
    """
    model.eval()

    all_predictions = {}

    with torch.no_grad():
        for index in tqdm(
            range(len(dataset)),
            desc="Validation AP",
        ):
            sample = dataset[index]

            voxels, coordinates, counts = voxelizer(
                np.asarray(sample["points"])
            )

            if len(voxels):
                v = torch.from_numpy(voxels).to(device)
                c = torch.from_numpy(coordinates).long().to(device)
                n = torch.from_numpy(counts).long().to(device)
            else:
                v = torch.zeros(
                    (0, voxelizer.max_points, 4),
                    dtype=torch.float32,
                    device=device,
                )
                c = torch.zeros(
                    (0, 4),
                    dtype=torch.long,
                    device=device,
                )
                n = torch.zeros(
                    (0,),
                    dtype=torch.long,
                    device=device,
                )

            predictions = model(
                v, c, n, batch_size=1
            )

            boxes = decode_predictions(
                predictions,
                threshold=0.2,
                topk=100,
            )[0]

            boxes = [
                [
                    float(value.detach().cpu().item())
                    if torch.is_tensor(value)
                    else float(value)
                    for value in box
                ]
                for box in boxes
            ]

            all_predictions[str(sample["sample_id"])] = boxes

    report = evaluate_kitti(
        dataset=dataset,
        predictions=all_predictions,
        output_dir=output_dir,
    )

    return report


def append_history(path, row):
    fields = [
        "epoch",
        "train_loss",
        "val_loss",
        "car_ap",
        "pedestrian_ap",
        "cyclist_ap",
        "map",
        "learning_rate",
        "best_car_ap",
        "epochs_without_improvement",
        "minutes",
    ]

    write_header = not path.exists() or path.stat().st_size == 0

    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)

        if write_header:
            writer.writeheader()

        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--root", type=Path, default=Path("data/kitti"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--checkpoint", type=Path, default=None)

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/car_v3"),
    )

    parser.add_argument("--device", default="cuda")
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-voxels", type=int, default=60000)
    parser.add_argument("--voxel-cache", type=Path, default=None)

    parser.add_argument(
        "--split-file",
        type=Path,
        default=Path("results/baseline/validation_indices.pt"),
    )

    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--min-delta", type=float, default=0.001)

    parser.add_argument(
        "--eval-ap-every",
        type=int,
        default=1,
        help="Evaluate AP every N epochs. Final epoch is always evaluated.",
    )

    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.workers < 0:
        parser.error("--workers cannot be negative")
    if args.lr <= 0:
        parser.error("--lr must be positive")
    if args.max_voxels < 1:
        parser.error("--max-voxels must be at least 1")
    if args.patience < 1:
        parser.error("--patience must be at least 1")
    if args.grad_clip <= 0:
        parser.error("--grad-clip must be positive")

    if args.eval_ap_every < 1:
        raise ValueError("--eval-ap-every must be at least 1")

    device = torch.device(
        args.device
        if args.device == "cpu" or torch.cuda.is_available()
        else "cpu"
    )

    print(f"Using device: {device}", flush=True)
    print("Precision: FP32", flush=True)
    print(f"Output directory: {args.output}", flush=True)

    torch.manual_seed(42)
    np.random.seed(42)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(42)

    args.output.mkdir(parents=True, exist_ok=True)

    cache_dir = args.voxel_cache
    if cache_dir is None:
        cache_dir = args.root / f"voxel_cache_{args.max_voxels}"

    voxelizer = CachedVoxelizer(
        Voxelizer(max_voxels=args.max_voxels),
        str(cache_dir),
    )

    eval_voxelizer = Voxelizer(
        max_voxels=args.max_voxels
    )

    print(f"Maximum voxels: {args.max_voxels}")
    print(f"Voxel cache: {cache_dir}")

    full_dataset = KittiDataset(
        args.root,
        split="training",
        load_labels=True,
        require_images=False,
    )

    # This is the same saved split used by scripts/evaluate.py.
    val_set = get_validation_split(
        full_dataset,
        split_file=args.split_file,
        seed=42,
    )

    val_indices = [int(i) for i in val_set.indices]
    val_index_set = set(val_indices)

    train_indices = [
        i for i in range(len(full_dataset))
        if i not in val_index_set
    ]

    train_set = Subset(full_dataset, train_indices)

    if set(train_indices).intersection(val_index_set):
        raise RuntimeError("Training and validation splits overlap.")

    if len(train_indices) + len(val_indices) != len(full_dataset):
        raise RuntimeError("Training and validation split is incomplete.")

    print(f"Total samples: {len(full_dataset)}")
    print(f"Training samples: {len(train_set)}")
    print(f"Validation samples: {len(val_set)}")

    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )

    model = CenterPoint(num_classes=3).to(device)
    criterion = CenterPointLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=5e-4,
    )

    # Maximize Car AP rather than minimizing validation loss.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
        threshold=args.min_delta,
        threshold_mode="abs",
        min_lr=1e-6,
    )

    start_epoch = 0
    best_car_ap = -1.0
    best_map = -1.0
    epochs_without_improvement = 0

    # Never automatically load an old experiment.
    if args.checkpoint is not None:
        if not args.checkpoint.is_file():
            raise FileNotFoundError(args.checkpoint)

        checkpoint = torch.load(
            args.checkpoint,
            map_location=device,
            weights_only=False,
        )

        # Prevent accidentally resuming an old StepLR/val-loss experiment.
        if checkpoint.get("monitor") != "car_ap":
            raise RuntimeError(
                "This checkpoint was not created by the AP-monitored "
                "training script. Start a fresh experiment instead."
            )

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])

        start_epoch = int(checkpoint["epoch"])
        best_car_ap = float(checkpoint["best_car_ap"])
        best_map = float(checkpoint["best_map"])
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )

        for group in optimizer.param_groups:
            group["lr"] = args.lr

        print(
            f"Resumed at epoch {start_epoch}; "
            f"best Car AP={best_car_ap:.4f}",
            flush=True,
        )

    else:
        print("Starting a fresh experiment.", flush=True)

    history_path = args.output / "training_history.csv"

    if start_epoch == 0 and history_path.exists():
        raise RuntimeError(
            f"{history_path} already exists. "
            "Choose a new --output directory to avoid overwriting history."
        )

    if start_epoch >= args.epochs:
        print("Checkpoint already reached the requested epoch count.")
        return

    for epoch in range(start_epoch, args.epochs):
        epoch_start = time.time()
        epoch_number = epoch + 1

        train_loss = run_epoch(
            model,
            train_loader,
            voxelizer,
            criterion,
            optimizer,
            device,
            training=True,
            grad_clip=args.grad_clip,
        )

        val_loss = run_epoch(
            model,
            val_loader,
            voxelizer,
            criterion,
            optimizer,
            device,
            training=False,
            grad_clip=args.grad_clip,
        )

        should_evaluate = (
            epoch_number % args.eval_ap_every == 0
            or epoch_number == args.epochs
        )

        car_ap = None
        pedestrian_ap = None
        cyclist_ap = None
        mean_ap = None
        improved = False

        if should_evaluate:
            epoch_eval_dir = (
                args.output / "ap_evaluations" / f"epoch_{epoch_number:03d}"
            )

            report = evaluate_validation_ap(
                model,
                val_set,
                eval_voxelizer,
                device,
                epoch_eval_dir,
            )

            car_ap = float(report["Car"]["ap"])
            pedestrian_ap = float(report["Pedestrian"]["ap"])
            cyclist_ap = float(report["Cyclist"]["ap"])
            mean_ap = float(report["mAP"])

            improved = (
                car_ap > best_car_ap + args.min_delta
                or (
                    abs(car_ap - best_car_ap) <= args.min_delta
                    and mean_ap > best_map + args.min_delta
                )
            )

            scheduler.step(car_ap)

            if improved:
                best_car_ap = car_ap
                best_map = mean_ap
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

        lr = float(optimizer.param_groups[0]["lr"])
        elapsed_minutes = (time.time() - epoch_start) / 60.0

        print(
            f"\nEpoch [{epoch_number}/{args.epochs}] "
            f"Train Loss={train_loss:.5f} "
            f"Val Loss={val_loss:.5f} "
            f"LR={lr:.8f}",
            flush=True,
        )

        if should_evaluate:
            print(
                f"Car AP={car_ap:.4f} "
                f"Pedestrian AP={pedestrian_ap:.4f} "
                f"Cyclist AP={cyclist_ap:.4f} "
                f"mAP={mean_ap:.4f}",
                flush=True,
            )

            print(
                f"Best Car AP={best_car_ap:.4f} "
                f"| No improvement: "
                f"{epochs_without_improvement}/{args.patience}",
                flush=True,
            )

        state = {
            "epoch": epoch_number,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "train_loss": train_loss,
            "val_loss": val_loss,
            "car_ap": car_ap,
            "pedestrian_ap": pedestrian_ap,
            "cyclist_ap": cyclist_ap,
            "map": mean_ap,
            "best_car_ap": best_car_ap,
            "best_map": best_map,
            "epochs_without_improvement": epochs_without_improvement,
            "monitor": "car_ap",
            "args": vars(args),
        }
        # Save every completed epoch.
        atomic_save(
            state,
            args.output / f"centerpoint_{epoch_number}.pth",
        )

        # Save the latest checkpoint.
        atomic_save(
            state,
            args.output / "centerpoint_last.pth",
        )

        # Save the best checkpoint.
        if improved:
            atomic_save(
                state,
                args.output / "centerpoint_best.pth",
            )
            print("Saved new best Car AP checkpoint.", flush=True)

        append_history(
            history_path,
            {
                "epoch": epoch_number,
                "train_loss": f"{train_loss:.6f}",
                "val_loss": f"{val_loss:.6f}",
                "car_ap": "" if car_ap is None else f"{car_ap:.6f}",
                "pedestrian_ap": (
                    "" if pedestrian_ap is None
                    else f"{pedestrian_ap:.6f}"
                ),
                "cyclist_ap": (
                    "" if cyclist_ap is None
                    else f"{cyclist_ap:.6f}"
                ),
                "map": "" if mean_ap is None else f"{mean_ap:.6f}",
                "learning_rate": f"{lr:.8f}",
                "best_car_ap": f"{best_car_ap:.6f}",
                "epochs_without_improvement": epochs_without_improvement,
                "minutes": f"{elapsed_minutes:.2f}",
            },
        )

        print(
            f"Saved epoch checkpoint and training history "
            f"({elapsed_minutes:.2f} minutes).",
            flush=True,
        )

        if (
            should_evaluate
            and epochs_without_improvement >= args.patience
        ):
            print(
                f"\nEarly stopping at epoch {epoch_number}. "
                f"Best Car AP={best_car_ap:.4f}, "
                f"best mAP={best_map:.4f}",
                flush=True,
            )
            break

    print("\nTraining finished.", flush=True)
    print(f"Checkpoints: {args.output}")
    print(f"History CSV: {history_path}")
    print(f"Best Car AP: {best_car_ap:.4f}")
    print(f"Best mAP: {best_map:.4f}")


if __name__ == "__main__":
    main()
