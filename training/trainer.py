
from pathlib import Path
import torch
from .targets import build_targets


class Trainer:
    def __init__(self, model, optimizer, criterion, device="cuda",
                 scheduler=None, grad_clip=10.0):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.device = torch.device(device)
        self.scheduler = scheduler
        self.grad_clip = grad_clip
        self.epoch = 0

    def run_epoch(self, loader, prepare_batch, training=True):
        self.model.train(training)
        totals, steps = {}, 0

        for idx, samples in enumerate(loader):
            if training:
                self.optimizer.zero_grad(set_to_none=True)

            batch = prepare_batch(samples, self.device)

            with torch.set_grad_enabled(training):
                predictions = self.model(
                    batch["voxels"], batch["coordinates"],
                    batch["num_points"], batch_size=len(samples)
                )
                targets = build_targets(
                    samples, predictions["heatmap"].shape[-2:],
                    self.device, self.model
                )
                loss, losses = self.criterion(predictions, targets)

                if not torch.isfinite(loss).all():
                    raise FloatingPointError(
                        f"Invalid loss: epoch {self.epoch}, batch {idx}"
                    )

                if training:
                    loss.backward()
                    if self.grad_clip:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip,
                            error_if_nonfinite=True
                        )
                    self.optimizer.step()

            for key, value in losses.items():
                totals[key] = totals.get(key, 0.0) + value.detach().item()

            steps += 1

        return {k: v / max(steps, 1) for k, v in totals.items()}

    def fit(self, train_loader, prepare_batch, epochs,
            val_loader=None, checkpoint_dir="checkpoints"):
        path = Path(checkpoint_dir)
        path.mkdir(parents=True, exist_ok=True)
        history = []

        for _ in range(epochs):
            self.epoch += 1

            train = self.run_epoch(train_loader, prepare_batch)
            val = (
                self.run_epoch(val_loader, prepare_batch, training=False)
                if val_loader is not None else {}
            )

            if self.scheduler:
                self.scheduler.step()

            record = {"epoch": self.epoch, "train": train, "val": val}
            history.append(record)

            print(
                f"Epoch {self.epoch}: "
                f"train={train.get('total', 0):.4f} "
                f"val={val.get('total', 0):.4f}"
            )

            self.save(path / "latest.pth")

        return history

    def save(self, path):
        torch.save({
            "epoch": self.epoch,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
        }, path)

    def load(self, path, load_optimizer=True):
        ckpt = torch.load(
            path, map_location=self.device, weights_only=False
        )
        self.model.load_state_dict(ckpt.get("model", ckpt))

        if load_optimizer and "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])

        if self.scheduler and ckpt.get("scheduler"):
            self.scheduler.load_state_dict(ckpt["scheduler"])

        self.epoch = ckpt.get("epoch", 0)
        return self.epoch
