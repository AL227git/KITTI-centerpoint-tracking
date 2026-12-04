import torch
import torch.nn as nn
import torch.nn.functional as F


class CenterPointLoss(nn.Module):
    """Focal heatmap and class-specific masked regression losses."""

    def __init__(
        self,
        weights=None,
        focal_alpha=2.0,
        focal_beta=4.0,
        class_weights=(2.0, 1.0, 1.0),
    ):
        super().__init__()
        self.weights = weights or {
            "heatmap": 1.0,
            "reg": 1.0,
            "height": 1.0,
            "dim": 1.0,
            "rot": 1.0,
        }
        self.alpha = float(focal_alpha)
        self.beta = float(focal_beta)
        self.register_buffer(
            "class_weights",
            torch.as_tensor(class_weights, dtype=torch.float32),
        )

    @staticmethod
    def _check(name, tensor):
        if not torch.isfinite(tensor).all():
            raise FloatingPointError(f"NaN/Inf detected in {name}")

    def _weights(self, classes, device):
        weights = self.class_weights.to(device=device)
        if weights.numel() != classes:
            raise ValueError(
                f"class_weights has {weights.numel()} entries; "
                f"model predicts {classes} classes"
            )
        return weights

    def _focal_loss(self, logits, target):
        self._check("heatmap logits", logits)
        self._check("heatmap target", target)
        if torch.any((target < 0) | (target > 1)):
            raise ValueError("Heatmap targets must be in [0, 1]")

        pred = logits.float().sigmoid().clamp(1e-5, 1.0 - 1e-5)
        positive = target.eq(1).float()
        negative = target.lt(1).float()
        pos = -torch.log(pred) * (1.0 - pred).pow(self.alpha) * positive
        neg = (
            -torch.log1p(-pred) * pred.pow(self.alpha)
            * (1.0 - target).pow(self.beta) * negative
        )

        weights = self._weights(logits.shape[1], logits.device)
        losses = []
        for cls in range(logits.shape[1]):
            normalizer = positive[:, cls].sum().clamp_min(1.0)
            losses.append(
                (pos[:, cls].sum() + neg[:, cls].sum()) / normalizer
            )
        losses = torch.stack(losses)
        return (losses * weights).sum() / weights.sum().clamp_min(1e-6)

    def _masked_smooth_l1(self, name, pred, target, mask):
        if pred.shape != target.shape or pred.ndim != 5:
            raise ValueError(
                f"{name} requires matching B,C,D,H,W tensors; "
                f"got {pred.shape} and {target.shape}"
            )
        expected_mask = (
            pred.shape[0], pred.shape[1], pred.shape[3], pred.shape[4]
        )
        if mask.shape != expected_mask:
            raise ValueError(
                f"{name} mask shape {mask.shape}; expected {expected_mask}"
            )

        weights = self._weights(pred.shape[1], pred.device)
        class_losses = []
        for cls in range(pred.shape[1]):
            selected = mask[:, cls].unsqueeze(1).expand_as(pred[:, cls])
            p = pred[:, cls][selected].float()
            t = target[:, cls][selected].float()
            self._check(f"{name} predictions", p)
            self._check(f"{name} targets", t)
            if p.numel() == 0:
                class_losses.append(pred[:, cls].sum() * 0.0)
            else:
                class_losses.append(F.smooth_l1_loss(p, t, beta=1.0))

        values = torch.stack(class_losses)
        return (values * weights).sum() / weights.sum().clamp_min(1e-6)

    def _rotation_loss(self, pred, target, mask):
        if pred.shape != target.shape or pred.ndim != 5:
            raise ValueError("Rotation requires matching B,C,2,H,W tensors")
        weights = self._weights(pred.shape[1], pred.device)
        class_losses = []
        for cls in range(pred.shape[1]):
            p = pred[:, cls].float()
            t = target[:, cls].float()
            p = p / torch.linalg.vector_norm(
                p, dim=1, keepdim=True
            ).clamp_min(1e-6)
            selected = mask[:, cls].unsqueeze(1).expand_as(p)
            p = p[selected].reshape(-1, 2)
            t = t[selected].reshape(-1, 2)
            self._check("rotation predictions", p)
            self._check("rotation targets", t)
            if p.numel() == 0:
                class_losses.append(pred[:, cls].sum() * 0.0)
            else:
                similarity = (p * t).sum(dim=1).clamp(-1.0, 1.0)
                class_losses.append((1.0 - similarity).mean())

        values = torch.stack(class_losses)
        return (values * weights).sum() / weights.sum().clamp_min(1e-6)

    def forward(self, predictions, targets):
        mask = targets["mask"]
        losses = {
            "heatmap": self._focal_loss(
                predictions["heatmap"], targets["heatmap"]
            ),
            "reg": self._masked_smooth_l1(
                "reg", predictions["reg"], targets["reg"], mask
            ),
            "height": self._masked_smooth_l1(
                "height", predictions["height"], targets["height"], mask
            ),
            "dim": self._masked_smooth_l1(
                "dim", predictions["dim"], targets["dim"], mask
            ),
            "rot": self._rotation_loss(
                predictions["rot"], targets["rot"], mask
            ),
        }
        total = sum(
            float(self.weights.get(key, 1.0)) * value
            for key, value in losses.items()
        )
        self._check("total loss", total)
        return total, {**losses, "total": total}
