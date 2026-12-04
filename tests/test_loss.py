import torch
from training.loss import CenterPointLoss


def _data():
    predictions = {
        "heatmap": torch.randn(2, 3, 8, 8, requires_grad=True),
        "reg": torch.randn(2, 2, 8, 8, requires_grad=True),
        "height": torch.randn(2, 1, 8, 8, requires_grad=True),
        "dim": torch.randn(2, 3, 8, 8, requires_grad=True),
        "rot": torch.randn(2, 2, 8, 8, requires_grad=True),
    }
    targets = {
        "heatmap": torch.zeros(2, 3, 8, 8),
        "reg": torch.zeros(2, 2, 8, 8),
        "height": torch.zeros(2, 1, 8, 8),
        "dim": torch.zeros(2, 3, 8, 8),
        "rot": torch.zeros(2, 2, 8, 8),
        "mask": torch.zeros(2, 8, 8, dtype=torch.bool),
    }
    targets["heatmap"][0, 1, 3, 4] = 1
    targets["mask"][0, 3, 4] = True
    return predictions, targets


def test_loss_finite():
    predictions, targets = _data()
    loss, parts = CenterPointLoss()(predictions, targets)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(v) for v in parts.values())


def test_loss_backward():
    predictions, targets = _data()
    loss, _ = CenterPointLoss()(predictions, targets)
    loss.backward()
    assert predictions["heatmap"].grad is not None
    assert predictions["reg"].grad is not None


def test_empty_mask_regression_loss_is_zero():
    predictions, targets = _data()
    targets["mask"].zero_()
    _, parts = CenterPointLoss()(predictions, targets)
    for key in ("reg", "height", "dim", "rot"):
        assert parts[key].item() == 0
