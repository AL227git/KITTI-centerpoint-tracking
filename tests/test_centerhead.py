import torch
from models.centerhead import CenterHead


def test_centerhead_output_shapes():
    model = CenterHead(in_channels=32, num_classes=3)
    output = model(torch.randn(2, 32, 20, 30))

    assert output["heatmap"].shape == (2, 3, 20, 30)
    assert output["reg"].shape == (2, 2, 20, 30)
    assert output["height"].shape == (2, 1, 20, 30)
    assert output["dim"].shape == (2, 3, 20, 30)
    assert output["rot"].shape == (2, 2, 20, 30)


def test_centerhead_backward():
    model = CenterHead(in_channels=32, num_classes=3)
    x = torch.randn(1, 32, 12, 12, requires_grad=True)
    output = model(x)
    sum(v.mean() for v in output.values()).backward()
    assert x.grad is not None
