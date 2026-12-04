import torch
from scripts.inference import decode_predictions


def test_decode_predictions_empty():
    predictions = {
        "heatmap": torch.full((1, 3, 4, 4), -100.0),
        "reg": torch.zeros(1, 2, 4, 4),
        "height": torch.zeros(1, 1, 4, 4),
        "dim": torch.zeros(1, 3, 4, 4),
        "rot": torch.zeros(1, 2, 4, 4),
    }
    result = decode_predictions(
        predictions, score_threshold=0.5, topk=10
    )
    assert len(result) == 1
    assert result[0] == []


def test_decode_predictions_shape_and_threshold():
    predictions = {
        "heatmap": torch.full((1, 3, 4, 4), -10.0),
        "reg": torch.zeros(1, 2, 4, 4),
        "height": torch.zeros(1, 1, 4, 4),
        "dim": torch.zeros(1, 3, 4, 4),
        "rot": torch.zeros(1, 2, 4, 4),
    }
    predictions["heatmap"][0, 0, 2, 1] = 10.0
    result = decode_predictions(
        predictions, score_threshold=0.5, topk=5
    )
    assert len(result) == 1
    assert len(result[0]) == 1
    assert len(result[0][0]) == 9
    assert result[0][0][-1] == 0


def test_decode_predictions_topk():
    predictions = {
        "heatmap": torch.ones(1, 3, 4, 4) * 5,
        "reg": torch.zeros(1, 2, 4, 4),
        "height": torch.zeros(1, 1, 4, 4),
        "dim": torch.zeros(1, 3, 4, 4),
        "rot": torch.zeros(1, 2, 4, 4),
    }
    result = decode_predictions(
        predictions, score_threshold=0.1, topk=3
    )
    assert len(result[0]) == 3
