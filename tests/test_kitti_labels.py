from datasets.kitti_labels import parse_label_line


def test_parse_kitti_label():
    obj = parse_label_line(
        "Car 0.00 0 1.57 10 20 30 40 1.5 1.6 4.0 1.0 2.0 15.0 0.25"
    )
    assert obj.name == "Car"
    assert obj.height == 1.5
    assert obj.width == 1.6
    assert obj.length == 4.0
    assert obj.location_camera == (1.0, 2.0, 15.0)
    assert obj.rotation_y == 0.25
    assert obj.score is None


def test_parse_detection_with_score():
    obj = parse_label_line(
        "Car 0 0 0 0 0 1 1 1.5 1.6 4.0 1 2 15 0.25 0.91"
    )
    assert obj.score == 0.91
