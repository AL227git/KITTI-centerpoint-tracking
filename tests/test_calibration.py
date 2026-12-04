import numpy as np

from datasets.calibration import Calibration


def identity_calibration():
    return Calibration(
        P2=np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float),
        R0_rect=np.eye(3),
        Tr_velo_to_cam=np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=float
        ),
    )


def test_lidar_camera_round_trip():
    calib = identity_calibration()
    points = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]])
    recovered = calib.camera_to_lidar(calib.lidar_to_camera(points))
    np.testing.assert_allclose(recovered, points)


def test_project_points():
    calib = identity_calibration()
    pixels, valid = calib.project_lidar_to_image(np.array([[2.0, 4.0, 2.0], [1, 1, -1]]))
    assert valid.tolist() == [True, False]
    np.testing.assert_allclose(pixels[0], [1.0, 2.0])
    assert np.isnan(pixels[1]).all()
