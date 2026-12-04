import math
import numpy as np
import torch

CLASSES = {"Car": 0, "Pedestrian": 1, "Cyclist": 2}


def _gaussian_radius(height, width, overlap=0.1):
    height = max(float(height), 1.0)
    width = max(float(width), 1.0)
    b = height + width
    c = height * width * (1.0 - overlap) / (1.0 + overlap)
    discriminant = max(0.0, b * b - 4.0 * c)
    return max(1, int((b - math.sqrt(discriminant)) / 2.0))


def _draw_gaussian(heatmap, x, y, radius):
    diameter = 2 * radius + 1
    sigma = max(diameter / 6.0, 1e-3)
    coords = torch.arange(-radius, radius + 1, device=heatmap.device)
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    gaussian = torch.exp(
        -(xx.float().square() + yy.float().square()) / (2.0 * sigma**2)
    )
    h, w = heatmap.shape
    x1, x2 = max(0, x - radius), min(w, x + radius + 1)
    y1, y2 = max(0, y - radius), min(h, y + radius + 1)
    if x1 >= x2 or y1 >= y2:
        return
    patch = gaussian[
        y1 - y + radius:y2 - y + radius,
        x1 - x + radius:x2 - x + radius,
    ]
    heatmap[y1:y2, x1:x2] = torch.maximum(
        heatmap[y1:y2, x1:x2], patch
    )


def _box_to_lidar(obj, calibration):
    """KITTI camera bottom-center -> LiDAR geometric-center box."""
    h, w, length = float(obj.height), float(obj.width), float(obj.length)
    yaw = float(obj.rotation_y)
    if not all(math.isfinite(v) and v > 0 for v in (h, w, length)):
        raise ValueError(f"Invalid dimensions for {obj.name}")
    if not math.isfinite(yaw):
        raise ValueError(f"Invalid yaw for {obj.name}")
    location = np.asarray(obj.location_camera, dtype=np.float32)
    if location.shape != (3,) or not np.isfinite(location).all():
        raise ValueError(f"Invalid location for {obj.name}")

    center_camera = location.copy()
    center_camera[1] -= h / 2.0
    direction = np.asarray(
        [math.cos(yaw), 0.0, -math.sin(yaw)], dtype=np.float32
    )
    points = np.asarray(
        calibration.camera_to_lidar(
            np.stack([center_camera, center_camera + direction])
        ),
        dtype=np.float32,
    )
    if points.shape != (2, 3) or not np.isfinite(points).all():
        raise ValueError(f"Invalid coordinate conversion for {obj.name}")
    heading = points[1] - points[0]
    lidar_yaw = math.atan2(float(heading[1]), float(heading[0]))
    return points[0], (length, w, h), lidar_yaw


def build_targets(
    samples, output_size, device, model,
    classes=CLASSES, max_objects=500,
):
    """
    Class-specific targets:
      heatmap B,C,H,W; reg B,C,2,H,W; height B,C,1,H,W;
      dim B,C,3,H,W; rot B,C,2,H,W; mask B,C,H,W.

    Collisions are resolved independently per class. Only the object
    nearest the cell center owns a given class/cell regression target and
    receives that cell's Gaussian center. Different classes may share cells.
    """
    out_h, out_w = map(int, output_size)
    device = torch.device(device)
    ordered_classes = sorted(classes.items(), key=lambda item: item[1])
    num_classes = len(ordered_classes)

    voxel_size = getattr(model, "voxel_size", (0.05, 0.05, 0.1))
    pc_range = getattr(
        model, "point_cloud_range",
        (-1.0, -40.0, -3.0, 70.4, 40.0, 1.0),
    )
    downsample = float(getattr(model, "downsample", 2))
    x_min, y_min = float(pc_range[0]), float(pc_range[1])
    sx = float(voxel_size[0]) * downsample
    sy = float(voxel_size[1]) * downsample

    batch_size = len(samples)
    heatmap = torch.zeros(
        batch_size, num_classes, out_h, out_w, device=device
    )
    reg = torch.zeros(
        batch_size, num_classes, 2, out_h, out_w, device=device
    )
    height = torch.zeros(
        batch_size, num_classes, 1, out_h, out_w, device=device
    )
    dim = torch.zeros(
        batch_size, num_classes, 3, out_h, out_w, device=device
    )
    rot = torch.zeros(
        batch_size, num_classes, 2, out_h, out_w, device=device
    )
    mask = torch.zeros(
        batch_size, num_classes, out_h, out_w,
        dtype=torch.bool, device=device,
    )
    best_distance = torch.full(
        (batch_size, num_classes, out_h, out_w),
        float("inf"), device=device,
    )

    for b, sample in enumerate(samples):
        calibration = sample["calibration"]
        for obj in sample.get("objects", [])[:max_objects]:
            cls = classes.get(obj.name)
            if cls is None or not (0 <= cls < num_classes):
                continue

            center, dims, yaw = _box_to_lidar(obj, calibration)
            if not all(
                math.isfinite(float(v)) for v in (*center, *dims, yaw)
            ):
                continue
            x, y, z = map(float, center)
            length, box_width, box_height = map(float, dims)

            fx, fy = (x - x_min) / sx, (y - y_min) / sy
            ix, iy = math.floor(fx), math.floor(fy)
            if not (0 <= ix < out_w and 0 <= iy < out_h):
                continue

            ox, oy = fx - ix, fy - iy
            distance = (ox - 0.5) ** 2 + (oy - 0.5) ** 2
            if distance >= float(best_distance[b, cls, iy, ix]):
                continue

            best_distance[b, cls, iy, ix] = distance
            mask[b, cls, iy, ix] = True
            reg[b, cls, :, iy, ix] = torch.tensor(
                [ox, oy], dtype=torch.float32, device=device
            )
            height[b, cls, 0, iy, ix] = z
            dim[b, cls, :, iy, ix] = torch.log(
                torch.tensor(
                    [length, box_width, box_height],
                    dtype=torch.float32, device=device,
                ).clamp_min(1e-3)
            )
            rot[b, cls, :, iy, ix] = torch.tensor(
                [math.sin(yaw), math.cos(yaw)],
                dtype=torch.float32, device=device,
            )

    # Draw heatmap centers after collision ownership is finalized.
    for b in range(batch_size):
        for cls in range(num_classes):
            ys, xs = torch.where(mask[b, cls])
            for iy, ix in zip(ys.tolist(), xs.tolist()):
                length, box_width, _ = torch.exp(
                    dim[b, cls, :, iy, ix]
                ).tolist()
                radius = _gaussian_radius(
                    max(1.0, box_width / sy),
                    max(1.0, length / sx),
                )
                _draw_gaussian(heatmap[b, cls], ix, iy, radius)

    return {
        "heatmap": heatmap,
        "reg": reg,
        "height": height,
        "dim": dim,
        "rot": rot,
        "mask": mask,
    }
