from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class KittiObject:
    name: str
    truncation: float
    occlusion: int
    alpha: float
    bbox_2d: tuple[float, float, float, float]
    height: float
    width: float
    length: float
    location_camera: tuple[float, float, float]
    rotation_y: float
    score: float | None = None


def parse_label_line(line: str) -> KittiObject:
    fields = line.split()
    if len(fields) not in (15, 16):
        raise ValueError(f"Expected 15 or 16 KITTI label fields, got {len(fields)}: {line!r}")

    return KittiObject(
        name=fields[0],
        truncation=float(fields[1]),
        occlusion=int(fields[2]),
        alpha=float(fields[3]),
        bbox_2d=tuple(float(v) for v in fields[4:8]),
        height=float(fields[8]),
        width=float(fields[9]),
        length=float(fields[10]),
        location_camera=tuple(float(v) for v in fields[11:14]),
        rotation_y=float(fields[14]),
        score=float(fields[15]) if len(fields) == 16 else None,
    )


def read_label_file(path: str | Path) -> list[KittiObject]:
    path = Path(path)
    objects = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            objects.append(parse_label_line(line))
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Could not parse {path}:{line_number}: {exc}") from exc
    return objects
