"""Pure helpers for translating YOLO output to Label Studio data."""

import math
from typing import Dict, Iterable


def parse_class_map(value: str) -> Dict[int, str]:
    """Parse ``0:Capsule,1:Other`` into a YOLO class-id to LS-label mapping."""
    mapping: Dict[int, str] = {}
    for item in value.split(","):
        class_id, separator, label = item.strip().partition(":")
        if not separator or not label:
            raise ValueError(
                "YOLO_CLASS_MAP must use comma-separated 'class_id:Label' entries."
            )
        mapping[int(class_id)] = label.strip()
    return mapping


def xyxy_to_rectangle(
    xyxy: Iterable[float], image_width: int, image_height: int
) -> Dict[str, float]:
    """Convert pixel xyxy coordinates to Label Studio percentage coordinates."""
    x1, y1, x2, y2 = (float(value) for value in xyxy)
    x1 = min(max(x1, 0.0), float(image_width))
    y1 = min(max(y1, 0.0), float(image_height))
    x2 = min(max(x2, x1), float(image_width))
    y2 = min(max(y2, y1), float(image_height))
    return {
        "x": x1 / image_width * 100,
        "y": y1 / image_height * 100,
        "width": (x2 - x1) / image_width * 100,
        "height": (y2 - y1) / image_height * 100,
        "rotation": 0,
    }


def xyxyxyxy_to_rotated_rectangle(
    corners: Iterable[Iterable[float]], image_width: int, image_height: int
) -> Dict[str, float]:
    """Convert YOLO OBB corner pixels to a rotated Label Studio rectangle."""
    points = [(float(x), float(y)) for x, y in corners]
    if len(points) != 4:
        raise ValueError("YOLO OBB predictions must contain exactly four corners.")

    (x0, y0), (x1, y1), _, (x3, y3) = points
    center_x = sum(x for x, _ in points) / 4
    center_y = sum(y for _, y in points) / 4
    width = math.hypot(x1 - x0, y1 - y0)
    height = math.hypot(x3 - x0, y3 - y0)
    rotation = math.degrees(math.atan2(y1 - y0, x1 - x0))

    # Label Studio expects the unrotated rectangle's top-left point plus rotation.
    radians = math.radians(rotation)
    top_left_x = center_x - width / 2 * math.cos(radians) + height / 2 * math.sin(radians)
    top_left_y = center_y - width / 2 * math.sin(radians) - height / 2 * math.cos(radians)
    return {
        "x": top_left_x / image_width * 100,
        "y": top_left_y / image_height * 100,
        "width": width / image_width * 100,
        "height": height / image_height * 100,
        "rotation": rotation,
    }
