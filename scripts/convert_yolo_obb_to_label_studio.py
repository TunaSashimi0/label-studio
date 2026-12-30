#!/usr/bin/env python3
"""Convert an Ultralytics YOLO OBB dataset to native Label Studio JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from urllib.parse import quote

from PIL import Image


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
EXIF_ORIENTATION = 274


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert images/, labels/, and classes.txt from normalized "
            "YOLO OBB corner coordinates to Label Studio rotated rectangles."
        )
    )
    parser.add_argument("dataset", type=Path, help="YOLO OBB dataset directory")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument(
        "--image-root-url",
        required=True,
        help="URL prefix used by Label Studio to serve the dataset images",
    )
    return parser.parse_args()


def load_classes(path: Path) -> list[str]:
    classes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    classes = [name for name in classes if name]
    if not classes:
        raise ValueError(f"No classes found in {path}")
    if len(set(classes)) != len(classes):
        raise ValueError(f"Duplicate class names found in {path}")
    return classes


def displayed_image_size(path: Path) -> tuple[int, int]:
    """Return browser-displayed dimensions, accounting for JPEG EXIF rotation."""
    with Image.open(path) as image:
        width, height = image.size
        orientation = image.getexif().get(EXIF_ORIENTATION, 1)
    if orientation in {5, 6, 7, 8}:
        return height, width
    return width, height


def corners_to_rectangle(
    coordinates: list[float], image_width: int, image_height: int
) -> dict[str, float]:
    points = [
        (coordinates[index] * image_width, coordinates[index + 1] * image_height)
        for index in range(0, 8, 2)
    ]
    (x0, y0), (x1, y1), _, (x3, y3) = points
    center_x = sum(x for x, _ in points) / 4
    center_y = sum(y for _, y in points) / 4
    width = math.hypot(x1 - x0, y1 - y0)
    height = math.hypot(x3 - x0, y3 - y0)
    rotation = math.degrees(math.atan2(y1 - y0, x1 - x0))

    radians = math.radians(rotation)
    top_left_x = (
        center_x
        - width / 2 * math.cos(radians)
        + height / 2 * math.sin(radians)
    )
    top_left_y = (
        center_y
        - width / 2 * math.sin(radians)
        - height / 2 * math.cos(radians)
    )

    return {
        "x": top_left_x / image_width * 100,
        "y": top_left_y / image_height * 100,
        "width": width / image_width * 100,
        "height": height / image_height * 100,
        "rotation": rotation % 360,
    }


def parse_label_file(
    path: Path, classes: list[str], image_width: int, image_height: int
) -> list[dict]:
    results: list[dict] = []
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line:
            continue
        fields = line.split()
        if len(fields) != 9:
            raise ValueError(
                f"{path}:{line_number}: expected class plus 8 OBB coordinates, "
                f"found {len(fields)} fields"
            )

        class_id = int(fields[0])
        if not 0 <= class_id < len(classes):
            raise ValueError(f"{path}:{line_number}: unknown class id {class_id}")

        coordinates = [float(value) for value in fields[1:]]
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"{path}:{line_number}: non-finite coordinate")

        value = corners_to_rectangle(coordinates, image_width, image_height)
        value["rectanglelabels"] = [classes[class_id]]
        region_key = f"{path.stem}:{line_number}".encode()
        region_id = hashlib.sha1(region_key).hexdigest()[:10]
        results.append(
            {
                "id": region_id,
                "type": "rectanglelabels",
                "from_name": "label",
                "to_name": "image",
                "original_width": image_width,
                "original_height": image_height,
                "image_rotation": 0,
                "value": value,
            }
        )
    return results


def convert(dataset: Path, output: Path, image_root_url: str) -> dict[str, int]:
    dataset = dataset.resolve()
    images_dir = dataset / "images"
    labels_dir = dataset / "labels"
    classes = load_classes(dataset / "classes.txt")

    images = {
        path.stem: path
        for path in sorted(images_dir.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    }
    labels = {path.stem: path for path in sorted(labels_dir.glob("*.txt"))}
    if len(images) != len(list(images_dir.iterdir())):
        unsupported = [
            path.name
            for path in images_dir.iterdir()
            if path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES
        ]
        if unsupported:
            raise ValueError(f"Unsupported image files: {', '.join(unsupported)}")

    missing_labels = sorted(set(images) - set(labels))
    missing_images = sorted(set(labels) - set(images))
    if missing_labels or missing_images:
        raise ValueError(
            "Image/label mismatch. "
            f"Missing labels: {missing_labels}; missing images: {missing_images}"
        )

    tasks: list[dict] = []
    region_count = 0
    class_counts = {name: 0 for name in classes}
    image_root_url = image_root_url.rstrip("/")

    for stem, image_path in images.items():
        width, height = displayed_image_size(image_path)
        results = parse_label_file(labels[stem], classes, width, height)
        region_count += len(results)
        for result in results:
            class_counts[result["value"]["rectanglelabels"][0]] += 1

        tasks.append(
            {
                "data": {
                    "image": f"{image_root_url}/{quote(image_path.name)}",
                },
                "annotations": [
                    {
                        "ground_truth": False,
                        "result": results,
                    }
                ],
                "meta": {
                    "source_format": "yolo_obb",
                    "source_label": f"labels/{labels[stem].name}",
                },
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(tasks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "tasks": len(tasks),
        "regions": region_count,
        **{f"class:{name}": count for name, count in class_counts.items()},
    }


def main() -> None:
    args = parse_args()
    stats = convert(args.dataset, args.output, args.image_root_url)
    print(f"Wrote {args.output.resolve()}")
    for name, value in stats.items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
