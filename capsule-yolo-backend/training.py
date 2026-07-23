"""Dataset preparation helpers for Label Studio YOLO OBB training."""

import math
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import yaml
from PIL import Image


@dataclass(frozen=True)
class DatasetStats:
    tasks: int
    train_images: int
    val_images: int
    regions: int
    yaml_path: Path


def rectangle_to_yolo_obb(
    value: Dict[str, Any], image_width: int, image_height: int
) -> List[Tuple[float, float]]:
    """Convert a Label Studio rotated rectangle to normalized YOLO OBB corners."""
    x = float(value["x"]) / 100 * image_width
    y = float(value["y"]) / 100 * image_height
    width = float(value["width"]) / 100 * image_width
    height = float(value["height"]) / 100 * image_height
    rotation = math.radians(float(value.get("rotation", 0.0)))
    cosine, sine = math.cos(rotation), math.sin(rotation)

    corners = [
        (x, y),
        (x + width * cosine, y + width * sine),
        (x + width * cosine - height * sine, y + width * sine + height * cosine),
        (x - height * sine, y + height * cosine),
    ]
    return [
        (
            min(max(px / image_width, 0.0), 1.0),
            min(max(py / image_height, 0.0), 1.0),
        )
        for px, py in corners
    ]


def select_annotation(
    task: Dict[str, Any], use_ground_truth: bool = False
) -> Optional[Dict[str, Any]]:
    """Select the newest usable annotation, preferring ground truth when requested."""
    annotations = [
        annotation
        for annotation in task.get("annotations", [])
        if not annotation.get("was_cancelled", False)
    ]
    if use_ground_truth:
        annotations = [annotation for annotation in annotations if annotation.get("ground_truth")]
    if not annotations:
        return None
    return max(
        annotations,
        key=lambda annotation: (
            annotation.get("updated_at") or annotation.get("created_at") or "",
            int(annotation.get("id") or 0),
        ),
    )


def annotation_to_yolo_lines(
    annotation: Dict[str, Any],
    class_to_id: Dict[str, int],
    image_width: int,
    image_height: int,
    from_name: str,
    to_name: str,
    label_aliases: Optional[Dict[str, str]] = None,
) -> Tuple[List[str], List[str]]:
    """Convert matching Label Studio RectangleLabels regions to YOLO OBB rows."""
    lines: List[str] = []
    unknown_labels: List[str] = []
    for region in annotation.get("result", []):
        if (
            region.get("type") != "rectanglelabels"
            or region.get("from_name") != from_name
            or region.get("to_name") != to_name
        ):
            continue
        if int(region.get("image_rotation") or 0) != 0:
            raise ValueError("Training does not support annotations on rotated source images.")

        value = region.get("value") or {}
        labels = value.get("rectanglelabels") or []
        if len(labels) != 1:
            raise ValueError("Each capsule rectangle must have exactly one label.")
        original_label = str(labels[0])
        label = (label_aliases or {}).get(original_label, original_label)
        if label not in class_to_id:
            unknown_labels.append(original_label)
            continue

        corners = rectangle_to_yolo_obb(value, image_width, image_height)
        coordinates = " ".join(f"{coordinate:.8f}" for point in corners for coordinate in point)
        lines.append(f"{class_to_id[label]} {coordinates}")
    return lines, unknown_labels


def _copy_training_image(source: Path, destination_without_suffix: Path) -> Path:
    supported_suffixes = {".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp"}
    suffix = source.suffix.lower()
    if suffix in supported_suffixes:
        destination = destination_without_suffix.with_suffix(suffix)
        shutil.copy2(source, destination)
        return destination

    destination = destination_without_suffix.with_suffix(".jpg")
    with Image.open(source) as image:
        image.convert("RGB").save(destination, quality=95)
    return destination


def build_yolo_obb_dataset(
    tasks: Iterable[Dict[str, Any]],
    output_dir: Path,
    get_image_path: Callable[[str, Any], str],
    class_map: Dict[int, str],
    from_name: str,
    to_name: str,
    val_fraction: float = 0.2,
    seed: int = 42,
    use_ground_truth: bool = False,
    label_aliases: Optional[Dict[str, str]] = None,
) -> DatasetStats:
    """Build a deterministic YOLO OBB train/validation dataset from exported tasks."""
    class_ids = sorted(class_map)
    if class_ids != list(range(len(class_ids))):
        raise ValueError("Training class IDs must be consecutive and start at 0.")
    if not 0 <= val_fraction < 1:
        raise ValueError("TRAIN_VAL_FRACTION must be at least 0 and less than 1.")

    selected = []
    for task in tasks:
        annotation = select_annotation(task, use_ground_truth=use_ground_truth)
        image_url = (task.get("data") or {}).get("image")
        if annotation is not None and image_url:
            selected.append((task, annotation, image_url))
    if not selected:
        raise ValueError("No completed image annotations are available for training.")

    random.Random(seed).shuffle(selected)
    val_count = 0
    if len(selected) > 1 and val_fraction > 0:
        val_count = max(1, min(len(selected) - 1, round(len(selected) * val_fraction)))
    val_task_ids = {str(item[0].get("id")) for item in selected[:val_count]}

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    class_to_id = {label: class_id for class_id, label in class_map.items()}
    unknown_labels = set()
    regions = 0
    train_images = 0
    val_images = 0

    for task, annotation, image_url in selected:
        task_id = task.get("id")
        split = "val" if str(task_id) in val_task_ids else "train"
        source = Path(get_image_path(image_url, task_id))
        if not source.is_file():
            raise FileNotFoundError(f"Training image for task {task_id} was not found at {source}.")
        with Image.open(source) as image:
            image_width, image_height = image.size

        lines, task_unknown_labels = annotation_to_yolo_lines(
            annotation,
            class_to_id,
            image_width,
            image_height,
            from_name,
            to_name,
            label_aliases,
        )
        unknown_labels.update(task_unknown_labels)
        image_stem = f"task_{task_id}"
        _copy_training_image(source, output_dir / "images" / split / image_stem)
        (output_dir / "labels" / split / f"{image_stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )
        regions += len(lines)
        if split == "val":
            val_images += 1
        else:
            train_images += 1

    if unknown_labels:
        raise ValueError(
            "Annotations contain labels missing from the training class map: "
            + ", ".join(sorted(unknown_labels))
        )
    if regions == 0:
        raise ValueError("Completed annotations contain no matching capsule rectangles.")

    dataset_config = {
        "path": str(output_dir.resolve()),
        "train": "images/train",
        "val": "images/val" if val_images else "images/train",
        "names": class_map,
    }
    yaml_path = output_dir / "dataset.yaml"
    yaml_path.write_text(yaml.safe_dump(dataset_config, sort_keys=False), encoding="utf-8")
    return DatasetStats(
        tasks=len(selected),
        train_images=train_images,
        val_images=val_images,
        regions=regions,
        yaml_path=yaml_path,
    )
