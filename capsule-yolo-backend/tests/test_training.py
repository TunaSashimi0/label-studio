import tempfile
import unittest
from pathlib import Path
import sys

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training import (
    annotation_to_yolo_lines,
    build_yolo_obb_dataset,
    rectangle_to_yolo_obb,
    select_annotation,
)


def annotation(annotation_id, label="capsule", updated_at="2026-01-01T00:00:00Z"):
    return {
        "id": annotation_id,
        "updated_at": updated_at,
        "result": [
            {
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": 1280,
                "original_height": 1280,
                "image_rotation": 0,
                "value": {
                    "x": 10,
                    "y": 20,
                    "width": 20,
                    "height": 10,
                    "rotation": 90,
                    "rectanglelabels": [label],
                },
            }
        ],
    }


class TrainingConversionTests(unittest.TestCase):
    def test_rotated_rectangle_converts_to_normalized_corners(self):
        corners = rectangle_to_yolo_obb(
            {"x": 10, "y": 20, "width": 20, "height": 10, "rotation": 90},
            1280,
            1280,
        )
        expected = ((0.1, 0.2), (0.1, 0.4), (0.0, 0.4), (0.0, 0.2))
        for actual_point, expected_point in zip(corners, expected):
            self.assertAlmostEqual(actual_point[0], expected_point[0])
            self.assertAlmostEqual(actual_point[1], expected_point[1])

    def test_select_annotation_uses_newest_non_cancelled_annotation(self):
        older = annotation(1, updated_at="2026-01-01T00:00:00Z")
        newer = annotation(2, updated_at="2026-02-01T00:00:00Z")
        cancelled = {**annotation(3, updated_at="2026-03-01T00:00:00Z"), "was_cancelled": True}
        selected = select_annotation({"annotations": [older, cancelled, newer]})
        self.assertEqual(selected["id"], 2)

    def test_unknown_annotation_label_is_reported(self):
        lines, unknown = annotation_to_yolo_lines(
            annotation(1, label="unknown"),
            {"capsule": 0},
            1280,
            1280,
            "label",
            "image",
        )
        self.assertEqual(lines, [])
        self.assertEqual(unknown, ["unknown"])

    def test_historical_annotation_label_can_be_aliased(self):
        lines, unknown = annotation_to_yolo_lines(
            annotation(1, label="capsule"),
            {"capsule_defect": 0, "capsule_good": 1},
            1280,
            1280,
            "label",
            "image",
            {"capsule": "capsule_defect"},
        )
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith("0 "))
        self.assertEqual(unknown, [])

    def test_build_dataset_creates_train_and_validation_splits(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            image_paths = {}
            tasks = []
            for task_id, label in ((1, "capsule_defect"), (2, "capsule_good")):
                image_path = root / f"source_{task_id}.png"
                Image.new("RGB", (1280, 1280), color="white").save(image_path)
                image_url = f"test://{task_id}"
                image_paths[image_url] = image_path
                tasks.append(
                    {
                        "id": task_id,
                        "data": {"image": image_url},
                        "annotations": [annotation(task_id, label=label)],
                    }
                )

            stats = build_yolo_obb_dataset(
                tasks,
                root / "dataset",
                lambda url, task_id: str(image_paths[url]),
                {0: "capsule_defect", 1: "capsule_good"},
                "label",
                "image",
                val_fraction=0.5,
                seed=42,
            )

            self.assertEqual(stats.tasks, 2)
            self.assertEqual(stats.train_images, 1)
            self.assertEqual(stats.val_images, 1)
            self.assertEqual(stats.regions, 2)
            self.assertTrue(stats.yaml_path.is_file())
            self.assertEqual(len(list((root / "dataset" / "labels" / "train").glob("*.txt"))), 1)
            self.assertEqual(len(list((root / "dataset" / "labels" / "val").glob("*.txt"))), 1)


if __name__ == "__main__":
    unittest.main()
