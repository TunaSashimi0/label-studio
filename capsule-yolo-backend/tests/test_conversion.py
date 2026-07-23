import unittest

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from conversion import parse_class_map, xyxy_to_rectangle, xyxyxyxy_to_rotated_rectangle


class ConversionTests(unittest.TestCase):
    def test_xyxy_to_rectangle_uses_label_studio_percentages(self):
        rectangle = xyxy_to_rectangle((100, 50, 500, 250), 1000, 500)
        self.assertEqual(
            rectangle,
            {"x": 10.0, "y": 10.0, "width": 40.0, "height": 40.0, "rotation": 0},
        )

    def test_xyxy_to_rectangle_clamps_to_image_bounds(self):
        rectangle = xyxy_to_rectangle((-10, -1, 1200, 600), 1000, 500)
        self.assertEqual(
            rectangle,
            {"x": 0.0, "y": 0.0, "width": 100.0, "height": 100.0, "rotation": 0},
        )

    def test_parse_class_map(self):
        self.assertEqual(parse_class_map("0:Capsule,2:Damaged capsule"), {0: "Capsule", 2: "Damaged capsule"})

    def test_xyxyxyxy_to_rotated_rectangle(self):
        rectangle = xyxyxyxy_to_rotated_rectangle(
            ((100, 100), (100, 300), (50, 300), (50, 100)), 1000, 500
        )
        self.assertAlmostEqual(rectangle["x"], 10.0)
        self.assertAlmostEqual(rectangle["y"], 20.0)
        self.assertAlmostEqual(rectangle["width"], 20.0)
        self.assertAlmostEqual(rectangle["height"], 10.0)
        self.assertAlmostEqual(rectangle["rotation"], 90.0)


if __name__ == "__main__":
    unittest.main()
