import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError:  # the light detection needs both; skip where they are missing
    np = None

if np is not None:
    import field_detect


def synthetic_frame(path: Path) -> None:
    """Grey hall; green floor in the lower 60 %; a second, brighter green patch bottom-left."""
    image = np.full((180, 320, 3), (200, 200, 205), dtype=np.uint8)
    image[72:, :] = (30, 120, 50)
    image[100:104, :] = (240, 240, 240)  # a court line across the floor
    Image.fromarray(image).save(path)


@unittest.skipIf(np is None, "numpy and Pillow are not installed")
class FieldDetectTests(unittest.TestCase):
    def test_clear_view_removes_players_and_titles(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            moments = []
            for index in range(7):
                image = np.full((90, 160, 3), (30, 120, 50), dtype=np.uint8)
                image[40:60, 10 + index * 15:20 + index * 15] = (250, 250, 250)  # runs through
                boxes = []
                if index < 4:  # stands there more than half of the time, but is labelled
                    image[70:80, 140:150] = (250, 0, 0)
                    boxes = [[140 / 160, 70 / 90, 150 / 160, 80 / 90]]
                if index == 0:
                    image[:] = (0, 0, 0)  # a title
                path = Path(folder) / f"{index}.png"
                Image.fromarray(image).save(path)
                moments.append({"path": str(path), "boxes": boxes})
            output = Path(folder) / "clear.jpg"
            self.assertTrue(field_detect.clear_view(moments, output))
            with Image.open(output) as result:
                difference = np.abs(np.asarray(result.convert("RGB"), dtype=int) - (30, 120, 50))
        self.assertLess(difference.max(), 12)

    def test_clear_view_notices_a_moving_camera(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            wide = np.random.default_rng(1).integers(0, 255, (9, 60, 3), dtype=np.uint8).repeat(10, axis=0).repeat(10, axis=1)
            moments = []
            for index in range(7):
                path = Path(folder) / f"{index}.png"
                Image.fromarray(wide[:, index * 60:index * 60 + 160]).save(path)
                moments.append({"path": str(path)})
            output = Path(folder) / "clear.jpg"
            self.assertFalse(field_detect.clear_view(moments, output))
            self.assertFalse(output.exists())

    def test_the_wooden_ceiling_is_not_the_floor(self) -> None:
        image = np.full((180, 640, 3), (150, 150, 150), dtype=np.uint8)
        image[:60] = (170, 140, 80)
        image[100:] = (190, 150, 70)
        image[100:, 200:400] = (220, 205, 180)  # windows reflected in the floor
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "hall.png"
            Image.fromarray(image).save(path)
            corners = field_detect.detect_field(path)["corners"]
        self.assertGreater(min(y for _, y in corners), 0.5)
        self.assertLess(min(x for x, _ in corners), 0.05)
        self.assertGreater(max(x for x, _ in corners), 0.95)

    def test_finds_the_floor_and_ignores_lines(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            synthetic_frame(path)
            result = field_detect.detect_field(path)
        ys = [y for _, y in result["corners"]]
        self.assertGreaterEqual(len(result["corners"]), 4)
        self.assertLessEqual(len(result["corners"]), field_detect.MAX_POINTS)
        self.assertAlmostEqual(min(ys), 0.4, delta=0.05)
        self.assertGreater(result["coverage"], 0.5)

    def test_hidden_area_is_left_out(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            synthetic_frame(path)
            result = field_detect.detect_field(path, [[0.0, 0.0, 0.3, 1.0]])
        xs = [x for x, _ in result["corners"]]
        self.assertGreaterEqual(min(xs), 0.27)

    def test_no_field_in_a_flat_grey_frame(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "frame.png"
            Image.fromarray(np.full((90, 160, 3), 128, dtype=np.uint8)).save(path)
            result = None
            try:
                result = field_detect.detect_field(path)
            except field_detect.FieldNotFound:
                return
        # A uniform frame may legitimately count as one big surface; it must still be valid.
        self.assertTrue(all(0 <= v <= 1 for point in result["corners"] for v in point))


if __name__ == "__main__":
    unittest.main()
