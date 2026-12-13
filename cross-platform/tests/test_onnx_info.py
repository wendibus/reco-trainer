import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import onnx_info  # noqa: E402


def varint(value: int) -> bytes:
    data = bytearray()
    while True:
        data.append(value & 0x7F | (0x80 if value > 0x7F else 0))
        value >>= 7
        if not value:
            return bytes(data)


def block(number: int, content: bytes) -> bytes:
    return varint(number << 3 | 2) + varint(len(content)) + content


def number(field: int, value: int) -> bytes:
    return varint(field << 3) + varint(value)


def output(sizes: list) -> bytes:
    dims = b"".join(block(1, number(1, size) if isinstance(size, int) else block(2, b"open")) for size in sizes)
    return block(12, block(1, b"output0") + block(2, block(1, number(1, 1) + block(2, dims))))


def model(outputs: list, metadata: dict) -> bytes:
    entries = b"".join(block(14, block(1, key.encode()) + block(2, value.encode())) for key, value in metadata.items())
    return number(1, 8) + block(7, block(5, b"weights" * 5000) + b"".join(output(sizes) for sizes in outputs)) + entries


class OnnxInfoTests(unittest.TestCase):
    def read(self, content: bytes) -> dict:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.onnx"
            path.write_bytes(content)
            return onnx_info.read(path)

    def test_reads_names_size_and_output(self):
        info = self.read(model([[1, 300, 6]], {"names": "{0: 'Basketball', 2: 'person'}", "imgsz": "[1280, 1280]", "license": "AGPL-3.0"}))
        self.assertEqual(info, {"names": ["Basketball", "", "person"], "inputSize": 1280, "outputs": [[1, 300, 6]], "license": "AGPL-3.0"})
        self.assertTrue(onnx_info.has_nms_layout(info["outputs"]))

    def test_open_sizes_fit_but_a_model_without_nms_does_not(self):
        self.assertTrue(onnx_info.has_nms_layout(self.read(model([[1, None, 6]], {}))["outputs"]))
        self.assertFalse(onnx_info.has_nms_layout(self.read(model([[1, 84, 8400]], {}))["outputs"]))
        self.assertFalse(onnx_info.has_nms_layout(self.read(model([[1, 300, 4], [1, 300, 91]], {}))["outputs"]))

    def test_names_are_data_and_never_run(self):
        self.assertEqual(self.read(model([[1, 300, 6]], {"names": "__import__('os').getcwd()"}))["names"], [])

    def test_other_files_are_refused(self):
        for content in (b"", b"not a real graph", b"PK\x03\x04" + bytes(100), model([[1, 300, 6]], {})[:-20000]):
            with self.assertRaises(ValueError):
                self.read(content)


if __name__ == "__main__":
    unittest.main()
