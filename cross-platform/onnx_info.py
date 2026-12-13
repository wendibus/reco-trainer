"""What an ONNX file says about itself: class names, input size and output shape.

Only the standard library: the import asks for this before "Set up ML" has run. The file is
protobuf; everything that is not needed (the weights above all) is skipped without reading it.
"""
from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, BinaryIO, Iterator

MAX_TEXT = 1024 * 1024


def _varint(handle: BinaryIO) -> int:
    value = shift = 0
    while True:
        byte = handle.read(1)
        if not byte or shift > 63:
            raise ValueError("not an ONNX file")
        value |= (byte[0] & 0x7F) << shift
        if byte[0] < 0x80:
            return value
        shift += 7


def _fields(handle: BinaryIO, end: int) -> Iterator[tuple[int, int, int]]:
    """(field number, start, end) of every block, (field number, value, -1) of every number."""
    while handle.tell() < end:
        tag = _varint(handle)
        number, kind = tag >> 3, tag & 7
        if kind == 0:
            yield number, _varint(handle), -1
        elif kind in (1, 5):
            handle.seek(8 if kind == 1 else 4, 1)
        elif kind == 2:
            length = _varint(handle)
            start = handle.tell()
            if start + length > end:
                raise ValueError("not an ONNX file")
            yield number, start, start + length
            handle.seek(start + length)
        else:
            raise ValueError("not an ONNX file")


def _inside(handle: BinaryIO, block: tuple[int, int], number: int) -> list[tuple[int, int]]:
    handle.seek(block[0])
    return [(start, end) for field, start, end in _fields(handle, block[1]) if field == number and end >= 0]


def _text(handle: BinaryIO, block: tuple[int, int]) -> str:
    handle.seek(block[0])
    return handle.read(min(block[1] - block[0], MAX_TEXT)).decode("utf-8", errors="replace")


def _shape(handle: BinaryIO, value_info: tuple[int, int]) -> list[int | None] | None:
    """Sizes of a ValueInfoProto (type.tensor_type.shape.dim), None for an open size."""
    block = value_info
    for number in (2, 1, 2):
        found = _inside(handle, block, number)
        if not found:
            return None
        block = found[0]
    sizes: list[int | None] = []
    for dim in _inside(handle, block, 1):
        handle.seek(dim[0])
        sizes.append(next((value for field, value, end in _fields(handle, dim[1]) if field == 1 and end < 0), None))
    return sizes


def _literal(text: str) -> Any:
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return None


def class_names(value: Any) -> list[str]:
    """Names in class-id order from {0: "person", 2: "ball"} or ["person", "ball"]; a gap becomes ""."""
    if isinstance(value, (list, tuple)):
        value = dict(enumerate(value))
    if not isinstance(value, dict):
        return []
    names = {int(key): str(name).strip() for key, name in value.items() if str(key).isdigit() and int(key) < 2000}
    return [names.get(index, "") for index in range(max(names) + 1)] if names else []


def read(path: Path) -> dict[str, Any]:
    """{"names": [...], "inputSize": int | None, "outputs": [shape, ...], "license": str}; ValueError if it is no ONNX file."""
    size = path.stat().st_size
    metadata: dict[str, str] = {}
    outputs: list[list[int | None] | None] = []
    graph = False
    with path.open("rb") as handle:
        blocks = [(number, start, end) for number, start, end in _fields(handle, size) if end >= 0]
        for number, start, end in blocks:
            if number == 7:
                graph = True
                outputs = [_shape(handle, item) for item in _inside(handle, (start, end), 12)]
            elif number == 14:
                key, value = (_inside(handle, (start, end), index) for index in (1, 2))
                if key and value:
                    metadata[_text(handle, key[0])] = _text(handle, value[0])
    if not graph:
        raise ValueError("not an ONNX file")
    image = _literal(metadata.get("imgsz", ""))
    sizes = list(image) if isinstance(image, (list, tuple)) else [image]
    square = sizes[0] if sizes and isinstance(sizes[0], int) and len(set(sizes)) == 1 and 64 <= sizes[0] <= 4096 else None
    return {"names": class_names(_literal(metadata.get("names", ""))), "inputSize": square, "outputs": outputs, "license": metadata.get("license", "")[:300]}


def has_nms_layout(outputs: list[list[int | None] | None]) -> bool:
    """One output 1 x N x 6. A shape the file leaves open counts as fitting; it is checked again when the model runs."""
    if len(outputs) != 1:
        return False
    shape = outputs[0]
    return shape is None or (len(shape) == 3 and shape[2] in (6, None))
