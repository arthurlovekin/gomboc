import struct

import numpy as np

_BINARY_HEADER_SIZE = 80
_BINARY_COUNT_SIZE = 4
_BINARY_TRIANGLE_SIZE = 50
_BINARY_DTYPE = np.dtype(
    [
        ("normal", "<f4", (3,)),
        ("vertices", "<f4", (3, 3)),
        ("attr", "<u2"),
    ]
)


def load_triangles(path: str) -> np.ndarray:
    with open(path, "rb") as handle:
        data = handle.read()
    if _is_ascii_stl(data):
        triangles = _load_ascii_triangles(data)
    else:
        triangles = _load_binary_triangles(data)
    if triangles.size == 0:
        raise ValueError("empty mesh")
    return triangles


def _binary_triangle_count(data: bytes):
    if len(data) < _BINARY_HEADER_SIZE + _BINARY_COUNT_SIZE:
        return None
    (count,) = struct.unpack_from("<I", data, _BINARY_HEADER_SIZE)
    expected = _BINARY_HEADER_SIZE + _BINARY_COUNT_SIZE + count * _BINARY_TRIANGLE_SIZE
    if expected == len(data):
        return int(count)
    return None


def _has_ascii_stl_tokens(data: bytes) -> bool:
    lowered = data.lower()
    return b"facet" in lowered and b"vertex" in lowered and b"endsolid" in lowered


def _mostly_ascii_text(data: bytes) -> bool:
    if not data:
        return False
    printable = sum(byte in (9, 10, 13) or 32 <= byte <= 126 for byte in data)
    return printable / len(data) >= 0.95


def _is_ascii_stl(data: bytes) -> bool:
    starts_solid = data.lstrip()[:5].lower() == b"solid"
    binary_count = _binary_triangle_count(data)
    if binary_count is not None:
        # Binary files may start with "solid"; size match wins unless the
        # payload is clearly ASCII STL text.
        return starts_solid and _has_ascii_stl_tokens(data) and _mostly_ascii_text(data)
    return starts_solid or _has_ascii_stl_tokens(data)


def _load_ascii_triangles(data: bytes) -> np.ndarray:
    text = data.decode("utf-8", errors="replace")
    corners = []
    for line in text.splitlines():
        parts = line.split()
        if parts and parts[0].lower() == "vertex":
            corners.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return np.asarray(corners, dtype=np.float64).reshape(-1, 3, 3)


def _load_binary_triangles(data: bytes) -> np.ndarray:
    count = _binary_triangle_count(data)
    if count is None:
        if len(data) < _BINARY_HEADER_SIZE + _BINARY_COUNT_SIZE:
            raise ValueError("empty mesh")
        (count,) = struct.unpack_from("<I", data, _BINARY_HEADER_SIZE)
        count = int(count)
    records = np.frombuffer(
        data,
        dtype=_BINARY_DTYPE,
        count=count,
        offset=_BINARY_HEADER_SIZE + _BINARY_COUNT_SIZE,
    )
    return np.asarray(records["vertices"], dtype=np.float64)
