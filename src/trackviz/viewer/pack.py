"""How a window of the match travels to the page: one gzipped binary, a JSON header and its arrays.

Every whole-number array with time on its first axis is sent as the change from each frame to the
one before, in whole numbers that wrap as the page's typed arrays wrap, with its bytes in planes
(the lowest byte of every value, then the next): the frames of a body change little, so gzip packs
them tight. A float32 array goes as its bytes, since the change between two floats does not come
back to the bit, and bytes go as they are (RAW).
The rotations go as trackviz.rotations' smallest three, the index of the largest component in its
own plane and the three 12-bit components as whole numbers. The header's `extra` carries what is
no array: the events, the goals, the offside layer and the ball's flights in closed form. The page
decodes it (page.html, `openWindow`); `decode` here reads it back for the checks, and `page_data`
the data a written page holds.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from .. import rotations

DATA_TAG = '<script id="replay-data" type="application/json">'   # where page.html holds its data
RAW = (np.uint8, np.float32)


def _codec(a: np.ndarray) -> str:
    return "raw" if a.dtype in RAW else "planes"


def _part(a: np.ndarray) -> bytes:
    return a.tobytes() if a.dtype in RAW else planes(a)


def page_data(path: Path) -> dict:
    """The data a page written by trackviz.viewer.page carries, read back from its inline JSON."""
    text = Path(path).read_text()
    start = text.index(DATA_TAG) + len(DATA_TAG)
    return json.loads(text[start:text.index("</script>", start)])


def planes(a: np.ndarray) -> bytes:
    """An integer array (T, ...) as its change along T, the bytes of all its values plane by plane:
    [byte][value][frame]."""
    d = a.copy()
    d[1:] = a[1:] - a[:-1]                     # wraps in the dtype, as the page's running sum does
    b = d.reshape(len(d), -1)
    b = b.view(np.uint8).reshape(len(d), b.shape[1], d.dtype.itemsize)
    return np.ascontiguousarray(b.transpose(2, 1, 0)).tobytes()


def unplanes(raw: bytes, dtype: type, shape: tuple) -> np.ndarray:
    """`planes` read back: the array of `dtype` and `shape` its bytes were written from."""
    size = np.dtype(dtype).itemsize
    t, m = shape[0], int(np.prod(shape[1:]))
    b = np.frombuffer(raw, np.uint8).reshape(size, m, t).transpose(2, 1, 0)
    d = np.ascontiguousarray(b).view(dtype).reshape(t, m)
    return np.cumsum(d, axis=0, dtype=dtype).reshape(shape)


def encode(meta: dict, arrays: dict[str, np.ndarray], rotation: np.ndarray, extra: dict) -> bytes:
    """One window: `meta` and `extra` as JSON, `arrays` (integer, time first) in planes, and the
    packed rotations (P, N, J, 5) from trackviz.rotations as their index and three components."""
    bits = (rotation.astype(np.uint64) << (np.arange(5, dtype=np.uint64) * np.uint64(8))).sum(-1)
    top, mask = (bits & np.uint64(3)).astype(np.uint8), np.uint64(2 ** rotations.BITS - 1)
    code = np.stack([(bits >> np.uint64(2 + i * rotations.BITS)) & mask for i in range(3)],
                    -1).astype(np.uint16)
    parts, table = [top.tobytes(), planes(code)], [
        {"name": "rotation_top", "codec": "raw", "dtype": "uint8", "shape": list(top.shape)},
        {"name": "rotation_code", "codec": "planes", "dtype": "uint16", "shape": list(code.shape)}]
    for name, a in arrays.items():
        parts.append(_part(a))
        table.append({"name": name, "codec": _codec(a), "dtype": a.dtype.name,
                      "shape": list(a.shape)})
    for row, part in zip(table, parts):
        row["bytes"] = len(part)
    header = json.dumps({"meta": meta, "arrays": table, "extra": extra},
                        separators=(",", ":")).encode()
    return gzip.compress(np.uint32(len(header)).tobytes() + header + b"".join(parts), 9, mtime=0)


def swap(blob: bytes, arrays: dict[str, np.ndarray], extra: dict) -> bytes:
    """`blob` with the arrays named in `arrays` and the keys of `extra` in place of its own, an
    array it does not hold added after its own, and every other array's bytes as they are, the
    rotations' among them."""
    raw = gzip.decompress(blob)
    n = int(np.frombuffer(raw[:4], np.uint32)[0])
    head, at, parts = json.loads(raw[4:4 + n]), 4 + n, []
    for row in head["arrays"]:
        part, at = raw[at:at + row["bytes"]], at + row["bytes"]
        if row["name"] in arrays:
            a = arrays[row["name"]]
            assert (list(a.shape), a.dtype.name) == (row["shape"], row["dtype"]), row["name"]
            part = _part(a)
            row["bytes"], row["codec"] = len(part), _codec(a)
        parts.append(part)
    held = {row["name"] for row in head["arrays"]}
    for name, a in arrays.items():
        if name not in held:
            parts.append(_part(a))
            head["arrays"].append({"name": name, "codec": _codec(a), "dtype": a.dtype.name,
                                   "shape": list(a.shape), "bytes": len(parts[-1])})
    head["extra"] = {**head["extra"], **extra}
    text = json.dumps(head, separators=(",", ":")).encode()
    return gzip.compress(np.uint32(len(text)).tobytes() + text + b"".join(parts), 9, mtime=0)


def header(blob: bytes) -> dict:
    """`encode`'s JSON header alone: meta, the table of arrays, extra."""
    raw = gzip.decompress(blob)
    n = int(np.frombuffer(raw[:4], np.uint32)[0])
    return json.loads(raw[4:4 + n])


def decode(blob: bytes) -> tuple[dict, dict[str, np.ndarray], np.ndarray, dict]:
    """`encode` read back: meta, arrays, the rotations as unit quaternions (P, N, J, 4), extra."""
    raw = gzip.decompress(blob)
    n = int(np.frombuffer(raw[:4], np.uint32)[0])
    head = json.loads(raw[4:4 + n])
    at, arrays = 4 + n, {}
    for row in head["arrays"]:
        part = raw[at:at + row["bytes"]]
        at += row["bytes"]
        arrays[row["name"]] = (unplanes(part, np.dtype(row["dtype"]).type, tuple(row["shape"]))
                               if row["codec"] == "planes" else
                               np.frombuffer(part, row["dtype"]).reshape(row["shape"]))
    top, code = arrays.pop("rotation_top").astype(np.uint64), arrays.pop("rotation_code")
    bits = top.copy()
    for i in range(3):
        bits |= code[..., i].astype(np.uint64) << np.uint64(2 + i * rotations.BITS)
    packed = ((bits[..., None] >> (np.arange(5, dtype=np.uint64) * np.uint64(8)))
              & np.uint64(255)).astype(np.uint8)
    return head["meta"], arrays, rotations.unpack(packed), head["extra"]
