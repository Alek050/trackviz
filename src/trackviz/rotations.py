"""Rotations as they travel to a viewer: each unit quaternion as its smallest three.

The largest component's index goes in 2 bits and the other three, in index order and each within
±1/√2 once the largest is made positive, in BITS bits each, least significant first: 5 bytes a bone
at 12 bits, against 8 for int16 per component. The 2 + 3·BITS bits have to fit in those 5 bytes, so
BITS is at most 12.
"""
from __future__ import annotations

import numpy as np

BITS = 12
_OTHERS = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def pack(q: np.ndarray) -> np.ndarray:
    """(..., 5) uint8 from quaternions (..., 4), unit or not."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    top = np.abs(q).argmax(-1)
    q = np.where(np.take_along_axis(q, top[..., None], -1) < 0, -q, q)
    steps = 2 ** BITS - 1
    rest = np.take_along_axis(q, _OTHERS[top], -1)
    code = np.clip(np.rint((rest * np.sqrt(2) + 1) / 2 * steps), 0, steps).astype(np.uint64)
    bits = top.astype(np.uint64)
    for i in range(3):
        bits |= code[..., i] << np.uint64(2 + i * BITS)
    return ((bits[..., None] >> (np.arange(5, dtype=np.uint64) * np.uint64(8)))
            & np.uint64(255)).astype(np.uint8)


def unpack(packed: np.ndarray) -> np.ndarray:
    """(..., 4) unit quaternions (x, y, z, w) from `pack`'s bytes (..., 5)."""
    bits = (packed.astype(np.uint64) << (np.arange(5, dtype=np.uint64) * np.uint64(8))).sum(-1)
    steps = 2 ** BITS - 1
    top = (bits & np.uint64(3)).astype(int)
    rest = np.stack([(bits >> np.uint64(2 + i * BITS)) & np.uint64(steps) for i in range(3)], -1)
    rest = (rest / steps * 2 - 1) / np.sqrt(2)
    q = np.empty((*packed.shape[:-1], 4))
    np.put_along_axis(q, _OTHERS[top], rest, -1)
    np.put_along_axis(q, top[..., None],
                      np.sqrt(np.clip(1 - (rest ** 2).sum(-1, keepdims=True), 0, 1)), -1)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)
