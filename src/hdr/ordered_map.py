from __future__ import annotations

import numpy as np


def map_bits(bits: np.ndarray, dtype: str) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.float16):
        u = np.asarray(bits, dtype=np.uint16)
        sign = (u & np.uint16(0x8000)) != 0
        return np.where(sign, u ^ np.uint16(0xFFFF), u ^ np.uint16(0x8000)).astype(np.uint16)
    if dtype == np.dtype(np.float32):
        u = np.asarray(bits, dtype=np.uint32)
        sign = (u & np.uint32(0x80000000)) != 0
        return np.where(sign, u ^ np.uint32(0xFFFFFFFF), u ^ np.uint32(0x80000000)).astype(np.uint32)
    raise ValueError(f"Unsupported dtype: {dtype}")


def inverse_map_bits(mapped: np.ndarray, dtype: str) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.float16):
        u = np.asarray(mapped, dtype=np.uint16)
        mapped_positive_original = (u & np.uint16(0x8000)) != 0
        return np.where(
            mapped_positive_original,
            u ^ np.uint16(0x8000),
            u ^ np.uint16(0xFFFF),
        ).astype(np.uint16)
    if dtype == np.dtype(np.float32):
        u = np.asarray(mapped, dtype=np.uint32)
        mapped_positive_original = (u & np.uint32(0x80000000)) != 0
        return np.where(
            mapped_positive_original,
            u ^ np.uint32(0x80000000),
            u ^ np.uint32(0xFFFFFFFF),
        ).astype(np.uint32)
    raise ValueError(f"Unsupported dtype: {dtype}")
