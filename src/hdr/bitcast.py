from __future__ import annotations

import numpy as np


def float_to_bits(values: np.ndarray | list | tuple, dtype: str) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError(f"Unsupported dtype: {dtype}")
    arr = np.asarray(values, dtype=dtype)
    bits_dtype = np.dtype(np.uint16 if dtype == np.dtype(np.float16) else np.uint32)
    return arr.view(bits_dtype).copy()


def bits_to_float(bits: np.ndarray | list | tuple, dtype: str) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise ValueError(f"Unsupported dtype: {dtype}")
    bits_dtype = np.dtype(np.uint16 if dtype == np.dtype(np.float16) else np.uint32)
    arr = np.asarray(bits)
    if arr.dtype != bits_dtype:
        raise ValueError(f"Expected {bits_dtype}, got {arr.dtype}")
    return arr.view(dtype).copy()
