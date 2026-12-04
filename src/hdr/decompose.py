from __future__ import annotations

import numpy as np

from .ieee_layout import HALF_LAYOUT, FLOAT_LAYOUT


def decompose(bits: np.ndarray, dtype: str) -> dict[str, np.ndarray]:
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.float16):
        layout, u = HALF_LAYOUT, np.asarray(bits, dtype=np.uint16)
    elif dtype == np.dtype(np.float32):
        layout, u = FLOAT_LAYOUT, np.asarray(bits, dtype=np.uint32)
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    sign = ((u & layout.sign_mask) >> (layout.bits - 1)).astype(np.uint32 if layout.bits == 32 else np.uint16)
    exponent = ((u & layout.exponent_mask) >> layout.mantissa_bits).astype(sign.dtype)
    mantissa = (u & layout.mantissa_mask).astype(sign.dtype)
    return {"sign": sign, "exponent": exponent, "mantissa": mantissa}


def reconstruct(sign: np.ndarray, exponent: np.ndarray, mantissa: np.ndarray, dtype: str) -> np.ndarray:
    dtype = np.dtype(dtype)
    if dtype == np.dtype(np.float16):
        layout, out_dtype = HALF_LAYOUT, np.uint16
    elif dtype == np.dtype(np.float32):
        layout, out_dtype = FLOAT_LAYOUT, np.uint32
    else:
        raise ValueError(f"Unsupported dtype: {dtype}")
    s = np.asarray(sign, dtype=np.uint32)
    e = np.asarray(exponent, dtype=np.uint32)
    m = np.asarray(mantissa, dtype=np.uint32)
    if np.any(s > 1) or np.any(e >= (1 << layout.exponent_bits)) or np.any(m >= (1 << layout.mantissa_bits)):
        raise ValueError("Field value outside IEEE layout")
    u = (s << (layout.bits - 1)) | (e << layout.mantissa_bits) | m
    return u.astype(out_dtype)
