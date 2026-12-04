from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bitcast import bits_to_float, float_to_bits
from .hdr_embed import embed_uint16
from .hdr_extract import extract_uint16
from .ordered_map import inverse_map_bits, map_bits


@dataclass(frozen=True)
class HalfRoundtripResult:
    watermarked_float: np.ndarray
    restored_float: np.ndarray
    original_bits: np.ndarray
    restored_bits: np.ndarray
    exact_image_recovery: bool
    exact_message_recovery: bool


def half_to_mapped_uint16(values: np.ndarray) -> np.ndarray:
    if values.dtype != np.float16:
        raise ValueError("HALF carrier must use float16")
    return map_bits(float_to_bits(values, "float16"), "float16")


def mapped_uint16_to_half(mapped: np.ndarray) -> np.ndarray:
    return bits_to_float(inverse_map_bits(mapped, "float16"), "float16")


def embed_half_channel(
    values: np.ndarray,
    payload: np.ndarray,
    parity: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if values.dtype != np.float16:
        raise ValueError("HALF values must use float16")
    original_bits = float_to_bits(values, "float16")
    carrier = half_to_mapped_uint16(values)
    watermarked, metadata = embed_uint16(carrier, payload, parity)
    watermarked_float = mapped_uint16_to_half(watermarked)
    return watermarked_float, original_bits, metadata.__dict__


def extract_half_channel(
    watermarked_float: np.ndarray,
    original_bits: np.ndarray,
    parity: int = 0,
) -> tuple[np.ndarray, np.ndarray, bool]:
    if watermarked_float.dtype != np.float16:
        raise ValueError("HALF values must use float16")
    watermarked_carrier = half_to_mapped_uint16(watermarked_float)
    restored_carrier, payload, metadata = extract_uint16(watermarked_carrier, parity)
    restored_float = mapped_uint16_to_half(restored_carrier)
    restored_bits = float_to_bits(restored_float, "float16")
    exact = bool(np.array_equal(original_bits, restored_bits))
    return restored_float, payload, exact
