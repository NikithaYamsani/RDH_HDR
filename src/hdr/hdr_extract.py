from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path

import numpy as np

from .integer_predictor import embeddable_coordinates, predict_four_orthogonal
from .hdr_embed import MAX_UINT16


class HdrHeaderError(ValueError):
    pass


@dataclass(frozen=True)
class HdrExtractMetadata:
    payload_size: int
    location_map_size: int
    header_size: int


def _bits_to_int(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


@lru_cache(maxsize=1)
def _load_location_decoder():
    path = Path(__file__).resolve().parents[2] / "code" / "rdh_fixed.py"
    spec = importlib.util.spec_from_file_location("hdr_existing_rdh_fixed_extract", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def range_decode(bits: list[int], counts: list[int], length: int) -> list[int]:
    number0, number1 = counts
    if number1 == 0:
        return [0] * length
    if number0 == 0:
        return [1] * length
    decoded = _load_location_decoder().range_decode(bits, [number0, number1], length)
    if len(decoded) != length:
        raise HdrHeaderError("Decoded location-map length is inconsistent")
    return [int(bit) for bit in decoded]


def extract_uint16(
    watermarked: np.ndarray,
    parity: int = 0,
) -> tuple[np.ndarray, np.ndarray, HdrExtractMetadata]:
    if watermarked.dtype != np.uint16:
        raise ValueError("Watermarked carrier must use uint16")
    if watermarked.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")

    restored = np.array(watermarked, dtype=np.uint16, copy=True)
    prediction = predict_four_orthogonal(watermarked)
    coordinates = embeddable_coordinates(watermarked.shape, parity)
    if coordinates.size == 0:
        raise HdrHeaderError("No embeddable pixels with the selected parity")

    mn = max(1, int(np.ceil(np.log2(len(coordinates) + 1))))
    fixed_header_size = 5 * mn
    if fixed_header_size > len(coordinates):
        raise HdrHeaderError("Header size exceeds parity region")
    rows, cols = coordinates.T
    fixed_header = (watermarked[rows[-fixed_header_size:], cols[-fixed_header_size:]] & 1).tolist()

    pointer = 0
    encoded_location_size = _bits_to_int(fixed_header[pointer:pointer + mn])
    pointer += mn
    payload_size = _bits_to_int(fixed_header[pointer:pointer + mn])
    pointer += mn
    encoded_header_size = _bits_to_int(fixed_header[pointer:pointer + mn])
    pointer += mn
    number1 = _bits_to_int(fixed_header[pointer:pointer + mn])
    pointer += mn
    number0 = _bits_to_int(fixed_header[pointer:pointer + mn])
    pointer += mn
    total_header_size = fixed_header_size + encoded_location_size
    if encoded_header_size != total_header_size:
        raise HdrHeaderError("Decoded header size is inconsistent")
    tail_coordinates = coordinates[-total_header_size:]
    if encoded_location_size >= len(coordinates):
        raise HdrHeaderError("Encoded location map size is too large")
    location_start = len(coordinates) - total_header_size
    location_rows, location_cols = coordinates[location_start:location_start + encoded_location_size].T
    location_bits = (watermarked[location_rows, location_cols] & 1).tolist()

    if number1 == 0:
        active_map = np.zeros(len(coordinates), dtype=np.uint8)
    else:
        if number0 + number1 != len(coordinates):
            raise HdrHeaderError("Location-map counts do not match parity region")
        active_map = np.asarray(
            range_decode(location_bits, [number0, number1], len(coordinates)),
            dtype=np.uint8,
        )

    tail_start = len(coordinates) - total_header_size
    eligible_indices = np.flatnonzero(active_map[:tail_start] == 0)
    sequence_size = total_header_size + payload_size
    if eligible_indices.size < sequence_size:
        raise HdrHeaderError("Extracted sequence is shorter than the header payload size")
    data_rows, data_cols = coordinates[eligible_indices[:sequence_size]].T
    differences = (
        watermarked[data_rows, data_cols].astype(np.int64)
        - prediction[data_rows, data_cols].astype(np.int64)
    )
    restored_values = prediction[data_rows, data_cols].astype(np.int64) + differences // 2
    if np.any(restored_values < 0) or np.any(restored_values > MAX_UINT16):
        raise HdrHeaderError("Invalid restored uint16 value")
    restored[data_rows, data_cols] = restored_values.astype(np.uint16)
    extracted = (differences & 1).astype(np.uint8)

    tail_rows, tail_cols = tail_coordinates.T
    restored[tail_rows, tail_cols] = (
        (restored[tail_rows, tail_cols] & np.uint16(0xFFFE))
        | extracted[:total_header_size]
    )

    extracted_payload = extracted[total_header_size:].astype(np.uint8, copy=False)
    metadata = HdrExtractMetadata(
        payload_size=int(extracted_payload.size),
        location_map_size=encoded_location_size,
        header_size=total_header_size,
    )
    return restored, extracted_payload, metadata
