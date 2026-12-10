from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

import importlib.util
from pathlib import Path

import numpy as np

from .integer_predictor import embeddable_coordinates, predict_four_orthogonal


MAX_UINT16 = 65535


class HdrCapacityError(ValueError):
    pass


@dataclass(frozen=True)
class HdrEmbedMetadata:
    payload_size: int
    capacity: int
    mn: int
    threshold_positive: int
    threshold_negative: int
    location_map_size: int
    header_size: int
    overflow_count: int
    underflow_count: int
    prediction_error_distribution: dict[int, int]
    location_map: np.ndarray


def validate_payload(payload: Iterable[int], payload_size: int | None = None) -> np.ndarray:
    bits = np.asarray(list(payload), dtype=np.int64)
    if payload_size is not None and bits.size != payload_size:
        raise ValueError("Payload size does not match payload length")
    if bits.size and not np.all((bits == 0) | (bits == 1)):
        raise ValueError("Payload must contain only 0 and 1")
    return bits


def _bits_to_int(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def _int_to_bits(value: int, width: int) -> list[int]:
    if value < 0 or value >= (1 << width):
        raise ValueError("Header field exceeds fixed width")
    return [int(bit) for bit in format(value, f"0{width}b")]


@lru_cache(maxsize=1)
def _load_location_codec():
    path = Path(__file__).resolve().parents[2] / "code" / "rdh_fixed.py"
    spec = importlib.util.spec_from_file_location("hdr_existing_rdh_fixed", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def compress_location_map(location_map: np.ndarray) -> tuple[list[int], int, int]:
    codec = _load_location_codec()
    return codec.compress_location_map(np.asarray(location_map, dtype=np.uint8).ravel())


def embed_uint16(
    carrier: np.ndarray,
    payload: Iterable[int],
    parity: int = 0,
) -> tuple[np.ndarray, HdrEmbedMetadata]:
    if carrier.dtype != np.uint16:
        raise ValueError("Carrier must use uint16")
    if carrier.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")

    payload_bits = validate_payload(payload)
    payload_size = int(payload_bits.size)
    original = np.array(carrier, dtype=np.uint16, copy=True)
    watermarked = np.array(carrier, dtype=np.uint16, copy=True)
    prediction = predict_four_orthogonal(original)
    coordinates = embeddable_coordinates(original.shape, parity)
    if coordinates.size == 0:
        raise HdrCapacityError("No embeddable pixels with the selected chessboard parity")

    mn = max(1, int(np.ceil(np.log2(len(coordinates) + 1))))
    location_map = np.zeros(len(coordinates), dtype=np.uint8)
    overflow_count = 0
    underflow_count = 0

    rows, cols = coordinates.T
    values = original[rows, cols].astype(np.int64)
    predictions = prediction[rows, cols].astype(np.int64)
    errors = values - predictions
    expanded_zero = predictions + 2 * errors
    expanded_one = expanded_zero + 1
    underflow_mask = (expanded_zero < 0) | (expanded_one < 0)
    overflow_mask = (expanded_zero > MAX_UINT16) | (expanded_one > MAX_UINT16)
    location_map = (underflow_mask | overflow_mask).astype(np.uint8)
    underflow_count = int(np.count_nonzero(underflow_mask))
    overflow_count = int(np.count_nonzero(overflow_mask))

    def location_header(active_map: np.ndarray) -> tuple[list[int], int, int]:
        full = np.asarray(active_map, dtype=np.int64)
        map_bits, number0, number1 = compress_location_map(full)
        return map_bits, int(number0), int(number1)

    active_map = location_map.copy()
    map_bits: list[int] = []
    number0 = number1 = 0
    fixed_header_size = 5 * mn
    map_bits, number0, number1 = location_header(active_map)
    n_extract = fixed_header_size + len(map_bits)
    if n_extract > len(coordinates):
        raise HdrCapacityError("Header exceeds the available parity region")
    active_map = location_map.copy()
    active_map[-n_extract:] = 1
    map_bits, number0, number1 = location_header(active_map)
    n_extract = fixed_header_size + len(map_bits)
    if n_extract > len(coordinates):
        raise HdrCapacityError("Header exceeds the available parity region")

    tail_start = len(coordinates) - n_extract
    eligible_indices = np.flatnonzero(active_map[:tail_start] == 0)
    capacity = max(0, int(eligible_indices.size) - n_extract)
    sequence_size = n_extract + payload_size
    if eligible_indices.size < sequence_size:
        raise HdrCapacityError(
            f"Insufficient capacity: need {sequence_size} embeddable/header bits, "
            f"but only {eligible_indices.size} are available"
        )

    tail_coordinates = coordinates[tail_start:]
    tail_rows, tail_cols = tail_coordinates.T
    original_tail_lsbs = (original[tail_rows, tail_cols] & np.uint16(1)).astype(np.uint8)

    fixed_header = (
        _int_to_bits(len(map_bits), mn)
        + _int_to_bits(payload_size, mn)
        + _int_to_bits(n_extract, mn)
        + _int_to_bits(number1, mn)
        + _int_to_bits(number0, mn)
    )
    header = list(map_bits) + fixed_header
    if len(header) != n_extract:
        raise RuntimeError("Internal header size mismatch")

    watermarked[tail_rows, tail_cols] = (
        (original[tail_rows, tail_cols] & np.uint16(0xFFFE))
        | np.asarray(header, dtype=np.uint16)
    )

    sequence = np.concatenate((original_tail_lsbs, payload_bits.astype(np.uint8)))
    if eligible_indices.size < sequence.size:
        raise HdrCapacityError("Payload and preserved header bits did not fit")
    data_indices = eligible_indices[:sequence.size]
    data_rows, data_cols = coordinates[data_indices].T
    data_predictions = prediction[data_rows, data_cols].astype(np.int64)
    data_values = original[data_rows, data_cols].astype(np.int64)
    expanded = data_predictions + 2 * (data_values - data_predictions) + sequence.astype(np.int64)
    if np.any(expanded < 0) or np.any(expanded > MAX_UINT16):
        raise RuntimeError("Expansion crossed uint16 bounds despite location map")
    watermarked[data_rows, data_cols] = expanded.astype(np.uint16)

    if np.any(watermarked < 0) or np.any(watermarked > MAX_UINT16):
        raise RuntimeError("Invalid uint16 value in watermarked carrier")

    errors = values - predictions
    error_counts = {
        int(value): int(count)
        for value, count in zip(*np.unique(errors, return_counts=True))
    }

    return watermarked, HdrEmbedMetadata(
        payload_size=payload_size,
        capacity=capacity,
        mn=mn,
        threshold_positive=0,
        threshold_negative=0,
        location_map_size=len(map_bits),
        header_size=n_extract,
        overflow_count=overflow_count,
        underflow_count=underflow_count,
        prediction_error_distribution=error_counts,
        location_map=active_map.copy(),
    )
