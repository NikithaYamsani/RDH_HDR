from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Iterable
import zlib

import importlib.util
from pathlib import Path

import numpy as np

from .integer_predictor import (
    embeddable_coordinates,
    enc_order,
    predict_four_orthogonal,
)
from .predictor import (
    CNN_BIAS_BITS,
    _predict_cnn_uint16_with_raw,
    confidence_allocation_bits,
    confidence_order_uint16,
    confidence_scores_uint16,
    predict_uint16,
)


MAX_UINT16 = 65535
_EXTENDED_HEADER_MAGIC = 0xD6B71F9A2C4E8053
_EXTENDED_HEADER_BITS = 64 + 2 + 8 + 8
_TWO_PASS_HEADER_MAGIC = 0xA71C5E39D82F6B04
_TWO_PASS_MARKER_BITS = 64
_METHOD_IDS = {"baseline": 0, "enc": 1, "enc_gt": 2}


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
    method: str = "baseline"
    ordering_mode: str = "raster"
    two_pass: bool = False
    pass_payload_sizes: tuple[int, int] = (0, 0)
    pass_metadata: tuple[object, ...] = ()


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


def _compress_ordered_location_map(
    location_map: np.ndarray,
) -> tuple[list[int], int, int]:
    flat = np.asarray(location_map, dtype=np.uint8).ravel()
    packed = np.packbits(flat, bitorder="big").tobytes()
    encoded = zlib.compress(packed)
    bits = np.unpackbits(
        np.frombuffer(encoded, dtype=np.uint8), bitorder="big"
    ).tolist()
    number1 = int(np.count_nonzero(flat))
    return bits, int(flat.size - number1), number1


def _extended_header_bits(method: str, threshold_negative: int, threshold_positive: int) -> list[int]:
    if method not in _METHOD_IDS:
        raise ValueError(f"Unsupported extended method: {method}")
    if threshold_negative > 0 or threshold_positive < 0:
        raise ValueError("Thresholds must satisfy Tn <= 0 <= Tp")
    return (
        _int_to_bits(_EXTENDED_HEADER_MAGIC, 64)
        + _int_to_bits(_METHOD_IDS[method], 2)
        + _int_to_bits(abs(threshold_negative), 8)
        + _int_to_bits(threshold_positive, 8)
    )


def _two_pass_extended_header_bits(
    method: str,
    threshold_negative: int,
    threshold_positive: int,
    marker_restoration_bits: list[int],
) -> list[int]:
    if len(marker_restoration_bits) != _TWO_PASS_MARKER_BITS:
        raise ValueError("Two-pass marker restoration block must contain 64 bits")
    return (
        _int_to_bits(_TWO_PASS_HEADER_MAGIC, 64)
        + _int_to_bits(_METHOD_IDS[method], 2)
        + _int_to_bits(abs(threshold_negative), 8)
        + _int_to_bits(threshold_positive, 8)
        + marker_restoration_bits
    )


def _threshold_transform(
    values: np.ndarray,
    predictions: np.ndarray,
    threshold_negative: int,
    threshold_positive: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    errors = values - predictions
    center = (errors >= threshold_negative) & (errors <= threshold_positive)
    high = errors > threshold_positive
    low = errors < threshold_negative
    expanded_zero = predictions + 2 * errors
    expanded_one = expanded_zero + 1
    shifted = np.where(
        high,
        values + threshold_positive + 1,
        np.where(low, values + threshold_negative, expanded_zero),
    )
    underflow = (center & ((expanded_zero < 0) | (expanded_one < 0))) | (
        ~center & (shifted < 0)
    )
    overflow = (center & ((expanded_zero > MAX_UINT16) | (expanded_one > MAX_UINT16))) | (
        ~center & (shifted > MAX_UINT16)
    )
    return center, high, low, shifted, underflow | overflow


def _build_ordered_plan(
    values: np.ndarray,
    predictions: np.ndarray,
    raster_coordinates: np.ndarray,
    order: np.ndarray,
    payload_size: int,
    mn: int,
    method: str,
    threshold_negative: int,
    threshold_positive: int,
    two_pass_marker: bool = False,
    cnn_bias_bits: int = 0,
) -> dict[str, object] | None:
    ordered_values = values[order]
    ordered_predictions = predictions[order]
    errors = ordered_values - ordered_predictions
    if method == "enc":
        center = np.ones(errors.size, dtype=bool)
        expanded_zero = ordered_predictions + 2 * errors
        expanded_one = expanded_zero + 1
        shifted = expanded_zero
        underflow = (expanded_zero < 0) | (expanded_one < 0)
        overflow = (expanded_zero > MAX_UINT16) | (expanded_one > MAX_UINT16)
    else:
        center, _, _, shifted, boundary = _threshold_transform(
            ordered_values,
            ordered_predictions,
            threshold_negative,
            threshold_positive,
        )
        expanded_zero = ordered_predictions + 2 * errors
        expanded_one = expanded_zero + 1
        underflow = (center & ((expanded_zero < 0) | (expanded_one < 0))) | (
            ~center & (shifted < 0)
        )
        overflow = (center & ((expanded_zero > MAX_UINT16) | (expanded_one > MAX_UINT16))) | (
            ~center & (shifted > MAX_UINT16)
        )
        if not np.array_equal(boundary, underflow | overflow):
            raise RuntimeError("Inconsistent uint16 boundary classification")

    boundary_map = (underflow | overflow).astype(np.uint8)
    inverse_order = np.empty(order.size, dtype=np.int64)
    inverse_order[order] = np.arange(order.size, dtype=np.int64)
    fixed_header_size = (
        5 * mn + _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
        if two_pass_marker
        else 5 * mn + _EXTENDED_HEADER_BITS
    ) + cnn_bias_bits
    if fixed_header_size > order.size:
        raise HdrCapacityError("Extended header exceeds the available parity region")
    potential = ~boundary_map.astype(bool)
    if method == "enc_gt":
        potential &= center
    if np.count_nonzero(potential) < fixed_header_size + payload_size:
        return None

    n_extract = fixed_header_size + len(_compress_ordered_location_map(boundary_map)[0])
    seen_sizes: set[int] = set()
    available_count = 0
    fits = False
    for _ in range(32):
        if n_extract > order.size:
            raise HdrCapacityError("Header exceeds the available parity region")
        raster_header_indices = np.arange(order.size - n_extract, order.size)
        header_order_indices = inverse_order[raster_header_indices]
        header_mask = np.zeros(order.size, dtype=bool)
        header_mask[header_order_indices] = True
        embedding_indices = np.flatnonzero(~header_mask)
        active_map = boundary_map[embedding_indices].copy()
        if method == "enc_gt":
            eligible_center = center[embedding_indices] & (active_map == 0)
            sequence_size = n_extract + payload_size
            eligible_prefix = np.cumsum(eligible_center, dtype=np.int64)
            available_count = int(eligible_prefix[-1]) if eligible_prefix.size else 0
            fits = available_count >= sequence_size
            selected = (
                np.searchsorted(
                    eligible_prefix,
                    np.arange(1, sequence_size + 1, dtype=np.int64),
                    side="left",
                )
                if fits else np.empty(0, dtype=np.int64)
            )
        else:
            eligible = active_map == 0
            eligible_prefix = np.cumsum(eligible, dtype=np.int64)
            available_count = int(eligible_prefix[-1]) if eligible_prefix.size else 0
            sequence_size = n_extract + payload_size
            fits = available_count >= sequence_size
            selected = (
                np.searchsorted(
                    eligible_prefix,
                    np.arange(1, sequence_size + 1, dtype=np.int64),
                    side="left",
                )
                if fits else np.empty(0, dtype=np.int64)
            )

        map_bits, number0, number1 = _compress_ordered_location_map(active_map)
        new_size = fixed_header_size + len(map_bits)
        if new_size == n_extract:
            if not fits:
                return None
            break
        if new_size in seen_sizes:
            raise HdrCapacityError("Could not stabilize the ordered header size")
        seen_sizes.add(n_extract)
        n_extract = new_size
    else:
        raise HdrCapacityError("Could not stabilize the ordered header size")

    data_capacity = max(0, available_count - n_extract)
    return {
        "active_map": active_map,
        "map_bits": map_bits,
        "number0": int(number0),
        "number1": int(number1),
        "header_size": n_extract,
        "selected": selected,
        "embedding_indices": embedding_indices,
        "selected_order_indices": embedding_indices[selected],
        "capacity": data_capacity,
        "center": center,
        "shifted": shifted,
        "underflow": underflow,
        "overflow": overflow,
        "errors": errors,
        "boundary_map": boundary_map,
    }


def _allocation_scale(widths: np.ndarray) -> np.ndarray:
    return np.left_shift(np.int64(1), np.asarray(widths, dtype=np.int64))


def _confidence_expansion_limits(
    predictions: np.ndarray,
    errors: np.ndarray,
    widths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Reject a pixel unless every chunk in its width fits in uint16."""
    scale = _allocation_scale(widths)
    start = predictions.astype(np.int64, copy=False) + errors.astype(np.int64, copy=False) * scale
    end = start + scale - 1
    active = np.asarray(widths, dtype=np.int64) > 0
    return active & (start < 0), active & (end > MAX_UINT16)


def _select_allocation_prefix(
    active_map: np.ndarray,
    widths: np.ndarray,
    sequence_size: int,
) -> tuple[np.ndarray, int]:
    """Return embedding-region indices whose full widths cover sequence_size bits."""
    widths = np.asarray(widths, dtype=np.int64)
    usable = (np.asarray(active_map) == 0) & (widths > 0)
    weights = np.where(usable, widths, np.int64(0)).astype(np.int64, copy=False)
    if weights.size == 0:
        return np.empty(0, dtype=np.int64), 0
    prefix = np.cumsum(weights)
    available = int(prefix[-1])
    if sequence_size <= 0 or available < sequence_size:
        return np.empty(0, dtype=np.int64), available
    previous = prefix - weights
    return np.flatnonzero(usable & (previous < sequence_size)), available


def _chunks_from_bits(bits: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Pack a bit string into per-pixel integers, LSB first, zero-padding the tail."""
    widths = np.asarray(widths, dtype=np.int64)
    payload = np.asarray(bits, dtype=np.uint8).reshape(-1)
    total = int(widths.sum())
    if payload.size > total:
        raise RuntimeError("Bit string exceeds allocated expansion width")
    padded = np.zeros(total, dtype=np.int64)
    if payload.size:
        padded[:payload.size] = payload
    chunks = np.zeros(widths.shape, dtype=np.int64)
    if total == 0:
        return chunks
    offsets = np.cumsum(widths) - widths
    for shift in range(int(widths.max())):
        has = widths > shift
        chunks[has] |= padded[offsets[has] + shift] << np.int64(shift)
    return chunks


def _bits_from_chunks(chunks: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Unpack LSB-first pixel chunks, including unused high padding bits."""
    chunks = np.asarray(chunks, dtype=np.int64)
    widths = np.asarray(widths, dtype=np.int64)
    total = int(widths.sum())
    slots = np.zeros(total, dtype=np.uint8)
    if total == 0:
        return slots
    offsets = np.cumsum(widths) - widths
    for shift in range(int(widths.max())):
        has = widths > shift
        slots[offsets[has] + shift] = np.bitwise_and(
            chunks[has] >> np.int64(shift),
            np.int64(1),
        ).astype(np.uint8)
    return slots


def _build_confidence_allocation_plan(
    values: np.ndarray,
    predictions: np.ndarray,
    order: np.ndarray,
    payload_size: int,
    mn: int,
    cnn_bias_bits: int,
    widths: np.ndarray,
) -> dict[str, object] | None:
    ordered_values = values[order]
    ordered_predictions = predictions[order]
    ordered_widths = np.asarray(widths, dtype=np.int64)[order]
    errors = ordered_values - ordered_predictions
    underflow, overflow = _confidence_expansion_limits(
        ordered_predictions,
        errors,
        ordered_widths,
    )
    boundary_map = (underflow | overflow).astype(np.uint8)
    inverse_order = np.empty(order.size, dtype=np.int64)
    inverse_order[order] = np.arange(order.size, dtype=np.int64)
    fixed_header_size = 5 * mn + _EXTENDED_HEADER_BITS + cnn_bias_bits
    if fixed_header_size > order.size:
        raise HdrCapacityError("Extended header exceeds the available parity region")
    if int(ordered_widths[boundary_map == 0].sum()) < fixed_header_size + payload_size:
        return None

    n_extract = fixed_header_size + len(_compress_ordered_location_map(boundary_map)[0])
    seen_sizes: set[int] = set()
    available_count = 0
    fits = False
    selected = np.empty(0, dtype=np.int64)
    embedding_indices = np.empty(0, dtype=np.int64)
    active_map = np.empty(0, dtype=np.uint8)
    map_bits: list[int] = []
    number0 = 0
    number1 = 0
    selected_widths = np.empty(0, dtype=np.int64)
    for _ in range(32):
        if n_extract > order.size:
            raise HdrCapacityError("Header exceeds the available parity region")
        raster_header_indices = np.arange(order.size - n_extract, order.size)
        header_order_indices = inverse_order[raster_header_indices]
        header_mask = np.zeros(order.size, dtype=bool)
        header_mask[header_order_indices] = True
        embedding_indices = np.flatnonzero(~header_mask)
        active_map = boundary_map[embedding_indices].copy()
        embedding_widths = ordered_widths[embedding_indices]
        sequence_size = n_extract + payload_size
        selected, available_count = _select_allocation_prefix(
            active_map,
            embedding_widths,
            sequence_size,
        )
        fits = available_count >= sequence_size
        map_bits, number0, number1 = _compress_ordered_location_map(active_map)
        new_size = fixed_header_size + len(map_bits)
        if new_size == n_extract:
            if not fits:
                return None
            selected_widths = embedding_widths[selected]
            break
        if new_size in seen_sizes:
            raise HdrCapacityError("Could not stabilize the ordered header size")
        seen_sizes.add(n_extract)
        n_extract = new_size
    else:
        raise HdrCapacityError("Could not stabilize the ordered header size")

    return {
        "active_map": active_map,
        "map_bits": map_bits,
        "number0": int(number0),
        "number1": int(number1),
        "header_size": n_extract,
        "selected": selected,
        "embedding_indices": embedding_indices,
        "selected_order_indices": embedding_indices[selected],
        "selected_widths": selected_widths,
        "capacity": max(0, available_count - n_extract),
        "underflow": underflow,
        "overflow": overflow,
        "errors": errors,
    }


def _threshold_cost(
    errors: np.ndarray,
    boundary_map: np.ndarray,
    embedding_indices: np.ndarray,
    last_index: int,
    threshold_negative: int,
    threshold_positive: int,
) -> float:
    processed_indices = embedding_indices[embedding_indices <= last_index]
    valid_errors = errors[processed_indices[boundary_map[processed_indices] == 0]]
    histogram = np.bincount(
        valid_errors + MAX_UINT16,
        minlength=2 * MAX_UINT16 + 1,
    )
    occupied_bins = np.flatnonzero(histogram)
    error_values = occupied_bins.astype(np.int64) - MAX_UINT16
    costs = np.where(
        error_values > threshold_positive,
        float((threshold_positive + 1) ** 2),
        np.where(
            error_values < threshold_negative,
            float(threshold_negative**2),
            error_values.astype(np.float64) ** 2
            + error_values.astype(np.float64)
            + 0.5,
        ),
    )
    return float(
        np.sum(histogram[occupied_bins].astype(np.float64) * costs, dtype=np.float64)
    )


def _embed_ordered_uint16(
    carrier: np.ndarray,
    payload_bits: np.ndarray,
    parity: int,
    method: str,
    two_pass_marker: bool = False,
    predictor: str = "four",
    ordering_mode: str = "enc",
    allocation_mode: str = "fixed",
) -> tuple[np.ndarray, HdrEmbedMetadata]:
    original = np.array(carrier, dtype=np.uint16, copy=True)
    watermarked = original.copy()
    confidence_prediction = None
    if ordering_mode == "confidence":
        prediction, cnn_bias, confidence_prediction = _predict_cnn_uint16_with_raw(
            original,
            parity,
        )
    else:
        prediction, cnn_bias = predict_uint16(
            original,
            predictor=predictor,
            parity=parity,
        )
    cnn_bias_bits = CNN_BIAS_BITS if predictor == "cnn" else 0
    coordinates = embeddable_coordinates(original.shape, parity)
    if coordinates.size == 0:
        raise HdrCapacityError("No embeddable pixels with the selected chessboard parity")
    if two_pass_marker:
        if coordinates.size <= _TWO_PASS_MARKER_BITS:
            raise HdrCapacityError("Insufficient parity pixels for the two-pass marker")
        marker_coordinates = coordinates[-_TWO_PASS_MARKER_BITS:]
        marker_restore = (
            original[marker_coordinates[:, 0], marker_coordinates[:, 1]]
            & np.uint16(1)
        ).astype(np.uint8).tolist()
        coordinates = coordinates[:-_TWO_PASS_MARKER_BITS]

    if ordering_mode == "confidence":
        order = confidence_order_uint16(
            original,
            parity,
            _cnn_prediction=confidence_prediction,
        )
    else:
        order = enc_order(original, coordinates)
    rows, cols = coordinates.T
    values = original[rows, cols].astype(np.int64)
    predictions = prediction[rows, cols].astype(np.int64)
    mn = max(1, int(np.ceil(np.log2(len(coordinates) + 1))))
    selected_plan = None
    selected_thresholds = (0, 0)
    if method == "enc":
        selected_plan = _build_ordered_plan(
            values, predictions, coordinates, order, payload_bits.size, mn,
            method, 0, 0, two_pass_marker, cnn_bias_bits,
        )
    else:
        for negative, positive in (
            (negative, positive)
            for negative in range(-3, 1)
            for positive in range(0, 4)
        ):
            plan = _build_ordered_plan(
                values, predictions, coordinates, order, payload_bits.size, mn,
                method, negative, positive, two_pass_marker, cnn_bias_bits,
            )
            if plan is not None:
                cost = _threshold_cost(
                    plan["errors"], plan["boundary_map"],
                    plan["embedding_indices"],
                    int(plan["selected_order_indices"][-1]),
                    negative, positive,
                )
                candidate_key = (
                    cost,
                    abs(negative) + positive,
                    abs(negative),
                    positive,
                )
                selected_key = (
                    selected_plan["cost"],
                    abs(selected_thresholds[0]) + selected_thresholds[1],
                    abs(selected_thresholds[0]),
                    selected_thresholds[1],
                ) if selected_plan is not None else None
                if selected_key is None or candidate_key < selected_key:
                    plan["cost"] = cost
                    selected_plan = plan
                    selected_thresholds = (negative, positive)

        radius = 3
        while selected_plan is None and radius < 255:
            radius += 1
            feasible = []
            for negative in range(-radius, 1):
                for positive in range(0, radius + 1):
                    if max(-negative, positive) != radius:
                        continue
                    plan = _build_ordered_plan(
                        values, predictions, coordinates, order, payload_bits.size,
                        mn, method, negative, positive, two_pass_marker, cnn_bias_bits,
                    )
                    if plan is not None:
                        cost = _threshold_cost(
                            plan["errors"], plan["boundary_map"],
                            plan["embedding_indices"],
                            int(plan["selected_order_indices"][-1]),
                            negative, positive,
                        )
                        plan["cost"] = cost
                        feasible.append((cost, negative, positive, plan))
            if feasible:
                _, negative, positive, selected_plan = min(
                    feasible,
                    key=lambda row: (
                        row[0],
                        abs(row[1]) + row[2],
                        abs(row[1]),
                        row[2],
                    ),
                )
                selected_thresholds = (negative, positive)

    if selected_plan is None:
        raise HdrCapacityError(
            f"Insufficient capacity for {method} method at thresholds through magnitude 255"
        )

    threshold_negative, threshold_positive = selected_thresholds
    active_map = selected_plan["active_map"]
    map_bits = selected_plan["map_bits"]
    n_extract = selected_plan["header_size"]
    selected = selected_plan["selected"]
    ordered_coordinates = coordinates[order]
    embedding_indices = selected_plan["embedding_indices"]
    selected_order_indices = selected_plan["selected_order_indices"]
    tail_coordinates = coordinates[-n_extract:]
    tail_rows, tail_cols = tail_coordinates.T
    original_tail_lsbs = (original[tail_rows, tail_cols] & np.uint16(1)).astype(np.uint8)
    fixed_header = (
        _int_to_bits(len(map_bits), mn)
        + _int_to_bits(int(payload_bits.size), mn)
        + _int_to_bits(n_extract, mn)
        + _int_to_bits(selected_plan["number1"], mn)
        + _int_to_bits(selected_plan["number0"], mn)
    )
    cnn_bias_header = (
        _int_to_bits(int(cnn_bias), CNN_BIAS_BITS)
        if cnn_bias is not None
        else []
    )
    if two_pass_marker:
        header = (
            list(map_bits)
            + fixed_header
            + cnn_bias_header
            + _two_pass_extended_header_bits(
                method,
                threshold_negative,
                threshold_positive,
                marker_restore,
            )
        )
    else:
        header = (
            list(map_bits)
            + fixed_header
            + cnn_bias_header
            + _extended_header_bits(method, threshold_negative, threshold_positive)
        )
    if len(header) != n_extract:
        raise RuntimeError("Internal extended header size mismatch")
    watermarked[tail_rows, tail_cols] = (
        (original[tail_rows, tail_cols] & np.uint16(0xFFFE))
        | np.asarray(header, dtype=np.uint16)
    )

    sequence = np.concatenate((original_tail_lsbs, payload_bits.astype(np.uint8)))
    selected_rows, selected_cols = ordered_coordinates[selected_order_indices].T
    selected_predictions = prediction[selected_rows, selected_cols].astype(np.int64)
    selected_values = original[selected_rows, selected_cols].astype(np.int64)
    selected_errors = selected_values - selected_predictions
    if method == "enc":
        marked_values = selected_predictions + 2 * selected_errors + sequence.astype(np.int64)
        if np.any(marked_values < 0) or np.any(marked_values > MAX_UINT16):
            raise RuntimeError("ENC expansion crossed uint16 bounds")
        watermarked[selected_rows, selected_cols] = marked_values.astype(np.uint16)
    else:
        ordered_values = values[order]
        errors = selected_plan["errors"]
        center = selected_plan["center"]
        shifted = selected_plan["shifted"]
        active = selected_plan["active_map"]
        stop_order_index = int(selected_order_indices[-1])
        transform_indices = np.flatnonzero(
            (active == 0)
            & ~center[embedding_indices]
            & (embedding_indices <= stop_order_index)
        )
        transform_order_indices = embedding_indices[transform_indices]
        transform_rows, transform_cols = ordered_coordinates[transform_order_indices].T
        watermarked[transform_rows, transform_cols] = shifted[transform_order_indices].astype(np.uint16)
        marked_values = selected_predictions + 2 * selected_errors + sequence.astype(np.int64)
        if np.any(marked_values < 0) or np.any(marked_values > MAX_UINT16):
            raise RuntimeError("ENC-GT expansion crossed uint16 bounds")
        watermarked[selected_rows, selected_cols] = marked_values.astype(np.uint16)

    if two_pass_marker:
        marker_bits = _int_to_bits(_TWO_PASS_HEADER_MAGIC, _TWO_PASS_MARKER_BITS)
        marker_rows, marker_cols = marker_coordinates.T
        watermarked[marker_rows, marker_cols] = (
            (watermarked[marker_rows, marker_cols] & np.uint16(0xFFFE))
            | np.asarray(marker_bits, dtype=np.uint16)
        )

    watermarked_order = (
        confidence_order_uint16(
            watermarked,
            parity,
            _cnn_prediction=confidence_prediction,
        )
        if ordering_mode == "confidence"
        else enc_order(watermarked, coordinates)
    )
    if not np.array_equal(order, watermarked_order):
        if ordering_mode == "enc":
            raise RuntimeError("ENC order changed after embedding")
        raise RuntimeError("Confidence order changed after embedding")
    if np.any(watermarked < 0) or np.any(watermarked > MAX_UINT16):
        raise RuntimeError("Invalid uint16 value in watermarked carrier")

    errors = values - predictions
    error_counts = {
        int(value): int(count)
        for value, count in zip(*np.unique(errors, return_counts=True))
    }
    return watermarked, HdrEmbedMetadata(
        payload_size=int(payload_bits.size),
        capacity=int(selected_plan["capacity"]),
        mn=mn,
        threshold_positive=threshold_positive,
        threshold_negative=threshold_negative,
        location_map_size=len(map_bits),
        header_size=n_extract,
        overflow_count=int(np.count_nonzero(selected_plan["overflow"])),
        underflow_count=int(np.count_nonzero(selected_plan["underflow"])),
        prediction_error_distribution=error_counts,
        location_map=active_map.copy(),
        method=method,
        ordering_mode=ordering_mode,
    )


def _embed_baseline_two_pass(
   carrier: np.ndarray,
   payload_bits: np.ndarray,
   parity: int,
) -> tuple[np.ndarray, HdrEmbedMetadata]:
   original = np.array(carrier, dtype=np.uint16, copy=True)
   watermarked = original.copy()
   full_coordinates = embeddable_coordinates(original.shape, parity)
   if full_coordinates.size <= _TWO_PASS_MARKER_BITS:
       raise HdrCapacityError("Insufficient parity pixels for the two-pass marker")
   marker_coordinates = full_coordinates[-_TWO_PASS_MARKER_BITS:]
   marker_restore = (
       original[marker_coordinates[:, 0], marker_coordinates[:, 1]]
       & np.uint16(1)
   ).astype(np.uint8).tolist()
   coordinates = full_coordinates[:-_TWO_PASS_MARKER_BITS]
   if coordinates.size == 0:
       raise HdrCapacityError("No embeddable pixels remain after reserving the marker")

   prediction = predict_four_orthogonal(original)
   mn = max(1, int(np.ceil(np.log2(len(coordinates) + 1))))
   rows, cols = coordinates.T
   values = original[rows, cols].astype(np.int64)
   predictions = prediction[rows, cols].astype(np.int64)
   expanded_zero = predictions + 2 * (values - predictions)
   expanded_one = expanded_zero + 1
   underflow_mask = (expanded_zero < 0) | (expanded_one < 0)
   overflow_mask = (expanded_zero > MAX_UINT16) | (expanded_one > MAX_UINT16)
   boundary_map = (underflow_mask | overflow_mask).astype(np.uint8)

   base_fixed = 5 * mn
   ext_fixed = base_fixed + _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
   active_map = boundary_map.copy()
   map_bits, number0, number1 = compress_location_map(active_map)
   n_extract = ext_fixed + len(map_bits)
   active_map[-n_extract:] = 1
   map_bits, number0, number1 = compress_location_map(active_map)
   n_extract = ext_fixed + len(map_bits)
   if n_extract > len(coordinates):
       raise HdrCapacityError("Two-pass baseline header exceeds the parity region")

   tail_start = len(coordinates) - n_extract
   eligible_indices = np.flatnonzero(active_map[:tail_start] == 0)
   sequence_size = n_extract + payload_bits.size
   if eligible_indices.size < sequence_size:
       raise HdrCapacityError(
           f"Insufficient capacity: need {sequence_size} embeddable/header bits, "
           f"but only {eligible_indices.size} are available"
       )

   tail_coordinates = coordinates[tail_start:]
   tail_rows, tail_cols = tail_coordinates.T
   original_tail_lsbs = (
       original[tail_rows, tail_cols] & np.uint16(1)
   ).astype(np.uint8)
   fixed_header = (
       _int_to_bits(len(map_bits), mn)
       + _int_to_bits(payload_bits.size, mn)
       + _int_to_bits(n_extract, mn)
       + _int_to_bits(number1, mn)
       + _int_to_bits(number0, mn)
   )
   header = (
       list(map_bits)
       + fixed_header
       + _two_pass_extended_header_bits(
           "baseline", 0, 0, marker_restore
       )
   )
   if len(header) != n_extract:
       raise RuntimeError("Internal two-pass baseline header size mismatch")
   watermarked[tail_rows, tail_cols] = (
       (original[tail_rows, tail_cols] & np.uint16(0xFFFE))
       | np.asarray(header, dtype=np.uint16)
   )

   sequence = np.concatenate((original_tail_lsbs, payload_bits.astype(np.uint8)))
   data_indices = eligible_indices[:sequence.size]
   data_rows, data_cols = coordinates[data_indices].T
   data_predictions = predictions[data_indices]
   data_values = values[data_indices]
   expanded = data_predictions + 2 * (data_values - data_predictions) + sequence.astype(np.int64)
   if np.any(expanded < 0) or np.any(expanded > MAX_UINT16):
       raise RuntimeError("Baseline expansion crossed uint16 bounds")
   watermarked[data_rows, data_cols] = expanded.astype(np.uint16)

   marker_rows, marker_cols = marker_coordinates.T
   marker_bits = _int_to_bits(_TWO_PASS_HEADER_MAGIC, _TWO_PASS_MARKER_BITS)
   watermarked[marker_rows, marker_cols] = (
       (watermarked[marker_rows, marker_cols] & np.uint16(0xFFFE))
       | np.asarray(marker_bits, dtype=np.uint16)
   )
   if not np.array_equal(
       embeddable_coordinates(watermarked.shape, parity),
       full_coordinates,
   ):
       raise RuntimeError("Two-pass marker changed parity coordinates")
   if np.any(watermarked < 0) or np.any(watermarked > MAX_UINT16):
       raise RuntimeError("Invalid uint16 value in marked carrier")

   errors = values - predictions
   error_counts = {
       int(value): int(count)
       for value, count in zip(*np.unique(errors, return_counts=True))
   }
   return watermarked, HdrEmbedMetadata(
       payload_size=int(payload_bits.size),
       capacity=max(0, int(eligible_indices.size) - n_extract),
       mn=mn,
       threshold_positive=0,
       threshold_negative=0,
       location_map_size=len(map_bits),
       header_size=n_extract,
       overflow_count=int(np.count_nonzero(overflow_mask)),
       underflow_count=int(np.count_nonzero(underflow_mask)),
       prediction_error_distribution=error_counts,
       location_map=active_map.copy(),
       method="baseline",
       ordering_mode="raster",
       two_pass=True,
   )


def embed_uint16(
    carrier: np.ndarray,
    payload: Iterable[int],
    parity: int = 0,
    method: str = "baseline",
    two_pass: bool = False,
    *,
    predictor: str = "four",
    ordering_mode: str = "enc",
) -> tuple[np.ndarray, HdrEmbedMetadata]:
    if carrier.dtype != np.uint16:
        raise ValueError("Carrier must use uint16")
    if carrier.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")
    if method not in ("baseline", "enc", "enc_gt"):
        raise ValueError("Method must be 'baseline', 'enc', or 'enc_gt'")
    if predictor not in ("four", "cnn"):
        raise ValueError("Predictor must be 'four' or 'cnn'")
    if predictor == "cnn" and method == "baseline":
        raise ValueError("predictor='cnn' is supported only with method='enc' or 'enc_gt'")
    if predictor == "cnn" and two_pass:
        raise ValueError("predictor='cnn' does not support two_pass=True")
    if ordering_mode not in ("enc", "confidence"):
        raise ValueError("Ordering mode must be 'enc' or 'confidence'")
    if ordering_mode == "confidence" and predictor != "cnn":
        raise ValueError("ordering_mode='confidence' requires predictor='cnn'")
    if ordering_mode == "confidence" and two_pass:
        raise ValueError("ordering_mode='confidence' does not support two_pass=True")

    payload_bits = validate_payload(payload)
    if two_pass:
        total_size = int(payload_bits.size)
        def try_pass1(size: int) -> tuple[np.ndarray, HdrEmbedMetadata] | None:
            try:
                return embed_uint16(
                    carrier,
                    payload_bits[:size].tolist(),
                    parity=0,
                    method=method,
                    two_pass=False,
                )
            except HdrCapacityError:
                return None

        target_pass1 = total_size // 2
        best = try_pass1(target_pass1)
        best_size = target_pass1
        if best is None:
            best = try_pass1(0)
            if best is None:
                raise HdrCapacityError(
                    "Pass 1 cannot store its header and location map"
                )
            best_size = 0
            low, high = 1, target_pass1 - 1
            for _ in range(8):
                if low > high:
                    break
                mid = (low + high) // 2
                attempt = try_pass1(mid)
                if attempt is not None:
                    best = attempt
                    best_size = mid
                    low = mid + 1
                else:
                    high = mid - 1

        pass1_marked, pass1_metadata = best
        pass1_size = best_size

        remaining = payload_bits[pass1_size:]
        if remaining.size == 0:
            return pass1_marked, replace(
                pass1_metadata,
                two_pass=False,
                pass_payload_sizes=(pass1_size, 0),
                pass_metadata=(pass1_metadata,),
            )
        if method == "baseline":
            pass2_marked, pass2_metadata = _embed_baseline_two_pass(
                pass1_marked, remaining, parity=1
            )
        else:
            pass2_marked, pass2_metadata = _embed_ordered_uint16(
                pass1_marked, remaining, parity=1, method=method,
                two_pass_marker=True,
            )
        pass1_payload_sizes = (pass1_size, int(remaining.size))
        combined = HdrEmbedMetadata(
            payload_size=total_size,
            capacity=max(0, int(pass2_metadata.capacity)),
            mn=pass2_metadata.mn,
            threshold_positive=pass2_metadata.threshold_positive,
            threshold_negative=pass2_metadata.threshold_negative,
            location_map_size=(
                int(pass1_metadata.location_map_size if pass1_metadata else 0)
                + int(pass2_metadata.location_map_size)
            ),
            header_size=(
                int(pass1_metadata.header_size if pass1_metadata else 0)
                + int(pass2_metadata.header_size)
            ),
            overflow_count=(
                int(pass1_metadata.overflow_count if pass1_metadata else 0)
                + int(pass2_metadata.overflow_count)
            ),
            underflow_count=(
                int(pass1_metadata.underflow_count if pass1_metadata else 0)
                + int(pass2_metadata.underflow_count)
            ),
            prediction_error_distribution=pass2_metadata.prediction_error_distribution,
            location_map=pass2_metadata.location_map,
            method=method,
            ordering_mode="enc" if method != "baseline" else "raster",
            two_pass=True,
            pass_payload_sizes=pass1_payload_sizes,
            pass_metadata=(
                pass1_metadata,
                pass2_metadata,
            ),
        )
        return pass2_marked, combined

    if method != "baseline":
        return _embed_ordered_uint16(
            carrier,
            payload_bits,
            parity,
            method,
            predictor=predictor,
            ordering_mode=ordering_mode,
        )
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
