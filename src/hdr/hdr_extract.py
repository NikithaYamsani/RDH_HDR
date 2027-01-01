from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import importlib.util
from pathlib import Path
import zlib

import numpy as np

from .integer_predictor import (
    embeddable_coordinates,
    enc_order,
    predict_four_orthogonal,
)
from .hdr_embed import (
    MAX_UINT16,
    _EXTENDED_HEADER_BITS,
    _EXTENDED_HEADER_MAGIC,
    _TWO_PASS_HEADER_MAGIC,
    _TWO_PASS_MARKER_BITS,
    _METHOD_IDS,
)
from .predictor import (
    CNN_BIAS_BITS,
    _predict_cnn_uint16_with_raw,
    confidence_order_uint16,
    predict_uint16,
)


class HdrHeaderError(ValueError):
    pass


@dataclass(frozen=True)
class HdrExtractMetadata:
    payload_size: int
    location_map_size: int
    header_size: int
    method: str = "baseline"
    threshold_negative: int = 0
    threshold_positive: int = 0
    ordering_mode: str = "raster"
    two_pass: bool = False
    pass_payload_sizes: tuple[int, int] = (0, 0)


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


def _decompress_ordered_location_map(
    bits: list[int],
    counts: list[int],
    length: int,
) -> np.ndarray:
    if sum(counts) != length:
        raise HdrHeaderError("Location-map counts do not match ordered region")
    packed_bits = np.packbits(np.asarray(bits, dtype=np.uint8), bitorder="big")
    try:
        packed_map = zlib.decompress(packed_bits.tobytes())
    except zlib.error as exc:
        raise HdrHeaderError("Unable to decode ordered location map") from exc
    decoded = np.unpackbits(
        np.frombuffer(packed_map, dtype=np.uint8), bitorder="big"
    )
    if decoded.size < length:
        raise HdrHeaderError("Decoded ordered location map is truncated")
    active_map = decoded[:length].astype(np.uint8, copy=False)
    if int(np.count_nonzero(active_map)) != counts[1]:
        raise HdrHeaderError("Ordered location-map counts are inconsistent")
    return active_map


def _extract_baseline_two_pass(
    watermarked: np.ndarray,
    coordinates: np.ndarray,
    mn: int,
) -> tuple[np.ndarray, np.ndarray, HdrExtractMetadata]:
    fixed_header_size = 5 * mn + _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
    if fixed_header_size > len(coordinates):
        raise HdrHeaderError("Two-pass baseline header exceeds parity region")
    rows, cols = coordinates.T
    fixed_start = len(coordinates) - fixed_header_size
    fixed_header = (
        watermarked[
            rows[fixed_start:fixed_start + 5 * mn],
            cols[fixed_start:fixed_start + 5 * mn],
        ] & np.uint16(1)
    ).tolist()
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
    total_header_size = fixed_header_size + encoded_location_size
    if encoded_header_size != total_header_size:
        raise HdrHeaderError("Decoded two-pass baseline header size is inconsistent")
    tail_start = len(coordinates) - total_header_size
    if number1 == 0:
        active_map = np.zeros(len(coordinates), dtype=np.uint8)
    else:
        if number0 + number1 != len(coordinates):
            raise HdrHeaderError("Two-pass location-map counts do not match parity region")
        location_start = len(coordinates) - total_header_size
        location_rows, location_cols = coordinates[
            location_start:location_start + encoded_location_size
        ].T
        location_bits = (watermarked[location_rows, location_cols] & np.uint16(1)).tolist()
        active_map = np.asarray(
            range_decode(location_bits, [number0, number1], len(coordinates)),
            dtype=np.uint8,
        )
    eligible_indices = np.flatnonzero(active_map[:tail_start] == 0)
    sequence_size = total_header_size + payload_size
    if eligible_indices.size < sequence_size:
        raise HdrHeaderError("Two-pass baseline sequence is shorter than header and payload")
    prediction = predict_four_orthogonal(watermarked)
    data_rows, data_cols = coordinates[eligible_indices[:sequence_size]].T
    differences = (
        watermarked[data_rows, data_cols].astype(np.int64)
        - prediction[data_rows, data_cols].astype(np.int64)
    )
    restored_values = prediction[data_rows, data_cols].astype(np.int64) + differences // 2
    if np.any(restored_values < 0) or np.any(restored_values > MAX_UINT16):
        raise HdrHeaderError("Invalid restored two-pass baseline uint16 value")
    restored = np.array(watermarked, dtype=np.uint16, copy=True)
    restored[data_rows, data_cols] = restored_values.astype(np.uint16)
    extracted = (differences & 1).astype(np.uint8)
    tail_rows, tail_cols = coordinates[-total_header_size:].T
    restored[tail_rows, tail_cols] = (
        (restored[tail_rows, tail_cols] & np.uint16(0xFFFE))
        | extracted[:total_header_size]
    )
    return (
        restored,
        extracted[total_header_size:].astype(np.uint8, copy=False),
        HdrExtractMetadata(
            payload_size=payload_size,
            location_map_size=encoded_location_size,
            header_size=total_header_size,
            method="baseline",
            threshold_negative=0,
            threshold_positive=0,
            ordering_mode="raster",
        ),
    )


def _extract_extended_uint16(
    watermarked: np.ndarray,
    coordinates: np.ndarray,
    mn: int,
    extension: list[int],
    parity: int,
    predictor: str = "four",
    ordering_mode: str = "enc",
) -> tuple[np.ndarray, np.ndarray, HdrExtractMetadata]:
    pointer = 64
    method_id = _bits_to_int(extension[pointer:pointer + 2])
    pointer += 2
    threshold_negative = -_bits_to_int(extension[pointer:pointer + 8])
    pointer += 8
    threshold_positive = _bits_to_int(extension[pointer:pointer + 8])
    method = {value: key for key, value in _METHOD_IDS.items()}.get(method_id)
    if method not in ("baseline", "enc", "enc_gt"):
        raise HdrHeaderError("Unsupported ordered embedding method")
    if predictor == "cnn" and method == "baseline":
        raise HdrHeaderError("predictor='cnn' is unsupported for method='baseline'")
    if ordering_mode == "confidence" and method == "baseline":
        raise HdrHeaderError("ordering_mode='confidence' is unsupported for method='baseline'")

    is_two_pass = _bits_to_int(extension[:64]) == _TWO_PASS_HEADER_MAGIC
    fixed_header_size = (
        5 * mn + _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
        if is_two_pass
        else 5 * mn + _EXTENDED_HEADER_BITS
    ) + (CNN_BIAS_BITS if predictor == "cnn" else 0)
    if fixed_header_size > len(coordinates):
        raise HdrHeaderError("Extended header size exceeds parity region")
    rows, cols = coordinates.T
    fixed_start = len(coordinates) - fixed_header_size
    fixed_header = (
        watermarked[rows[fixed_start:fixed_start + 5 * mn],
                    cols[fixed_start:fixed_start + 5 * mn]] & 1
    ).tolist()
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

    compact_map = method in ("enc", "enc_gt") and encoded_location_size == 1
    if compact_map:
        total_header_size = encoded_header_size
        compact_map_area_size = total_header_size - fixed_header_size
        if compact_map_area_size < 1:
            raise HdrHeaderError("Compact location-map area is too small")
    else:
        total_header_size = fixed_header_size + encoded_location_size
        compact_map_area_size = 0
        if encoded_header_size != total_header_size:
            raise HdrHeaderError("Decoded extended header size is inconsistent")
    if total_header_size > len(coordinates):
        raise HdrHeaderError("Extended header exceeds parity region")

    tail_coordinates = coordinates[-total_header_size:]
    location_start = len(coordinates) - total_header_size
    confidence_prediction = None
    cached_predictions = None
    if ordering_mode == "confidence":
        bias_coordinates = coordinates[
            -(_EXTENDED_HEADER_BITS + CNN_BIAS_BITS):-_EXTENDED_HEADER_BITS
        ]
        if bias_coordinates.shape[0] != CNN_BIAS_BITS:
            raise HdrHeaderError("CNN bias byte is missing from the extended header")
        bias_rows, bias_cols = bias_coordinates.T
        cnn_bias = _bits_to_int(
            (watermarked[bias_rows, bias_cols] & np.uint16(1)).tolist()
        )
        cached_predictions, _, confidence_prediction = _predict_cnn_uint16_with_raw(
            watermarked,
            parity,
            cnn_bias=cnn_bias,
        )
        order = confidence_order_uint16(
            watermarked,
            parity,
            _cnn_prediction=confidence_prediction,
        )
    else:
        order = enc_order(watermarked, coordinates)
    inverse_order = np.empty(order.size, dtype=np.int64)
    inverse_order[order] = np.arange(order.size, dtype=np.int64)
    raster_header_indices = np.arange(
        order.size - total_header_size, order.size
    )
    header_order_indices = inverse_order[raster_header_indices]
    header_mask = np.zeros(order.size, dtype=bool)
    header_mask[header_order_indices] = True
    embedding_order_indices = np.flatnonzero(~header_mask)
    if compact_map:
        map_area_coordinates = coordinates[
            location_start:location_start + compact_map_area_size
        ]
        map_rows, map_cols = map_area_coordinates.T
        map_area_bits = (
            watermarked[map_rows, map_cols] & np.uint16(1)
        ).tolist()
        if not map_area_bits or map_area_bits[0] != 1 or any(map_area_bits[1:]):
            raise HdrHeaderError("Invalid compact location-map flag or padding")
        if number0 != embedding_order_indices.size or number1 not in (0, 1):
            raise HdrHeaderError("Compact location-map counts are inconsistent")
        header_rows, header_cols = tail_coordinates.T
        header_bits = (
            watermarked[header_rows, header_cols] & np.uint16(1)
        ).tolist()
        parity_start = compact_map_area_size + 3 * mn
        parity_end = parity_start + mn
        if parity_end > len(header_bits):
            raise HdrHeaderError("Compact header parity field is out of bounds")
        calculated_parity = (
            sum(header_bits[:parity_start])
            + sum(header_bits[parity_end:])
        ) & 1
        if calculated_parity != number1:
            raise HdrHeaderError("Compact header parity check failed")
        active_map = np.zeros(embedding_order_indices.size, dtype=np.uint8)
    else:
        if number0 + number1 != embedding_order_indices.size:
            raise HdrHeaderError("Location-map counts do not match parity region")
        location_rows, location_cols = coordinates[
            location_start:location_start + encoded_location_size
        ].T
        location_bits = (
            watermarked[location_rows, location_cols] & np.uint16(1)
        ).tolist()
        active_map = _decompress_ordered_location_map(
            location_bits,
            [number0, number1],
            int(embedding_order_indices.size),
        )

    ordered_coordinates = coordinates[order]
    data_coordinates = ordered_coordinates[embedding_order_indices]
    if ordering_mode == "confidence":
        predictions = cached_predictions
    elif predictor == "cnn":
        bias_coordinates = coordinates[
            -(_EXTENDED_HEADER_BITS + CNN_BIAS_BITS):-_EXTENDED_HEADER_BITS
        ]
        if bias_coordinates.shape[0] != CNN_BIAS_BITS:
            raise HdrHeaderError("CNN bias byte is missing from the extended header")
        bias_rows, bias_cols = bias_coordinates.T
        cnn_bias = _bits_to_int(
            (watermarked[bias_rows, bias_cols] & np.uint16(1)).tolist()
        )
        predictions, _ = predict_uint16(
            watermarked,
            predictor="cnn",
            parity=parity,
            cnn_bias=cnn_bias,
        )
    else:
        predictions = predict_four_orthogonal(watermarked)
    data_rows, data_cols = data_coordinates.T
    marked_values = watermarked[data_rows, data_cols].astype(np.int64)
    predicted_values = predictions[data_rows, data_cols].astype(np.int64)
    differences = marked_values - predicted_values
    restored = np.array(watermarked, dtype=np.uint16, copy=True)
    sequence_size = total_header_size + payload_size

    if method == "enc":
        eligible = np.flatnonzero(active_map == 0)
        if eligible.size < sequence_size:
            raise HdrHeaderError("Extracted sequence is shorter than header and payload")
        selected = eligible[:sequence_size]
        selected_rows, selected_cols = data_coordinates[selected].T
        selected_differences = differences[selected]
        restored_values = predicted_values[selected] + selected_differences // 2
        if np.any(restored_values < 0) or np.any(restored_values > MAX_UINT16):
            raise HdrHeaderError("Invalid restored uint16 value")
        restored[selected_rows, selected_cols] = restored_values.astype(np.uint16)
        extracted = (selected_differences & 1).astype(np.uint8)
    else:
        center = (
            (differences >= 2 * threshold_negative)
            & (differences <= 2 * threshold_positive + 1)
        )
        eligible_center = np.flatnonzero((active_map == 0) & center)
        if eligible_center.size < sequence_size:
            raise HdrHeaderError(
                "Extended location map does not identify the expected expanded samples"
            )
        selected = eligible_center[:sequence_size]
        stop_index = int(selected[-1])
        selected_rows, selected_cols = data_coordinates[selected].T
        restored_values = predicted_values[selected] + differences[selected] // 2
        within_sequence_prefix = np.arange(active_map.size) <= stop_index
        low = (
            (active_map == 0)
            & within_sequence_prefix
            & (differences < 2 * threshold_negative)
        )
        high = (
            (active_map == 0)
            & within_sequence_prefix
            & (differences > 2 * threshold_positive + 1)
        )
        low_indices = np.flatnonzero(low)
        high_indices = np.flatnonzero(high)
        low_rows, low_cols = data_coordinates[low_indices].T
        high_rows, high_cols = data_coordinates[high_indices].T
        low_restored = marked_values[low_indices] - threshold_negative
        high_restored = marked_values[high_indices] - threshold_positive - 1
        if (
            np.any(restored_values < 0)
            or np.any(restored_values > MAX_UINT16)
            or np.any(low_restored < 0)
            or np.any(low_restored > MAX_UINT16)
            or np.any(high_restored < 0)
            or np.any(high_restored > MAX_UINT16)
        ):
            raise HdrHeaderError("Invalid restored uint16 value")
        restored[selected_rows, selected_cols] = restored_values.astype(np.uint16)
        restored[low_rows, low_cols] = low_restored.astype(np.uint16)
        restored[high_rows, high_cols] = high_restored.astype(np.uint16)
        extracted = (differences[selected] & 1).astype(np.uint8)

    tail_rows, tail_cols = tail_coordinates.T
    restored[tail_rows, tail_cols] = (
        (restored[tail_rows, tail_cols] & np.uint16(0xFFFE))
        | extracted[:total_header_size]
    )
    extracted_payload = extracted[total_header_size:].astype(np.uint8, copy=False)
    return restored, extracted_payload, HdrExtractMetadata(
        payload_size=int(extracted_payload.size),
        location_map_size=encoded_location_size,
        header_size=total_header_size,
        method=method,
        threshold_negative=threshold_negative,
        threshold_positive=threshold_positive,
        ordering_mode=ordering_mode,
    )


def extract_uint16(
    watermarked: np.ndarray,
    parity: int = 0,
    two_pass: bool | None = None,
    *,
    predictor: str = "four",
    ordering_mode: str = "enc",
) -> tuple[np.ndarray, np.ndarray, HdrExtractMetadata]:
    if watermarked.dtype != np.uint16:
        raise ValueError("Watermarked carrier must use uint16")
    if watermarked.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")
    if predictor not in ("four", "cnn"):
        raise ValueError("Predictor must be 'four' or 'cnn'")
    if ordering_mode not in ("enc", "confidence"):
        raise ValueError("Ordering mode must be 'enc' or 'confidence'")
    if ordering_mode == "confidence" and predictor != "cnn":
        raise ValueError("ordering_mode='confidence' requires predictor='cnn'")
    if predictor == "cnn" and two_pass is True:
        raise ValueError("predictor='cnn' does not support two_pass=True")

    if two_pass is not False or predictor == "cnn":
        pass2_coordinates = embeddable_coordinates(watermarked.shape, 1)
        if pass2_coordinates.size >= _TWO_PASS_MARKER_BITS:
            marker_coordinates = pass2_coordinates[-_TWO_PASS_MARKER_BITS:]
            marker_rows, marker_cols = marker_coordinates.T
            marker = (
                watermarked[marker_rows, marker_cols] & np.uint16(1)
            ).tolist()
            is_marked = _bits_to_int(marker) == _TWO_PASS_HEADER_MAGIC
        else:
            is_marked = False
        if is_marked:
            if predictor == "cnn":
                raise HdrHeaderError("predictor='cnn' does not support two-pass headers")
            restricted = pass2_coordinates[:-_TWO_PASS_MARKER_BITS]
            mn2 = max(1, int(np.ceil(np.log2(len(restricted) + 1))))
            extension_coordinates = restricted[-(
                _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
            ):]
            extension_rows, extension_cols = extension_coordinates.T
            extension = (
                watermarked[extension_rows, extension_cols] & np.uint16(1)
            ).tolist()
            method_id = _bits_to_int(extension[64:66])
            method = {value: key for key, value in _METHOD_IDS.items()}.get(method_id)
            if method == "baseline":
                pass2_restored, pass2_payload, pass2_meta = _extract_baseline_two_pass(
                    watermarked, restricted, mn2
                )
            else:
                pass2_restored, pass2_payload, pass2_meta = _extract_extended_uint16(
                    watermarked,
                    restricted,
                    mn2,
                    extension,
                    parity=1,
                    predictor=predictor,
                    ordering_mode=ordering_mode,
                )
            marker_restore = extension[
                _EXTENDED_HEADER_BITS:
                _EXTENDED_HEADER_BITS + _TWO_PASS_MARKER_BITS
            ]
            pass2_restored[marker_rows, marker_cols] = (
                (pass2_restored[marker_rows, marker_cols] & np.uint16(0xFFFE))
                | np.asarray(marker_restore, dtype=np.uint16)
            )
            pass1_restored, pass1_payload, pass1_meta = extract_uint16(
                pass2_restored,
                parity=0,
                two_pass=False,
                predictor=predictor,
                ordering_mode=ordering_mode,
            )
            combined_payload = np.concatenate((pass1_payload, pass2_payload)).astype(
                np.uint8, copy=False
            )
            combined = HdrExtractMetadata(
                payload_size=int(combined_payload.size),
                location_map_size=(
                    int(pass1_meta.location_map_size) + int(pass2_meta.location_map_size)
                ),
                header_size=int(pass1_meta.header_size) + int(pass2_meta.header_size),
                method=pass2_meta.method,
                threshold_negative=pass2_meta.threshold_negative,
                threshold_positive=pass2_meta.threshold_positive,
                ordering_mode=pass2_meta.ordering_mode,
                two_pass=True,
                pass_payload_sizes=(
                    int(pass1_payload.size),
                    int(pass2_payload.size),
                ),
            )
            return pass1_restored, combined_payload, combined

    restored = np.array(watermarked, dtype=np.uint16, copy=True)
    prediction = predict_four_orthogonal(watermarked)
    coordinates = embeddable_coordinates(watermarked.shape, parity)
    if coordinates.size == 0:
        raise HdrHeaderError("No embeddable pixels with the selected parity")

    mn = max(1, int(np.ceil(np.log2(len(coordinates) + 1))))
    extension_coordinates = coordinates[-_EXTENDED_HEADER_BITS:]
    extension_rows, extension_cols = extension_coordinates.T
    extension = (
        watermarked[extension_rows, extension_cols] & np.uint16(1)
    ).tolist()
    extension_magic = _bits_to_int(extension[:64])
    if extension_magic == _EXTENDED_HEADER_MAGIC:
        return _extract_extended_uint16(
            watermarked,
            coordinates,
            mn,
            extension,
            parity,
            predictor=predictor,
            ordering_mode=ordering_mode,
        )
    if (extension_magic ^ _EXTENDED_HEADER_MAGIC).bit_count() == 1:
        raise HdrHeaderError("Extended header magic is corrupted")
    if predictor == "cnn":
        raise HdrHeaderError("predictor='cnn' requires an enc or enc_gt extended header")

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
