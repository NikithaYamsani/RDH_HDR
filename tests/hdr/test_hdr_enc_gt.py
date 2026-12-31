from importlib import metadata
from pathlib import Path
from typing import Literal

import numpy as np
import OpenEXR
import pytest

from src.hdr.hdr_embed import (
    HdrCapacityError,
    _extended_header_bits,
    _threshold_cost,
    embed_uint16,
)
from src.hdr.hdr_extract import extract_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16
from src.hdr.integer_predictor import (
    enc_complexity,
    enc_order,
    embeddable_coordinates,
    predict_four_orthogonal,
)


def test_enc_order_is_stable_and_uses_raster_ties():
    carrier = np.full((32, 40), 32768, dtype=np.uint16)
    coordinates = embeddable_coordinates(carrier.shape, parity=0)
    scores = enc_complexity(carrier, coordinates)
    order = enc_order(carrier, coordinates)
    assert np.all(scores == 0)
    assert np.array_equal(order, np.arange(coordinates.shape[0]))


def test_enc_complexity_matches_cyclic_and_twelve_sample_definition():
    carrier = np.zeros((9, 9), dtype=np.uint16)
    offsets = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -2), (-1, 2), (1, -2), (1, 2),
        (-2, -1), (-2, 1), (2, -1), (2, 1),
    )
    samples = np.arange(1, 13, dtype=np.uint16)
    for (row_offset, col_offset), value in zip(offsets, samples):
        carrier[4 + row_offset, 4 + col_offset] = value
    expected_c0 = (
        abs(3 - 1) + abs(1 - 4) + abs(4 - 2) + abs(2 - 3)
    ) / 4
    expected = expected_c0 + 0.5 * float(np.std(samples.astype(np.float64)))
    actual = enc_complexity(carrier, np.array([[4, 4]], dtype=np.int32))[0]
    assert np.isclose(actual, expected)

    carrier = np.arange(81, dtype=np.uint16).reshape(9, 9)
    test_coordinates = np.array([[1, 1], [1, 7], [7, 1], [4, 4]])
    actual_scores = enc_complexity(carrier, test_coordinates)
    offsets = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -2), (-1, 2), (1, -2), (1, 2),
        (-2, -1), (-2, 1), (2, -1), (2, 1),
    )
    expected_scores = []
    for row, col in test_coordinates:
        left, up = int(carrier[row, col - 1]), int(carrier[row - 1, col])
        right, down = int(carrier[row, col + 1]), int(carrier[row + 1, col])
        cycle = (
            abs(left - up) + abs(up - right)
            + abs(right - down) + abs(down - left)
        ) / 4
        samples_at_center = [
            int(carrier[row + dr, col + dc])
            for dr, dc in offsets
            if 0 <= row + dr < carrier.shape[0]
            and 0 <= col + dc < carrier.shape[1]
        ]
        expected_scores.append(
            cycle + 0.5 * float(np.std(np.asarray(samples_at_center, dtype=np.float64)))
        )
    assert np.allclose(actual_scores, expected_scores)


def test_enc_order_is_identical_before_and_after_marking():
    rows, cols = np.indices((128, 128))
    carrier = (30000 + 4 * cols + 3 * rows).astype(np.uint16)
    payload = np.random.default_rng(42).integers(0, 2, size=1_000, dtype=np.uint8)
    coordinates = embeddable_coordinates(carrier.shape, parity=0)
    cover_order = enc_order(carrier, coordinates)

    marked, metadata = embed_uint16(carrier, payload, method="enc")
    marked_order = enc_order(marked, coordinates)
    restored, extracted, decoded = extract_uint16(marked)

    assert np.array_equal(cover_order, marked_order)
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
    assert metadata.method == decoded.method == "enc"
    assert metadata.ordering_mode == decoded.ordering_mode == "enc"


def test_enc_gt_roundtrip_and_threshold_header_fields():
    rows, cols = np.indices((192, 192))
    carrier = (30000 + 4 * cols + 3 * rows).astype(np.uint16)
    payload = np.random.default_rng(20261210).integers(
        0, 2, size=2_000, dtype=np.uint8
    )
    coordinates = embeddable_coordinates(carrier.shape, parity=0)
    cover_order = enc_order(carrier, coordinates)
    marked, metadata = embed_uint16(carrier, payload, method="enc_gt")
    assert np.array_equal(cover_order, enc_order(marked, coordinates))
    restored, extracted, decoded = extract_uint16(marked)

    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
    assert decoded.method == "enc_gt"
    assert decoded.threshold_negative == metadata.threshold_negative
    assert decoded.threshold_positive == metadata.threshold_positive

    bits = _extended_header_bits("enc_gt", -5, 6)
    assert len(bits) == 82
    assert int("".join(map(str, bits[64:66])), 2) == 2
    assert int("".join(map(str, bits[66:74])), 2) == 5
    assert int("".join(map(str, bits[74:82])), 2) == 6


def test_enc_gt_widens_thresholds_and_stores_minus5_plus6():
    rows, cols = np.indices((128, 128))
    carrier = np.full((128, 128), 32768, dtype=np.uint16)
    selected = ((rows + cols) & 1) == 0
    errors = np.where(((rows + cols) // 2) & 1, -5, 6)
    carrier[selected] = (32768 + errors[selected]).astype(np.uint16)
    payload = np.random.default_rng(99).integers(0, 2, size=6_000, dtype=np.uint8)

    marked, metadata = embed_uint16(carrier, payload, method="enc_gt")
    restored, extracted, decoded = extract_uint16(marked)

    assert metadata.threshold_negative == decoded.threshold_negative == -5
    assert metadata.threshold_positive == decoded.threshold_positive == 6
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)


def test_enc_gt_stops_at_last_sequence_carrier_and_cost_uses_same_prefix():
    carrier = np.full((128, 128), 30000, dtype=np.uint16)
    coordinates = embeddable_coordinates(carrier.shape, parity=0)
    carrier[tuple(coordinates[4])] = 31000
    carrier[tuple(coordinates[4000])] = 29000
    payload = np.random.default_rng(2026).integers(0, 2, size=1_000, dtype=np.uint8)

    marked, metadata = embed_uint16(carrier, payload, method="enc_gt")
    restored, extracted, decoded = extract_uint16(marked)

    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
    assert decoded.method == "enc_gt"

    order = enc_order(carrier, coordinates)
    ordered_coordinates = coordinates[order]
    inverse_order = np.empty(order.size, dtype=np.int64)
    inverse_order[order] = np.arange(order.size, dtype=np.int64)
    header_order_indices = inverse_order[
        np.arange(order.size - metadata.header_size, order.size)
    ]
    header_mask = np.zeros(order.size, dtype=bool)
    header_mask[header_order_indices] = True
    embedding_indices = np.flatnonzero(~header_mask)
    data_coordinates = ordered_coordinates[embedding_indices]
    prediction = predict_four_orthogonal(carrier)
    data_rows, data_cols = data_coordinates.T
    errors = (
        carrier[data_rows, data_cols].astype(np.int64)
        - prediction[data_rows, data_cols].astype(np.int64)
    )
    center = (
        (errors >= metadata.threshold_negative)
        & (errors <= metadata.threshold_positive)
    )
    selected = np.flatnonzero((metadata.location_map == 0) & center)[
        :metadata.header_size + payload.size
    ]
    assert selected.size == metadata.header_size + payload.size
    stop_index = int(selected[-1])

    suffix_rows, suffix_cols = data_coordinates[stop_index + 1:].T
    assert np.array_equal(
        marked[suffix_rows, suffix_cols],
        carrier[suffix_rows, suffix_cols],
    )
    # the suffix must contain pixels that would have been shifted
    suffix_errors = errors[stop_index + 1:]
    assert np.any(
    (suffix_errors > metadata.threshold_positive)
    | (suffix_errors < metadata.threshold_negative)
)

# last modified data pixel (header positions excluded) is not past the stop
    data_changed = (
    marked[data_coordinates[:, 0], data_coordinates[:, 1]]
    != carrier[data_coordinates[:, 0], data_coordinates[:, 1]]
)
    assert int(np.flatnonzero(data_changed)[-1]) <= stop_index
    changed_count = int(np.count_nonzero(marked != carrier))
    changed_in_enc_order = (
        marked[ordered_coordinates[:, 0], ordered_coordinates[:, 1]]
        != carrier[ordered_coordinates[:, 0], ordered_coordinates[:, 1]]
    )
    last_modified_index = int(np.flatnonzero(changed_in_enc_order)[-1])
    assert changed_count <= last_modified_index + 1

    boundary_map = np.zeros(order.size, dtype=np.uint8)
    boundary_map[embedding_indices] = metadata.location_map
    stop_order_index = int(embedding_indices[stop_index])
    actual_cost = _threshold_cost(
        errors=np.asarray(
            carrier[ordered_coordinates[:, 0], ordered_coordinates[:, 1]],
            dtype=np.int64,
        )
        - prediction[ordered_coordinates[:, 0], ordered_coordinates[:, 1]].astype(
            np.int64
        ),
        boundary_map=boundary_map,
        embedding_indices=embedding_indices,
        last_index=stop_order_index,
        threshold_negative=metadata.threshold_negative,
        threshold_positive=metadata.threshold_positive,
    )
    prefix_size = stop_index + 1
    prefix_errors = errors[:prefix_size][metadata.location_map[:prefix_size] == 0]
    negative, positive = metadata.threshold_negative, metadata.threshold_positive
    expected_costs = np.where(
        prefix_errors > positive,
        (positive + 1) ** 2,
        np.where(
            prefix_errors < negative,
            negative**2,
            prefix_errors.astype(np.float64) ** 2
            + prefix_errors.astype(np.float64)
            + 0.5,
        ),
    )
    assert actual_cost == pytest.approx(float(np.sum(expected_costs)))


@pytest.mark.parametrize("method", ["enc", "enc_gt"])
def test_ordered_methods_report_insufficient_capacity(method: Literal['enc'] | Literal['enc_gt']):
    carrier = np.full((2, 2), 32768, dtype=np.uint16)
    payload = np.ones(1, dtype=np.uint8)
    with pytest.raises(HdrCapacityError, match="No embeddable pixels"):
        embed_uint16(carrier, payload, method=method)


def test_enc_location_map_uses_enc_order_for_niagara_falls_b():
    exr_path = Path(__file__).resolve().parents[2] / "datasets" / "hdr" / "NiagaraFalls.exr"
    exr = OpenEXR.File(str(exr_path), separate_channels=True)
    channel = exr.channels()["B"]
    carrier = half_to_mapped_uint16(channel.pixels)
    coordinates = embeddable_coordinates(carrier.shape, parity=0)
    order = enc_order(carrier, coordinates)
    prediction = predict_four_orthogonal(carrier)
    rows, cols = coordinates.T
    values = carrier[rows, cols].astype(np.int64)
    predictions = prediction[rows, cols].astype(np.int64)
    errors = values - predictions
    expanded_zero = predictions + 2 * errors
    expanded_one = expanded_zero + 1
    underflow = (expanded_zero < 0) | (expanded_one < 0)
    overflow = (expanded_zero > 65535) | (expanded_one > 65535)
    assert np.any(underflow)
    assert np.any(overflow)

    payload = np.random.default_rng(11).integers(0, 2, size=1_000, dtype=np.uint8)
    marked, metadata = embed_uint16(carrier, payload, method="enc")
    restored, extracted, _ = extract_uint16(marked)
    assert metadata.underflow_count == int(np.count_nonzero(underflow))
    assert metadata.overflow_count == int(np.count_nonzero(overflow))
    inverse_order = np.empty(order.size, dtype=np.int64)
    inverse_order[order] = np.arange(order.size, dtype=np.int64)
    header_order_indices = inverse_order[
        np.arange(order.size - metadata.header_size, order.size)
    ]
    embedding_order_mask = np.ones(order.size, dtype=bool)
    embedding_order_mask[header_order_indices] = False
    ordered_boundary = (underflow | overflow)[order][embedding_order_mask]
    assert np.all(metadata.location_map[ordered_boundary] == 1)
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
def test_enc_gt_rejects_payload_larger_than_capacity():
    carrier = np.full((64, 64), 30000, dtype=np.uint16)
    payload = np.ones(10_000, dtype=np.uint8)
    with pytest.raises(HdrCapacityError):
        embed_uint16(carrier, payload, method="enc_gt")
BAR_HARBOR = Path(__file__).resolve().parents[2] / "datasets" / "hdr" / "BarHarborPresunrise.exr"


@pytest.mark.skipif(not BAR_HARBOR.exists(), reason="dataset not present")
@pytest.mark.parametrize("method", ["enc", "enc_gt"])
def test_ordered_header_size_settles_on_bar_harbor_b(method):
    exr = OpenEXR.File(str(BAR_HARBOR), separate_channels=True)
    carrier = half_to_mapped_uint16(exr.channels()["B"].pixels)
    payload = np.random.default_rng(7).integers(0, 2, size=10_000, dtype=np.uint8)
    marked, metadata = embed_uint16(carrier, payload, method=method)
    restored, extracted, _ = extract_uint16(marked)
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)