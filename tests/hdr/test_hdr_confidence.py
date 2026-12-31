import numpy as np
import pytest

from src.hdr.integer_predictor import (
    embeddable_coordinates,
    predict_four_orthogonal,
)
from src.hdr.predictor import (
    _raw_cnn_mapped_prediction,
    confidence_order_uint16,
    confidence_scores_uint16,
)
from src.ps5.hdr_cnn import make_hdr_input_q12, predict_hdr_numba_raw


@pytest.mark.parametrize("parity", (0, 1))
def test_confidence_scores_match_integer_disagreement_and_repeat(parity):
    carrier = np.random.default_rng(20261230 + parity).integers(
        0,
        65536,
        size=(80, 96),
        dtype=np.uint16,
    )
    coordinates = embeddable_coordinates(carrier.shape, parity)
    rows, cols = coordinates.T
    cnn_prediction = predict_hdr_numba_raw(carrier, pass_number=parity)
    four_prediction = predict_four_orthogonal(carrier)
    expected = np.abs(
        cnn_prediction[rows, cols].astype(np.int64)
        - four_prediction[rows, cols].astype(np.int64)
    )

    scores = confidence_scores_uint16(carrier, parity)
    repeated = confidence_scores_uint16(carrier, parity)
    raw_mapped = _raw_cnn_mapped_prediction(carrier, parity)
    cached_cnn_prediction = np.clip(raw_mapped, 0, 65535).astype(np.uint16)
    cached_scores = confidence_scores_uint16(
        carrier,
        parity,
        _cnn_prediction=cached_cnn_prediction,
    )

    assert scores.dtype == np.int64
    assert scores.shape == (coordinates.shape[0],)
    np.testing.assert_array_equal(cached_cnn_prediction, cnn_prediction)
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(repeated, scores)
    np.testing.assert_array_equal(cached_scores, scores)


@pytest.mark.parametrize("parity", (0, 1))
def test_confidence_scores_ignore_every_active_parity_pixel(parity):
    carrier = np.random.default_rng(4300 + parity).integers(
        0,
        65536,
        size=(80, 96),
        dtype=np.uint16,
    )
    rows, cols = np.indices(carrier.shape)
    active_parity = ((rows + cols) & 1) == parity
    changed = carrier.copy()
    changed[active_parity] ^= np.uint16(0xFFFF)

    assert np.all(changed[active_parity] != carrier[active_parity])
    np.testing.assert_array_equal(
        make_hdr_input_q12(carrier, parity),
        make_hdr_input_q12(changed, parity),
    )
    np.testing.assert_array_equal(
        confidence_scores_uint16(carrier, parity),
        confidence_scores_uint16(changed, parity),
    )
    np.testing.assert_array_equal(
        confidence_order_uint16(carrier, parity),
        confidence_order_uint16(changed, parity),
    )


@pytest.mark.parametrize("parity", (0, 1))
def test_confidence_order_breaks_equal_scores_by_raster_coordinate(
    parity,
    monkeypatch,
):
    import src.hdr.predictor as predictor_module

    carrier = np.zeros((8, 10), dtype=np.uint16)
    coordinates = embeddable_coordinates(carrier.shape, parity)
    scores = np.arange(coordinates.shape[0], dtype=np.int64) % 3
    monkeypatch.setattr(
        predictor_module,
        "confidence_scores_uint16",
        lambda carrier, parity, *, _cnn_prediction=None: scores,
    )

    order = confidence_order_uint16(carrier, parity)
    expected = np.lexsort((coordinates[:, 1], coordinates[:, 0], scores))

    assert order.dtype == np.int64
    np.testing.assert_array_equal(order, expected)
    assert np.array_equal(np.sort(order), np.arange(coordinates.shape[0]))


@pytest.mark.parametrize("method", ("enc", "enc_gt"))
@pytest.mark.parametrize("parity", (0, 1))
def test_confidence_order_roundtrips_exactly(method, parity):
    from src.hdr.hdr_embed import embed_uint16
    from src.hdr.hdr_extract import extract_uint16

    rows, cols = np.indices((256, 256))
    carrier = (30000 + rows + cols).astype(np.uint16)
    payload = np.random.default_rng(20261230 + parity + len(method)).integers(
        0,
        2,
        size=2_000,
        dtype=np.uint8,
    )
    cover_order = confidence_order_uint16(carrier, parity)

    marked, embedded = embed_uint16(
        carrier,
        payload,
        parity=parity,
        method=method,
        predictor="cnn",
        ordering_mode="confidence",
    )
    marked_order = confidence_order_uint16(marked, parity)
    restored, extracted, decoded = extract_uint16(
        marked,
        parity=parity,
        predictor="cnn",
        ordering_mode="confidence",
    )

    np.testing.assert_array_equal(marked_order, cover_order)
    np.testing.assert_array_equal(restored, carrier)
    np.testing.assert_array_equal(extracted, payload)
    assert embedded.ordering_mode == decoded.ordering_mode == "confidence"
