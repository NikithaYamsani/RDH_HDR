import numpy as np
import pytest

from src.hdr.integer_predictor import (
    embeddable_coordinates,
    predict_four_orthogonal,
)
from src.hdr.predictor import confidence_scores_uint16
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

    assert scores.dtype == np.int64
    assert scores.shape == (coordinates.shape[0],)
    np.testing.assert_array_equal(scores, expected)
    np.testing.assert_array_equal(repeated, scores)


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
