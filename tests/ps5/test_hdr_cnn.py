import numpy as np

from src.ps5.hdr_cnn import (
    HDR_CNN_BIAS,
    _parity_values,
    forward_hdr_q12_numba,
    make_hdr_input_q12,
    predict_hdr_numba,
    predict_hdr_numba_raw,
    q12_to_uint16_numba,
    q12_to_uint16_numpy,
    uint16_to_q12,
)
from experiments.ps5_hdr_cnn_diagnostics import (
    _integer_median_round_half_away,
    parity_mask,
    signed_error_stats,
)


def test_uint16_maps_directly_to_q12_without_uint8_rounding():
    carrier = np.array([[0, 1, 128, 257, 32768, 65535]], dtype=np.uint16)
    expected = (carrier.astype(np.int64) * 4096 + 128) // 257
    actual = uint16_to_q12(carrier)
    assert actual.dtype == np.int64
    np.testing.assert_array_equal(actual, expected)
    assert actual[0, 2] != ((int(carrier[0, 2]) + 128) // 257) * 4096


def test_input_depends_only_on_opposite_parity_values():
    carrier = np.arange(64, dtype=np.uint16).reshape(8, 8)
    rows, cols = np.indices(carrier.shape)
    for pass_number in (0, 1):
        changed = carrier.copy()
        target_parity = ((rows + cols) & 1) == pass_number
        changed[target_parity] = 65535 - changed[target_parity]
        assert np.array_equal(
            make_hdr_input_q12(carrier, pass_number),
            make_hdr_input_q12(changed, pass_number),
        )


def test_numpy_and_numba_output_mapping_clips_negative_q12():
    q12 = np.array([[-100_000, -16, -1, 0, 8, 4096, 1_044_480, 2_000_000]], dtype=np.int64)
    expected = np.array([[0, 0, 0, 0, 1, 257, 65535, 65535]], dtype=np.uint16)
    np.testing.assert_array_equal(q12_to_uint16_numpy(q12), expected)
    np.testing.assert_array_equal(q12_to_uint16_numba(q12), expected)


def test_fixed_bias_is_subtracted_before_final_uint16_clipping():
    q12 = np.array([[1_045_517, 1_044_480, 4096]], dtype=np.int64)
    expected_raw = np.array([[65535, 65535, 257]], dtype=np.uint16)
    expected_corrected = np.array([[65505, 65440, 162]], dtype=np.uint16)
    assert HDR_CNN_BIAS == 95
    np.testing.assert_array_equal(q12_to_uint16_numpy(q12), expected_raw)
    np.testing.assert_array_equal(q12_to_uint16_numba(q12), expected_raw)
    np.testing.assert_array_equal(
        q12_to_uint16_numpy(q12, HDR_CNN_BIAS),
        expected_corrected,
    )
    np.testing.assert_array_equal(
        q12_to_uint16_numba(q12, HDR_CNN_BIAS),
        expected_corrected,
    )


def test_hdr_predictor_keeps_raw_and_fixed_bias_outputs():
    carrier = np.random.default_rng(7).integers(0, 65536, (64, 64), dtype=np.uint16)
    q12 = forward_hdr_q12_numba(carrier, 0)
    raw = predict_hdr_numba_raw(carrier)
    corrected = predict_hdr_numba(carrier)
    expected_raw = np.zeros(carrier.shape, dtype=np.uint16)
    expected_corrected = np.zeros(carrier.shape, dtype=np.uint16)
    expected_raw[1:-1, 1:-1] = q12_to_uint16_numba(q12)
    expected_corrected[1:-1, 1:-1] = q12_to_uint16_numba(q12, HDR_CNN_BIAS)
    np.testing.assert_array_equal(raw, expected_raw)
    np.testing.assert_array_equal(corrected, expected_corrected)


def test_parity_value_selection_covers_only_requested_interior_parity():
    values = np.arange(25, dtype=np.uint16).reshape(5, 5)
    parity0 = _parity_values(values, 0)
    parity1 = _parity_values(values, 1)
    assert parity0.size + parity1.size == 9
    assert np.all((parity0 % 2) == 0)
    assert np.all((parity1 % 2) == 1)


def test_signed_error_statistics_and_integer_median_bias():
    actual = np.array([[10, 10], [10, 10]], dtype=np.uint16)
    prediction = np.array([[8, 11], [13, 9]], dtype=np.uint16)
    mask = np.ones(actual.shape, dtype=bool)
    stats = signed_error_stats(prediction, actual, mask)
    assert stats["count"] == 4
    assert np.isclose(stats["mean"], 0.25)
    assert np.isclose(stats["median"], 0.0)
    assert np.isclose(stats["p10"], -1.7)
    assert np.isclose(stats["p90"], 2.4)
    assert _integer_median_round_half_away(np.array([-2, -1])) == -2
    assert _integer_median_round_half_away(np.array([1, 2])) == 2
    selected = parity_mask((4, 4), 0)
    assert not selected[0].any() and not selected[-1].any()
    assert not selected[:, 0].any() and not selected[:, -1].any()


def test_tiled_unrounded_hdr_output_matches_untiled_on_synthetic_image():
    carrier = np.random.default_rng(42).integers(0, 65536, (512, 512), dtype=np.uint16)
    source = make_hdr_input_q12(carrier, 0)
    from src.ps5.int_cnn_numba import _forward_source, _parameter_tuples
    from src.ps5.int_cnn_numpy import load_integer_weights

    weights = load_integer_weights()
    parameter_weights, biases = _parameter_tuples(weights)
    untiled_source_output = _forward_source(source, parameter_weights, biases)
    tiled_output = forward_hdr_q12_numba(carrier, 0, weights)
    np.testing.assert_array_equal(tiled_output, untiled_source_output)
