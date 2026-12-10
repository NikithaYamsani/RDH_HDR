import numpy as np
import pytest

from src.hdr.metrics import hdr_distortion_metrics


def test_hdr_metrics_identical_arrays():
    bits = np.array([0x3C00, 0x4000, 0x0000, 0x8000, 0x7C00, 0x7E01], dtype=np.uint16)
    original = bits.view(np.float16)
    carrier = np.arange(bits.size, dtype=np.uint16)
    metrics = hdr_distortion_metrics(carrier, carrier.copy(), original, original.copy())
    assert metrics["carrier_psnr_db"] == float("inf")
    assert metrics["log2_psnr_db"] == float("inf")
    assert metrics["changed_pixel_count"] == 0
    assert metrics["log2_skipped_count"] == 4


def test_hdr_metrics_changed_values_and_relative_errors():
    original = np.array([1.0, 2.0, 0.0, -1.0, np.inf, np.nan], dtype=np.float16)
    marked = original.copy()
    marked[0] = np.float16(2.0)
    marked[1] = np.float16(2.0)
    marked[3] = np.float16(-2.0)
    original_carrier = np.zeros(original.shape, dtype=np.uint16)
    marked_carrier = np.ones(original.shape, dtype=np.uint16)
    metrics = hdr_distortion_metrics(original_carrier, marked_carrier, original, marked)
    expected_carrier_psnr = 10 * np.log10(65535.0 ** 2)
    assert metrics["carrier_psnr_db"] == pytest.approx(expected_carrier_psnr)
    assert metrics["log2_valid_count"] == 2
    assert metrics["log2_skipped_count"] == 4
    assert metrics["mean_relative_error"] == pytest.approx(0.5)
    assert metrics["max_relative_error"] == pytest.approx(1.0)
    assert metrics["changed_pixel_count"] == 2
    assert metrics["relative_error_skipped_count"] == 2


def test_hdr_metrics_validate_input_types_and_shape():
    half = np.ones((2, 2), dtype=np.float16)
    carrier = np.zeros((2, 2), dtype=np.uint16)
    with pytest.raises(ValueError):
        hdr_distortion_metrics(carrier.astype(np.int32), carrier, half, half)
    with pytest.raises(ValueError):
        hdr_distortion_metrics(carrier, carrier[:1], half, half)
