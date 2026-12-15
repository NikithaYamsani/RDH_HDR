import numpy as np
import pytest

from src.hdr.metrics import (
    PU21_BG_PARAMETERS,
    PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
    hdr_distortion_metrics,
    pu21_bg_encode,
    pu_psnr_metrics,
)


def test_hdr_metrics_identical_arrays():
    bits = np.array([0x3C00, 0x4000, 0x0000, 0x8000, 0x7C00, 0x7E01], dtype=np.uint16)
    original = bits.view(np.float16)
    carrier = np.arange(bits.size, dtype=np.uint16)
    metrics = hdr_distortion_metrics(carrier, carrier.copy(), original, original.copy())
    assert metrics["carrier_psnr_db"] == float("inf")
    assert metrics["log2_psnr_db"] == float("inf")
    assert metrics["changed_pixel_count"] == 0
    assert metrics["log2_skipped_count"] == 4
    assert metrics["pu_psnr_db"] == float("inf")
    assert metrics["pu_peak_luminance_cd_m2"] == PU21_DEFAULT_PEAK_LUMINANCE_CD_M2
    assert metrics["pu_excluded_nan_count"] == 1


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


def test_pu21_bg_encoder_matches_independent_reference_values():
    luminance = np.array([0.005, 100.0, 10000.0], dtype=np.float64)
    encoded = pu21_bg_encode(luminance)
    expected = np.array([
        5.470778841618152e-10,
        256.38389731270396,
        595.39392002009497,
    ])
    np.testing.assert_allclose(encoded, expected, rtol=1e-12, atol=3.5e-14)
    assert PU21_BG_PARAMETERS == (
        0.353487901,
        0.3734658629,
        8.277049286e-05,
        0.9062562627,
        0.09150303166,
        0.9099517204,
        596.3148142,
    )


def test_pu_psnr_matches_hand_calculated_case_and_reports_peak():
    metrics = pu_psnr_metrics(
        np.array([1.0, 1.0], dtype=np.float16),
        np.array([1.0, 2.0], dtype=np.float16),
        peak_luminance_cd_m2=1000.0,
    )
    assert metrics["pu_psnr_db"] == pytest.approx(23.929855747797924, abs=1e-10)
    assert metrics["pu_peak_luminance_cd_m2"] == 1000.0
    assert metrics["pu_clamped_low_frac"] == 0.0
    assert metrics["pu_clamped_high_frac"] == 0.0


def test_pu_metrics_report_clamping_and_excluded_nan_samples():
    original = np.array([1.0, 1.0, 1_000_000.0, np.nan], dtype=np.float64)
    marked = np.array([0.0, 1.0, 10_000_000_000.0, np.nan], dtype=np.float64)
    metrics = pu_psnr_metrics(original, marked, peak_luminance_cd_m2=1000.0)
    assert metrics["pu_excluded_nan_count"] == 1
    assert metrics["pu_clamped_low_frac"] == pytest.approx(4 / 6)
    assert metrics["pu_clamped_high_frac"] == pytest.approx(1 / 6)
