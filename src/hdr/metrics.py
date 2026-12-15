from __future__ import annotations

import numpy as np


PU21_BG_PARAMETERS = (
    0.353487901,
    0.3734658629,
    8.277049286e-05,
    0.9062562627,
    0.09150303166,
    0.9099517204,
    596.3148142,
)
PU21_MIN_LUMINANCE_CD_M2 = 0.005
PU21_MAX_LUMINANCE_CD_M2 = 10000.0
PU21_DEFAULT_PEAK_LUMINANCE_CD_M2 = 1000.0


def pu21_bg_encode(luminance_cd_m2: np.ndarray | float) -> np.ndarray:
    """Encode absolute luminance using the PU21 banding_glare parameters."""
    # Parameters and equation: https://github.com/gfxdisp/pu21,
    # pu21_encoder.m; R. Mantiuk and M. Azimi, PU21, PCS 2021.
    p1, p2, p3, p4, p5, p6, p7 = PU21_BG_PARAMETERS
    luminance = np.asarray(luminance_cd_m2, dtype=np.float64)
    powered = np.power(luminance, p4)
    encoded = p7 * (
        np.power((p1 + p2 * powered) / (1.0 + p3 * powered), p5) - p6
    )
    return np.maximum(encoded, 0.0)


def pu_psnr_metrics(
    original_values: np.ndarray,
    marked_values: np.ndarray,
    peak_luminance_cd_m2: float = PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
) -> dict[str, float | int]:
    if original_values.shape != marked_values.shape:
        raise ValueError("Original and marked arrays must have matching shapes")
    if not np.isfinite(peak_luminance_cd_m2) or peak_luminance_cd_m2 <= 0:
        raise ValueError("Peak luminance must be a finite positive value")

    original = np.asarray(original_values, dtype=np.float64)
    marked = np.asarray(marked_values, dtype=np.float64)
    percentile_samples = original[np.isfinite(original) & (original > 0)]
    if percentile_samples.size == 0:
        raise ValueError("PU-PSNR requires finite positive original luminance samples")
    reference_percentile = float(np.percentile(percentile_samples, 99.9))
    if reference_percentile <= 0:
        raise ValueError("PU-PSNR reference 99.9th percentile must be positive")

    scale = peak_luminance_cd_m2 / reference_percentile
    original_luminance = original * scale
    marked_luminance = marked * scale
    valid_pairs = ~np.isnan(original_luminance) & ~np.isnan(marked_luminance)
    excluded_nan_count = int(original.size - np.count_nonzero(valid_pairs))
    valid_pair_count = int(np.count_nonzero(valid_pairs))

    if valid_pair_count == 0:
        low_fraction = float("nan")
        high_fraction = float("nan")
        psnr = float("nan")
    else:
        original_valid = original_luminance[valid_pairs]
        marked_valid = marked_luminance[valid_pairs]
        # Clamp fractions count original and marked luminance samples over
        # the two arrays, excluding any pixel pair containing NaN.
        low_count = int(np.count_nonzero(original_valid < PU21_MIN_LUMINANCE_CD_M2))
        low_count += int(np.count_nonzero(marked_valid < PU21_MIN_LUMINANCE_CD_M2))
        high_count = int(np.count_nonzero(original_valid > PU21_MAX_LUMINANCE_CD_M2))
        high_count += int(np.count_nonzero(marked_valid > PU21_MAX_LUMINANCE_CD_M2))
        sample_count = 2 * valid_pair_count
        low_fraction = low_count / sample_count
        high_fraction = high_count / sample_count

        original_encoded = pu21_bg_encode(
            np.clip(
                original_valid,
                PU21_MIN_LUMINANCE_CD_M2,
                PU21_MAX_LUMINANCE_CD_M2,
            )
        )
        marked_encoded = pu21_bg_encode(
            np.clip(
                marked_valid,
                PU21_MIN_LUMINANCE_CD_M2,
                PU21_MAX_LUMINANCE_CD_M2,
            )
        )
        difference = marked_encoded - original_encoded
        mse = float(np.mean(difference * difference, dtype=np.float64))
        # Use the encoding at the reference encoder's 10000 cd/m^2 maximum
        # as the fixed PSNR peak so channels share the same encoded range.
        pu_psnr_peak = float(pu21_bg_encode(PU21_MAX_LUMINANCE_CD_M2))
        if mse == 0:
            psnr = float("inf")
        else:
            psnr = float(10.0 * np.log10((pu_psnr_peak * pu_psnr_peak) / mse))

    return {
        "pu_psnr_db": psnr,
        "pu_peak_luminance_cd_m2": float(peak_luminance_cd_m2),
        "pu_clamped_low_frac": float(low_fraction),
        "pu_clamped_high_frac": float(high_fraction),
        "pu_excluded_nan_count": excluded_nan_count,
    }


def _psnr(values: np.ndarray, reference: np.ndarray, peak: float) -> float:
    if values.size == 0:
        return float("nan")
    difference = values.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(difference * difference))
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((peak * peak) / mse))


def hdr_distortion_metrics(
    original_carrier: np.ndarray,
    marked_carrier: np.ndarray,
    original_half: np.ndarray,
    marked_half: np.ndarray,
    pu_peak_luminance_cd_m2: float = PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
) -> dict[str, float | int]:
    if original_carrier.dtype != np.uint16 or marked_carrier.dtype != np.uint16:
        raise ValueError("Carrier arrays must use uint16")
    if original_half.dtype != np.float16 or marked_half.dtype != np.float16:
        raise ValueError("HALF arrays must use float16")
    if not (
        original_carrier.shape == marked_carrier.shape == original_half.shape == marked_half.shape
    ):
        raise ValueError("All input arrays must have matching shapes")

    original_bits = original_half.view(np.uint16)
    marked_bits = marked_half.view(np.uint16)
    carrier_psnr = _psnr(marked_carrier, original_carrier, 65535.0)

    original_values = original_half.astype(np.float64)
    marked_values = marked_half.astype(np.float64)
    valid_log = (
        np.isfinite(original_values)
        & np.isfinite(marked_values)
        & (original_values > 0)
        & (marked_values > 0)
    )
    skipped_log = int(original_values.size - np.count_nonzero(valid_log))
    if np.any(valid_log):
        original_log = np.log2(original_values[valid_log])
        marked_log = np.log2(marked_values[valid_log])
        peak_log = float(np.max(original_log) - np.min(original_log))
        mse_log = float(np.mean((marked_log - original_log) ** 2))
        if mse_log == 0:
            log_psnr = float("inf")
        elif peak_log == 0:
            log_psnr = float("-inf")
        else:
            log_psnr = float(10.0 * np.log10((peak_log * peak_log) / mse_log))
    else:
        log_psnr = float("nan")

    valid_relative = np.isfinite(original_values) & np.isfinite(marked_values)
    skipped_relative = int(original_values.size - np.count_nonzero(valid_relative))
    if np.any(valid_relative):
        relative = np.abs(marked_values[valid_relative] - original_values[valid_relative]) / np.maximum(
            np.abs(original_values[valid_relative]), 1e-6
        )
        mean_relative = float(np.mean(relative))
        max_relative = float(np.max(relative))
    else:
        mean_relative = float("nan")
        max_relative = float("nan")

    return {
        "carrier_psnr_db": carrier_psnr,
        "log2_psnr_db": log_psnr,
        "log2_valid_count": int(np.count_nonzero(valid_log)),
        "log2_skipped_count": skipped_log,
        "mean_relative_error": mean_relative,
        "max_relative_error": max_relative,
        "relative_error_valid_count": int(np.count_nonzero(valid_relative)),
        "relative_error_skipped_count": skipped_relative,
        "changed_pixel_count": int(np.count_nonzero(original_bits != marked_bits)),
        **pu_psnr_metrics(
            original_values,
            marked_values,
            peak_luminance_cd_m2=pu_peak_luminance_cd_m2,
        ),
    }
