from __future__ import annotations

import numpy as np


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
    }
