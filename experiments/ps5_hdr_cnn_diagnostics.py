"""Crop-only HDR CNN diagnostics; intentionally does not run full channels."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import cv2
import numpy as np

from src.hdr.integer_predictor import predict_four_orthogonal
from src.ps5.hdr_cnn import (
    ROOT,
    _read_half_channel,
    predict_hdr_numba_raw,
)
from src.ps5.int_cnn_numba import predict_numba_tiled


CROP_SIZE = 1024
PARITY = 0
THRESHOLDS = (64, 128, 256, 512)
LENA_PATH = ROOT / "standard_test_images" / "Lena.bmp"
OUT_PATH = ROOT / "reports" / "ps5" / "hdr_cnn_diagnostics.csv"
FIELDS = (
    "kind",
    "image",
    "channel",
    "crop_position",
    "parity",
    "sample_count",
    "four_signed_mean",
    "four_signed_median",
    "four_signed_p10",
    "four_signed_p90",
    "cnn_signed_mean",
    "cnn_signed_median",
    "cnn_signed_p10",
    "cnn_signed_p90",
    "bias_calibration_rows",
    "bias_calibration_median_signed",
    "bias_integer_applied",
    "bias_eval_rows",
    "bias_eval_sample_count",
    "bias_cnn_mae",
    "bias_cnn_median_abs_error",
    "bias_cnn_p90_abs_error",
    "bias_fraction_beats_four",
    "hybrid_mae_t64",
    "hybrid_mae_t128",
    "hybrid_mae_t256",
    "hybrid_mae_t512",
    "adapter_max_abs_difference",
    "adapter_mean_abs_difference",
    "elapsed_seconds",
)


def parity_mask(shape: tuple[int, int], parity: int, *, min_row: int = 1) -> np.ndarray:
    height, width = shape
    rows = np.arange(height)[:, None]
    cols = np.arange(width)[None, :]
    mask = ((rows + cols) & 1) == parity
    mask[:min_row, :] = False
    mask[max(height - 1, 0):, :] = False
    mask[:, :1] = False
    mask[:, max(width - 1, 0):] = False
    return mask


def signed_error_stats(prediction: np.ndarray, actual: np.ndarray, mask: np.ndarray) -> dict:
    errors = prediction.astype(np.int64)[mask] - actual.astype(np.int64)[mask]
    return {
        "count": int(errors.size),
        "mean": float(np.mean(errors, dtype=np.float64)),
        "median": float(np.median(errors)),
        "p10": float(np.percentile(errors, 10)),
        "p90": float(np.percentile(errors, 90)),
    }


def _integer_median_round_half_away(values: np.ndarray) -> int:
    median = float(np.median(values))
    magnitude = int(np.floor(abs(median) + 0.5))
    return magnitude if median >= 0 else -magnitude


def diagnose_crop(
    carrier: np.ndarray,
    *,
    image_name: str,
    crop_position: str,
) -> dict:
    started = time.perf_counter()
    cnn_prediction = predict_hdr_numba_raw(carrier, PARITY)
    elapsed = time.perf_counter() - started
    four_prediction = predict_four_orthogonal(carrier)
    all_pixels = parity_mask(carrier.shape, PARITY)
    actual = carrier.astype(np.int64)
    cnn_errors = cnn_prediction.astype(np.int64) - actual
    four_errors = four_prediction.astype(np.int64) - actual
    four_stats = signed_error_stats(four_prediction, carrier, all_pixels)
    cnn_stats = signed_error_stats(cnn_prediction, carrier, all_pixels)

    calibration = all_pixels.copy()
    calibration[256:, :] = False
    bias_calibration_errors = cnn_errors[calibration]
    median_signed_calibration = float(np.median(bias_calibration_errors))
    bias = _integer_median_round_half_away(bias_calibration_errors)

    bias_eval = parity_mask(carrier.shape, PARITY, min_row=256)
    corrected = np.clip(cnn_prediction.astype(np.int64) - bias, 0, 65535)
    corrected_error = np.abs(corrected[bias_eval] - actual[bias_eval])
    four_eval_error = np.abs(four_errors[bias_eval])

    disagreement = np.abs(cnn_prediction.astype(np.int64) - four_prediction.astype(np.int64))
    hybrid_mae: dict[int, float] = {}
    for threshold in THRESHOLDS:
        hybrid = np.where(disagreement >= threshold, cnn_prediction, four_prediction)
        hybrid_error = np.abs(hybrid.astype(np.int64)[all_pixels] - actual[all_pixels])
        hybrid_mae[threshold] = float(np.mean(hybrid_error, dtype=np.float64))

    return {
        "kind": "crop",
        "image": image_name,
        "channel": "R",
        "crop_position": crop_position,
        "parity": PARITY,
        "sample_count": four_stats["count"],
        "four_signed": four_stats,
        "cnn_signed": cnn_stats,
        "bias_calibration_rows": "0:256",
        "bias_calibration_median_signed": median_signed_calibration,
        "bias_integer_applied": bias,
        "bias_eval_rows": "256:1024",
        "bias_eval_sample_count": int(np.count_nonzero(bias_eval)),
        "bias_cnn_mae": float(np.mean(corrected_error, dtype=np.float64)),
        "bias_cnn_median_abs_error": float(np.median(corrected_error)),
        "bias_cnn_p90_abs_error": float(np.percentile(corrected_error, 90)),
        "bias_fraction_beats_four": float(np.mean(corrected_error < four_eval_error)),
        "hybrid_mae": hybrid_mae,
        "elapsed_seconds": elapsed,
    }


def diagnose_lena() -> dict:
    image = cv2.imread(str(LENA_PATH), cv2.IMREAD_GRAYSCALE)
    if image is None or image.ndim != 2:
        raise FileNotFoundError(f"Could not read grayscale Lena image: {LENA_PATH}")
    carrier = image.astype(np.uint16) * np.uint16(257)
    hdr_prediction = predict_hdr_numba_raw(carrier, PARITY)
    eight_bit_prediction = predict_numba_tiled(image, PARITY)
    mask = parity_mask(image.shape, PARITY)
    differences = np.abs(
        hdr_prediction.astype(np.int64)[mask]
        - eight_bit_prediction.astype(np.int64)[mask] * 257
    )
    return {
        "kind": "lena_adapter_sanity",
        "image": "Lena",
        "channel": "gray",
        "crop_position": "full-image",
        "parity": PARITY,
        "sample_count": int(differences.size),
        "adapter_max_abs_difference": int(differences.max()),
        "adapter_mean_abs_difference": float(np.mean(differences, dtype=np.float64)),
    }


def _csv_row(record: dict) -> dict:
    row = {field: "" for field in FIELDS}
    for key in ("kind", "image", "channel", "crop_position", "parity", "sample_count"):
        row[key] = record.get(key, "")
    if record["kind"] == "crop":
        for prefix in ("four_signed", "cnn_signed"):
            stats = record[prefix]
            row.update({
                f"{prefix}_mean": stats["mean"],
                f"{prefix}_median": stats["median"],
                f"{prefix}_p10": stats["p10"],
                f"{prefix}_p90": stats["p90"],
            })
        for key in (
            "bias_calibration_rows",
            "bias_calibration_median_signed",
            "bias_integer_applied",
            "bias_eval_rows",
            "bias_eval_sample_count",
            "bias_cnn_mae",
            "bias_cnn_median_abs_error",
            "bias_cnn_p90_abs_error",
            "bias_fraction_beats_four",
            "elapsed_seconds",
        ):
            row[key] = record[key]
        for threshold, value in record["hybrid_mae"].items():
            row[f"hybrid_mae_t{threshold}"] = value
    else:
        row["adapter_max_abs_difference"] = record["adapter_max_abs_difference"]
        row["adapter_mean_abs_difference"] = record["adapter_mean_abs_difference"]
    return row


def _append_record(output_path: Path, record: dict) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not output_path.exists() or output_path.stat().st_size == 0
    with output_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(_csv_row(record))
        handle.flush()


def run(output_path: Path = OUT_PATH) -> None:
    specifications = (
        ("PeckLake", "top-left", 0, 0),
        ("PeckLake", "center", None, None),
        ("NiagaraFalls", "center", None, None),
    )
    for image_name, area, row, col in specifications:
        print(f"Starting {image_name} R {area} crop", flush=True)
        full_carrier = _read_half_channel(ROOT / "datasets" / "hdr" / f"{image_name}.exr", "R")
        if row is None:
            row = (full_carrier.shape[0] - CROP_SIZE) // 2
            col = (full_carrier.shape[1] - CROP_SIZE) // 2
        if row < 0 or col < 0 or row + CROP_SIZE > full_carrier.shape[0] or col + CROP_SIZE > full_carrier.shape[1]:
            raise ValueError(f"{image_name} is too small for 1024x1024 crop at ({row},{col})")
        carrier = full_carrier[row:row + CROP_SIZE, col:col + CROP_SIZE]
        record = diagnose_crop(
            carrier,
            image_name=image_name,
            crop_position=f"row={row},col={col},size=1024",
        )
        _append_record(output_path, record)
        print(json.dumps(record, separators=(",", ":")), flush=True)

    print("Starting Lena adapter sanity check", flush=True)
    lena_record = diagnose_lena()
    _append_record(output_path, lena_record)
    print(json.dumps(lena_record, separators=(",", ":")), flush=True)
    print(f"Diagnostics saved to {output_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()
    run(args.out)


if __name__ == "__main__":
    main()
