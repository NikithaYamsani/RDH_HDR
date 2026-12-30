"""Re-measure fixed-bias HDR CNN crops and full EXR channels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from src.hdr.integer_predictor import predict_four_orthogonal
from src.ps5.hdr_cnn import (
    HDR_CNN_BIAS,
    ROOT,
    _parity_values,
    _read_half_channel,
    forward_hdr_q12_numba,
    q12_to_uint16_numba,
)
from src.ps5.int_cnn_numba import predict_numba_tiled


PARITY = 0
CROP_SIZE = 1024
THRESHOLDS = (8, 16, 32, 64, 128)
CROP_REPORT = ROOT / "reports" / "ps5" / "hdr_cnn_b95_crops.csv"
FULL_REPORT = ROOT / "reports" / "ps5" / "hdr_cnn_full_b95.csv"
FULL_FIELDS = (
    "image",
    "channel",
    "height",
    "width",
    "parity",
    "cnn_bias_constant",
    "sample_count",
    "four_signed_mean",
    "four_signed_median",
    "cnn_raw_signed_mean",
    "cnn_raw_signed_median",
    "cnn_corrected_signed_mean",
    "cnn_corrected_signed_median",
    "four_mae",
    "cnn_corrected_mae",
    "best_fit_bias_median_raw",
    "best_fit_bias_integer_raw",
    "best_hybrid_mae",
    "best_hybrid_rule",
    "best_hybrid_threshold",
    "seconds_per_channel_pass",
)
CROP_FIELDS = (
    "image",
    "channel",
    "crop_position",
    "height",
    "width",
    "parity",
    "cnn_bias_constant",
    "sample_count",
    "four_signed_mean",
    "four_signed_median",
    "four_signed_p10",
    "four_signed_p90",
    "cnn_corrected_signed_mean",
    "cnn_corrected_signed_median",
    "cnn_corrected_signed_p10",
    "cnn_corrected_signed_p90",
    "four_mae",
    "four_median_abs_error",
    "four_p90_abs_error",
    "cnn_corrected_mae",
    "cnn_corrected_median_abs_error",
    "cnn_corrected_p90_abs_error",
    "fraction_corrected_cnn_better",
    "best_fit_bias_median_raw",
    "hybrid_cnn_when_disagreement_ge_t8",
    "hybrid_cnn_when_disagreement_ge_t16",
    "hybrid_cnn_when_disagreement_ge_t32",
    "hybrid_cnn_when_disagreement_ge_t64",
    "hybrid_cnn_when_disagreement_ge_t128",
    "hybrid_four_when_disagreement_ge_t8",
    "hybrid_four_when_disagreement_ge_t16",
    "hybrid_four_when_disagreement_ge_t32",
    "hybrid_four_when_disagreement_ge_t64",
    "hybrid_four_when_disagreement_ge_t128",
    "best_hybrid_mae",
    "best_hybrid_rule",
    "best_hybrid_threshold",
    "seconds",
)


def _integer_median_round_half_away(values: np.ndarray) -> int:
    median = float(np.median(values))
    rounded = int(np.floor(abs(median) + 0.5))
    return rounded if median >= 0 else -rounded


def _signed_stats(error: np.ndarray) -> tuple[float, float]:
    return (
        float(np.mean(error, dtype=np.float64)),
        float(np.median(error)),
    )


def _absolute_stats(error: np.ndarray) -> tuple[float, float, float]:
    return (
        float(np.mean(error, dtype=np.float64)),
        float(np.median(error)),
        float(np.percentile(error, 90)),
    )


def _channel_measurement(
    carrier: np.ndarray,
    *,
    image_name: str,
    channel_name: str,
    crop_position: str = "",
) -> dict:
    started = time.perf_counter()
    q12 = forward_hdr_q12_numba(carrier, PARITY)
    raw_prediction = np.zeros(carrier.shape, dtype=np.uint16)
    corrected_prediction = np.zeros(carrier.shape, dtype=np.uint16)
    raw_prediction[1:-1, 1:-1] = q12_to_uint16_numba(q12)
    corrected_prediction[1:-1, 1:-1] = q12_to_uint16_numba(q12, HDR_CNN_BIAS)
    seconds = time.perf_counter() - started

    four_prediction = predict_four_orthogonal(carrier)
    actual = _parity_values(carrier, PARITY).astype(np.int64)
    four_values = _parity_values(four_prediction, PARITY).astype(np.int64)
    raw_values = _parity_values(raw_prediction, PARITY).astype(np.int64)
    corrected_values = _parity_values(corrected_prediction, PARITY).astype(np.int64)

    four_signed = four_values - actual
    raw_signed = raw_values - actual
    corrected_signed = corrected_values - actual
    four_absolute = np.abs(four_signed)
    corrected_absolute = np.abs(corrected_signed)
    four_mae, four_median, four_p90 = _absolute_stats(four_absolute)
    corrected_mae, corrected_median, corrected_p90 = _absolute_stats(corrected_absolute)
    disagreement = np.abs(corrected_values - four_values)

    hybrid_results: dict[tuple[str, int], float] = {}
    for threshold in THRESHOLDS:
        cnn_when_large = np.where(disagreement >= threshold, corrected_values, four_values)
        four_when_large = np.where(disagreement >= threshold, four_values, corrected_values)
        hybrid_results[("cnn", threshold)] = float(
            np.mean(np.abs(cnn_when_large - actual), dtype=np.float64)
        )
        hybrid_results[("four", threshold)] = float(
            np.mean(np.abs(four_when_large - actual), dtype=np.float64)
        )
    best_rule, best_threshold = min(hybrid_results, key=hybrid_results.get)
    best_hybrid_mae = hybrid_results[(best_rule, best_threshold)]
    raw_signed_mean, raw_signed_median = _signed_stats(raw_signed)
    four_signed_mean, four_signed_median = _signed_stats(four_signed)
    corrected_signed_mean, corrected_signed_median = _signed_stats(corrected_signed)

    return {
        "image": image_name,
        "channel": channel_name,
        "crop_position": crop_position,
        "height": int(carrier.shape[0]),
        "width": int(carrier.shape[1]),
        "parity": PARITY,
        "cnn_bias_constant": HDR_CNN_BIAS,
        "sample_count": int(actual.size),
        "four_signed_mean": four_signed_mean,
        "four_signed_median": four_signed_median,
        "cnn_raw_signed_mean": raw_signed_mean,
        "cnn_raw_signed_median": raw_signed_median,
        "cnn_corrected_signed_mean": corrected_signed_mean,
        "cnn_corrected_signed_median": corrected_signed_median,
        "cnn_corrected_signed_p10": float(np.percentile(corrected_signed, 10)),
        "cnn_corrected_signed_p90": float(np.percentile(corrected_signed, 90)),
        "four_signed_p10": float(np.percentile(four_signed, 10)),
        "four_signed_p90": float(np.percentile(four_signed, 90)),
        "four_mae": four_mae,
        "four_median_abs_error": four_median,
        "four_p90_abs_error": four_p90,
        "cnn_corrected_mae": corrected_mae,
        "cnn_corrected_median_abs_error": corrected_median,
        "cnn_corrected_p90_abs_error": corrected_p90,
        "fraction_corrected_cnn_better": float(np.mean(corrected_absolute < four_absolute)),
        "best_fit_bias_median_raw": raw_signed_median,
        "best_fit_bias_integer_raw": _integer_median_round_half_away(raw_signed),
        "hybrid_results": hybrid_results,
        "best_hybrid_mae": best_hybrid_mae,
        "best_hybrid_rule": (
            "CNN_when_disagreement_ge_T" if best_rule == "cnn"
            else "four_neighbor_when_disagreement_ge_T"
        ),
        "best_hybrid_threshold": best_threshold,
        "seconds": seconds,
        "seconds_per_channel_pass": seconds,
    }


def _append_row(path: Path, fields: tuple[str, ...], row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow({field: row.get(field, "") for field in fields})
        handle.flush()


def _crop_row(measurement: dict) -> dict:
    row = dict(measurement)
    for direction, key in (
        ("cnn", "hybrid_cnn_when_disagreement_ge_t"),
        ("four", "hybrid_four_when_disagreement_ge_t"),
    ):
        for threshold in THRESHOLDS:
            row[f"{key}{threshold}"] = measurement["hybrid_results"][(direction, threshold)]
    return row


def run_crop_measurements() -> None:
    crop_specs = (
        ("PeckLake", "row=0,col=0", 0, 0),
        ("PeckLake", "row=664,col=1579", 664, 1579),
        ("NiagaraFalls", "row=692,col=1629", 692, 1629),
    )
    for image_name, label, top, left in crop_specs:
        print(f"Starting fixed-B crop {image_name} R {label}", flush=True)
        full_carrier = _read_half_channel(ROOT / "datasets" / "hdr" / f"{image_name}.exr", "R")
        if top + CROP_SIZE > full_carrier.shape[0] or left + CROP_SIZE > full_carrier.shape[1]:
            raise ValueError(f"{image_name} cannot fit the requested crop at {label}")
        crop = full_carrier[top:top + CROP_SIZE, left:left + CROP_SIZE]
        measurement = _channel_measurement(
            crop,
            image_name=image_name,
            channel_name="R",
            crop_position=f"{label},size=1024",
        )
        _append_row(CROP_REPORT, CROP_FIELDS, _crop_row(measurement))
        print(
            f"Finished crop {image_name} R {label}: "
            f"four MAE={measurement['four_mae']:.6f}, "
            f"corrected CNN MAE={measurement['cnn_corrected_mae']:.6f}, "
            f"best hybrid={measurement['best_hybrid_mae']:.6f} "
            f"({measurement['best_hybrid_rule']}, T={measurement['best_hybrid_threshold']}), "
            f"seconds={measurement['seconds']:.3f}",
            flush=True,
        )


def run_lena_check() -> None:
    image_path = ROOT / "standard_test_images" / "Lena.bmp"
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(image_path)
    for pass_number in (0, 1):
        prediction = predict_numba_tiled(image, pass_number)
        actual = image
        predicted_values = _parity_values(prediction, pass_number).astype(np.int64)
        actual_values = _parity_values(actual, pass_number).astype(np.int64)
        signed_mean = float(np.mean(predicted_values - actual_values, dtype=np.float64))
        print(
            f"Lena 8-bit integer CNN pass={pass_number}: "
            f"mean signed error={signed_mean:.9f} (8-bit units)",
            flush=True,
        )


def run_full_channels() -> None:
    for image_name in ("LuxoDoubleChecker", "NiagaraFalls", "PeckLake"):
        image_path = ROOT / "datasets" / "hdr" / f"{image_name}.exr"
        for channel_name in ("R", "G", "B"):
            print(f"Starting full channel {image_name} {channel_name}", flush=True)
            carrier = _read_half_channel(image_path, channel_name)
            measurement = _channel_measurement(
                carrier,
                image_name=image_name,
                channel_name=channel_name,
            )
            _append_row(FULL_REPORT, FULL_FIELDS, measurement)
            print(
                f"Finished {image_name} {channel_name}: "
                f"four signed mean/median="
                f"{measurement['four_signed_mean']:.6f}/{measurement['four_signed_median']}, "
                f"corrected CNN signed mean/median="
                f"{measurement['cnn_corrected_signed_mean']:.6f}/"
                f"{measurement['cnn_corrected_signed_median']}, "
                f"MAE four/CNN/best hybrid="
                f"{measurement['four_mae']:.6f}/"
                f"{measurement['cnn_corrected_mae']:.6f}/"
                f"{measurement['best_hybrid_mae']:.6f}, "
                f"best-fit raw bias={measurement['best_fit_bias_median_raw']}, "
                f"seconds={measurement['seconds']:.3f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-crops", action="store_true")
    parser.add_argument("--skip-lena", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    args = parser.parse_args()
    if not args.skip_crops:
        run_crop_measurements()
    if not args.skip_lena:
        run_lena_check()
    if not args.skip_full:
        run_full_channels()


if __name__ == "__main__":
    main()
