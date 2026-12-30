"""Sweep integer CNN output bias on LuxoDoubleChecker HALF channels."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np

from src.hdr.integer_predictor import embeddable_coordinates, predict_four_orthogonal
from src.ps5.hdr_cnn import ROOT, _read_half_channel, forward_hdr_q12_numba
from src.ps5.int_cnn_numpy import ACTIVATION_SCALE


BIAS_VALUES = tuple(range(86, 97))
IMAGE_NAME = "LuxoDoubleChecker"
CACHE_DIR = ROOT / "reports" / "ps5" / "cache"
CSV_PATH = ROOT / "reports" / "ps5" / "stage5_bias_sweep.csv"
CSV_FIELDS = (
    "image",
    "channel",
    "bias",
    "pixel_count",
    "mae_uint16",
    "mse_uint16_squared",
    "fraction_cnn_beats_four",
    "raw_cache_path",
    "raw_predict_seconds",
)


def _raw_mapped_prediction(carrier: np.ndarray) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    q12 = forward_hdr_q12_numba(carrier, 0)
    raw_mapped = np.zeros(carrier.shape, dtype=np.int64)
    raw_mapped[1:-1, 1:-1] = np.floor_divide(
        q12 * 257 + 2048,
        ACTIVATION_SCALE,
    )
    return raw_mapped, time.perf_counter() - started


def _load_or_create_raw_cache(
    carrier: np.ndarray,
    channel_name: str,
) -> tuple[np.ndarray, float, Path]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"{IMAGE_NAME}_{channel_name}_raw_unclipped_v1.npy"
    if cache_path.exists():
        raw = np.load(cache_path, allow_pickle=False)
        if raw.shape != carrier.shape or raw.dtype != np.int64:
            raise ValueError(f"Unexpected raw CNN cache shape/dtype: {cache_path}")
        return raw, 0.0, cache_path
    raw, elapsed = _raw_mapped_prediction(carrier)
    with cache_path.open("xb") as handle:
        np.save(handle, raw, allow_pickle=False)
    return raw, elapsed, cache_path


def _existing_rows() -> set[tuple[str, str, int]]:
    if not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0:
        return set()
    with CSV_PATH.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Unexpected existing sweep CSV schema: {CSV_PATH}")
        return {
            (row["image"], row["channel"], int(row["bias"]))
            for row in reader
        }


def run() -> None:
    completed = _existing_rows()
    write_header = not CSV_PATH.exists() or CSV_PATH.stat().st_size == 0
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
            handle.flush()
        for channel_name in ("R", "G", "B"):
            print(f"Starting {IMAGE_NAME} {channel_name}", flush=True)
            exr_path = ROOT / "datasets" / "hdr" / f"{IMAGE_NAME}.exr"
            carrier = _read_half_channel(exr_path, channel_name)
            raw, predict_seconds, cache_path = _load_or_create_raw_cache(
                carrier,
                channel_name,
            )
            coordinates = embeddable_coordinates(carrier.shape, 0)
            rows, cols = coordinates.T
            actual = carrier[rows, cols].astype(np.int64)
            four = predict_four_orthogonal(carrier)[rows, cols].astype(np.int64)
            four_error = np.abs(four - actual)
            for bias in BIAS_VALUES:
                key = (IMAGE_NAME, channel_name, bias)
                if key in completed:
                    continue
                corrected = np.clip(raw[rows, cols] - bias, 0, 65535)
                signed_error = corrected - actual
                absolute_error = np.abs(signed_error)
                row = {
                    "image": IMAGE_NAME,
                    "channel": channel_name,
                    "bias": bias,
                    "pixel_count": int(actual.size),
                    "mae_uint16": float(np.mean(absolute_error, dtype=np.float64)),
                    "mse_uint16_squared": float(
                        np.mean(signed_error * signed_error, dtype=np.float64)
                    ),
                    "fraction_cnn_beats_four": float(
                        np.mean(absolute_error < four_error)
                    ),
                    "raw_cache_path": str(cache_path.relative_to(ROOT)),
                    "raw_predict_seconds": f"{predict_seconds:.6f}",
                }
                writer.writerow(row)
                handle.flush()
                completed.add(key)
                print(
                    f"{IMAGE_NAME} {channel_name} B={bias}: "
                    f"MAE={row['mae_uint16']:.6f}, "
                    f"MSE={row['mse_uint16_squared']:.6f}, "
                    f"beats_four={row['fraction_cnn_beats_four']:.6f}",
                    flush=True,
                )
            del carrier, raw


if __name__ == "__main__":
    run()
