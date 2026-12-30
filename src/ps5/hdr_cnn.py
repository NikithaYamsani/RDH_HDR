"""HDR HALF-channel adapter for the deterministic integer CNN predictor."""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import OpenEXR
from numba import njit, prange

from src.hdr.hdr_roundtrip import half_to_mapped_uint16
from src.hdr.integer_predictor import predict_four_orthogonal
from src.ps5.int_cnn_numba import _forward_source, _parameter_tuples
from src.ps5.int_cnn_numpy import ACTIVATION_SCALE, load_integer_weights


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = ("LuxoDoubleChecker", "NiagaraFalls", "PeckLake")
DEFAULT_CHANNELS = ("R", "G", "B")
TILE_SHAPE = (128, 128)
HDR_CNN_BIAS = 95
CROP_SIZE = 1024
CROP_ROW = 0
CROP_COL = 0
CSV_FIELDS = (
    "image",
    "channel",
    "height",
    "width",
    "parity",
    "crop",
    "crop_position",
    "cnn_mae_uint16",
    "cnn_median_abs_error_uint16",
    "cnn_p90_abs_error_uint16",
    "four_neighbor_mae_uint16",
    "four_neighbor_median_abs_error_uint16",
    "four_neighbor_p90_abs_error_uint16",
    "fraction_cnn_error_smaller",
    "spearman_disagreement_vs_four_neighbor_error",
    "error_deciles_json",
    "seconds",
)


def uint16_to_q12(values: np.ndarray) -> np.ndarray:
    """Scale uint16 values directly to Q12 without an intermediate uint8."""
    values = np.asarray(values)
    if values.dtype != np.uint16:
        raise TypeError(f"Expected uint16 carrier values; got {values.dtype}")
    return (values.astype(np.int64) * ACTIVATION_SCALE + 128) // 257


def make_hdr_input_q12(carrier: np.ndarray, pass_number: int) -> np.ndarray:
    """Build the sparse CNN input using only opposite-parity carrier samples."""
    carrier = np.asarray(carrier)
    if carrier.ndim != 2 or carrier.size == 0:
        raise ValueError(f"Expected a non-empty 2-D carrier; got {carrier.shape}")
    if carrier.dtype != np.uint16:
        raise TypeError(f"Expected uint16 carrier values; got {carrier.dtype}")
    if pass_number not in (0, 1):
        raise ValueError(f"pass_number must be 0 or 1; got {pass_number}")

    q12 = uint16_to_q12(carrier)
    height, width = carrier.shape
    row_parity = (np.arange(1, height - 1, dtype=np.uint8) & 1)[:, None]
    col_parity = (np.arange(1, width - 1, dtype=np.uint8) & 1)[None, :]
    targets = (row_parity ^ col_parity) == pass_number
    source = np.zeros(carrier.shape, dtype=np.int64)
    np.copyto(source[:-2, 1:-1], q12[:-2, 1:-1], where=targets)
    np.copyto(source[2:, 1:-1], q12[2:, 1:-1], where=targets)
    np.copyto(source[1:-1, :-2], q12[1:-1, :-2], where=targets)
    np.copyto(source[1:-1, 2:], q12[1:-1, 2:], where=targets)
    if pass_number == 1:
        source = np.rot90(source, k=3)
    return np.ascontiguousarray(source)


def q12_to_uint16_numpy(values: np.ndarray, bias: int = 0) -> np.ndarray:
    """Map Q12 to uint16, subtracting bias before the final uint16 clipping."""
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"Expected integer Q12 predictions; got {values.dtype}")
    if not isinstance(bias, (int, np.integer)):
        raise TypeError(f"Expected integer output bias; got {type(bias).__name__}")
    scaled = (
        np.floor_divide(values.astype(np.int64) * 257 + 2048, ACTIVATION_SCALE)
        - int(bias)
    )
    return np.clip(scaled, 0, 65535).astype(np.uint16)


@njit(parallel=True, cache=True)
def _q12_to_uint16_numba(values: np.ndarray, bias: np.int64) -> np.ndarray:
    output = np.empty(values.shape, dtype=np.uint16)
    for index in prange(values.size):
        scaled = (
            (np.int64(values.flat[index]) * 257 + 2048) // ACTIVATION_SCALE
            - bias
        )
        if scaled < 0:
            scaled = 0
        elif scaled > 65535:
            scaled = 65535
        output.flat[index] = np.uint16(scaled)
    return output


def q12_to_uint16_numba(values: np.ndarray, bias: int = 0) -> np.ndarray:
    values = np.asarray(values)
    if not np.issubdtype(values.dtype, np.integer):
        raise TypeError(f"Expected integer Q12 predictions; got {values.dtype}")
    if not isinstance(bias, (int, np.integer)):
        raise TypeError(f"Expected integer output bias; got {type(bias).__name__}")
    return _q12_to_uint16_numba(
        np.ascontiguousarray(values, dtype=np.int64),
        np.int64(bias),
    )


def forward_hdr_q12_numba(
    carrier: np.ndarray,
    pass_number: int,
    integer_weights: dict[str, np.ndarray] | None = None,
    *,
    tile_shape: tuple[int, int] = TILE_SHAPE,
) -> np.ndarray:
    """Return unrounded Q12 CNN output using the existing 8-pixel halo tiling."""
    if len(tile_shape) != 2 or min(tile_shape) <= 0:
        raise ValueError(f"tile_shape must contain two positive sizes: {tile_shape}")
    if integer_weights is None:
        integer_weights = load_integer_weights()
    weights, biases = _parameter_tuples(integer_weights)
    original_shape = np.asarray(carrier).shape
    source = make_hdr_input_q12(carrier, pass_number)
    output_height, output_width = source.shape[0] - 2, source.shape[1] - 2
    fixed_prediction = np.empty((output_height, output_width), dtype=np.int64)
    tile_height, tile_width = tile_shape

    for row_start in range(0, output_height, tile_height):
        row_end = min(row_start + tile_height, output_height)
        source_row_start = max(0, row_start - 7)
        source_row_end = min(source.shape[0], row_end + 9)
        local_row_start = row_start - source_row_start
        local_row_end = row_end - source_row_start
        for col_start in range(0, output_width, tile_width):
            col_end = min(col_start + tile_width, output_width)
            source_col_start = max(0, col_start - 7)
            source_col_end = min(source.shape[1], col_end + 9)
            local_col_start = col_start - source_col_start
            local_col_end = col_end - source_col_start
            source_tile = np.ascontiguousarray(
                source[source_row_start:source_row_end, source_col_start:source_col_end]
            )
            tile_output = _forward_source(source_tile, weights, biases)
            fixed_prediction[row_start:row_end, col_start:col_end] = tile_output[
                local_row_start:local_row_end,
                local_col_start:local_col_end,
            ]

    if pass_number == 1:
        fixed_prediction = np.rot90(fixed_prediction, k=1)
    if fixed_prediction.shape != (original_shape[0] - 2, original_shape[1] - 2):
        raise RuntimeError(
            "CNN output shape does not match the carrier interior: "
            f"{fixed_prediction.shape} vs {original_shape}"
        )
    return fixed_prediction


def _predict_hdr_numba(
    carrier: np.ndarray,
    pass_number: int = 0,
    integer_weights: dict[str, np.ndarray] | None = None,
    *,
    bias: int,
) -> np.ndarray:
    q12 = forward_hdr_q12_numba(
        carrier,
        pass_number,
        integer_weights,
        tile_shape=TILE_SHAPE,
    )
    prediction = np.zeros(np.asarray(carrier).shape, dtype=np.uint16)
    prediction[1:-1, 1:-1] = q12_to_uint16_numba(q12, bias)
    return prediction


def predict_hdr_numba_raw(
    carrier: np.ndarray,
    pass_number: int = 0,
    integer_weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return the uncorrected uint16 prediction for reference comparisons."""
    return _predict_hdr_numba(
        carrier,
        pass_number,
        integer_weights,
        bias=0,
    )


def predict_hdr_numba(
    carrier: np.ndarray,
    pass_number: int = 0,
    integer_weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Return the fixed-bias HDR CNN prediction (B=95), clipped to uint16."""
    return _predict_hdr_numba(
        carrier,
        pass_number,
        integer_weights,
        bias=HDR_CNN_BIAS,
    )


predict_hdr_numba_corrected = predict_hdr_numba


def _parity_values(values: np.ndarray, parity: int) -> np.ndarray:
    interior = values[1:-1, 1:-1]
    if parity == 0:
        return np.concatenate((interior[::2, ::2].ravel(), interior[1::2, 1::2].ravel()))
    return np.concatenate((interior[::2, 1::2].ravel(), interior[1::2, ::2].ravel()))


def _average_ranks(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    sorted_values = values[order]
    starts = np.r_[0, np.flatnonzero(sorted_values[1:] != sorted_values[:-1]) + 1]
    ends = np.r_[starts[1:], values.size]
    ranks = np.empty(values.size, dtype=np.float64)
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = ((start + 1) + end) / 2.0
    return ranks


def _spearman(left: np.ndarray, right: np.ndarray) -> float | None:
    left_ranks = _average_ranks(left)
    right_ranks = _average_ranks(right)
    left_ranks -= left_ranks.mean()
    right_ranks -= right_ranks.mean()
    denominator = np.sqrt(np.dot(left_ranks, left_ranks) * np.dot(right_ranks, right_ranks))
    if denominator == 0:
        return None
    return float(np.dot(left_ranks, right_ranks) / denominator)


def _error_deciles(
    disagreement: np.ndarray,
    cnn_error: np.ndarray,
    four_neighbor_error: np.ndarray,
) -> list[dict[str, int | float]]:
    cuts = np.quantile(disagreement, np.arange(0.1, 1.0, 0.1))
    bins = np.digitize(disagreement, cuts, right=True)
    result: list[dict[str, int | float]] = []
    for decile in range(10):
        selected = bins == decile
        if not np.any(selected):
            result.append({
                "decile": decile + 1,
                "count": 0,
                "disagreement_min": 0,
                "disagreement_max": 0,
                "cnn_mae_uint16": 0.0,
                "four_neighbor_mae_uint16": 0.0,
            })
            continue
        values = disagreement[selected]
        result.append({
            "decile": decile + 1,
            "count": int(values.size),
            "disagreement_min": int(values.min()),
            "disagreement_max": int(values.max()),
            "cnn_mae_uint16": float(np.mean(cnn_error[selected], dtype=np.float64)),
            "four_neighbor_mae_uint16": float(
                np.mean(four_neighbor_error[selected], dtype=np.float64)
            ),
        })
    return result


def _absolute_error_stats(error: np.ndarray) -> tuple[float, float, float]:
    return (
        float(np.mean(error, dtype=np.float64)),
        float(np.median(error)),
        float(np.percentile(error, 90)),
    )


def compare_carrier(
    carrier: np.ndarray,
    *,
    parity: int = 0,
    integer_weights: dict[str, np.ndarray] | None = None,
) -> dict:
    started = time.perf_counter()
    cnn_prediction = predict_hdr_numba(carrier, parity, integer_weights)
    seconds = time.perf_counter() - started
    four_prediction = predict_four_orthogonal(carrier)
    original = _parity_values(carrier, parity).astype(np.int64)
    cnn_error = np.abs(_parity_values(cnn_prediction, parity).astype(np.int64) - original)
    four_error = np.abs(_parity_values(four_prediction, parity).astype(np.int64) - original)
    disagreement = np.abs(
        _parity_values(cnn_prediction, parity).astype(np.int64)
        - _parity_values(four_prediction, parity).astype(np.int64)
    )
    cnn_mae, cnn_median, cnn_p90 = _absolute_error_stats(cnn_error)
    four_mae, four_median, four_p90 = _absolute_error_stats(four_error)
    return {
        "height": int(carrier.shape[0]),
        "width": int(carrier.shape[1]),
        "parity": parity,
        "cnn_mae_uint16": cnn_mae,
        "cnn_median_abs_error_uint16": cnn_median,
        "cnn_p90_abs_error_uint16": cnn_p90,
        "four_neighbor_mae_uint16": four_mae,
        "four_neighbor_median_abs_error_uint16": four_median,
        "four_neighbor_p90_abs_error_uint16": four_p90,
        "fraction_cnn_error_smaller": float(np.mean(cnn_error < four_error)),
        "spearman_disagreement_vs_four_neighbor_error": _spearman(disagreement, four_error),
        "error_deciles": _error_deciles(disagreement, cnn_error, four_error),
        "seconds": seconds,
    }


def _read_half_channel(path: Path, channel_name: str) -> np.ndarray:
    exr = OpenEXR.File(str(path), separate_channels=True)
    if len(exr.parts) != 1:
        raise ValueError(f"Multipart EXR files are unsupported: {path}")
    channels = exr.channels(0)
    if channel_name not in channels:
        raise ValueError(f"Channel {channel_name!r} is missing from {path}")
    channel = channels[channel_name]
    if channel.type() != OpenEXR.PixelType.HALF:
        raise ValueError(
            f"{path} channel {channel_name} must be HALF; got {channel.type()}"
        )
    values = channel.pixels
    if values.ndim != 2 or values.dtype != np.float16:
        raise TypeError(
            f"Expected a 2-D float16 HALF channel; got {values.dtype} {values.shape}"
        )
    return half_to_mapped_uint16(values)


def _append_csv_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        handle.flush()


def run_measurements(
    images: tuple[str, ...],
    channels: tuple[str, ...],
    output_path: Path,
    *,
    crop: bool,
    parity: int = 0,
) -> None:
    weights = load_integer_weights()
    for image_name in images:
        image_path = ROOT / "datasets" / "hdr" / f"{image_name}.exr"
        for channel_name in channels:
            carrier = _read_half_channel(image_path, channel_name)
            crop_position = ""
            if crop:
                row_end = CROP_ROW + CROP_SIZE
                col_end = CROP_COL + CROP_SIZE
                if carrier.shape[0] < row_end or carrier.shape[1] < col_end:
                    raise ValueError(
                        f"{image_name} {channel_name} is too small for "
                        f"{CROP_SIZE}x{CROP_SIZE} crop at ({CROP_ROW},{CROP_COL}): "
                        f"{carrier.shape}"
                    )
                carrier = carrier[CROP_ROW:row_end, CROP_COL:col_end]
                crop_position = f"top-left(row={CROP_ROW},col={CROP_COL})"
            print(f"Starting {image_name} {channel_name} crop={crop}", flush=True)
            metrics = compare_carrier(carrier, parity=parity, integer_weights=weights)
            row = {
                "image": image_name,
                "channel": channel_name,
                "height": metrics["height"],
                "width": metrics["width"],
                "parity": parity,
                "crop": crop,
                "crop_position": crop_position,
                "cnn_mae_uint16": metrics["cnn_mae_uint16"],
                "cnn_median_abs_error_uint16": metrics["cnn_median_abs_error_uint16"],
                "cnn_p90_abs_error_uint16": metrics["cnn_p90_abs_error_uint16"],
                "four_neighbor_mae_uint16": metrics["four_neighbor_mae_uint16"],
                "four_neighbor_median_abs_error_uint16": metrics[
                    "four_neighbor_median_abs_error_uint16"
                ],
                "four_neighbor_p90_abs_error_uint16": metrics[
                    "four_neighbor_p90_abs_error_uint16"
                ],
                "fraction_cnn_error_smaller": metrics["fraction_cnn_error_smaller"],
                "spearman_disagreement_vs_four_neighbor_error": metrics[
                    "spearman_disagreement_vs_four_neighbor_error"
                ],
                "error_deciles_json": json.dumps(metrics["error_deciles"], separators=(",", ":")),
                "seconds": metrics["seconds"],
            }
            _append_csv_row(output_path, row)
            print(
                f"Finished {image_name} {channel_name}: "
                f"CNN MAE={metrics['cnn_mae_uint16']:.6f}, "
                f"4-neighbour MAE={metrics['four_neighbor_mae_uint16']:.6f}, "
                f"seconds={metrics['seconds']:.3f}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", default=DEFAULT_IMAGES)
    parser.add_argument("--channels", nargs="+", default=DEFAULT_CHANNELS)
    parser.add_argument("--crop", action="store_true", help="Use the fixed 1024x1024 top-left crop")
    parser.add_argument("--parity", type=int, choices=(0, 1), default=0)
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "reports" / "ps5" / "hdr_cnn_compare.csv",
    )
    args = parser.parse_args()
    run_measurements(
        tuple(args.images),
        tuple(args.channels),
        args.out,
        crop=args.crop,
        parity=args.parity,
    )


if __name__ == "__main__":
    main()
