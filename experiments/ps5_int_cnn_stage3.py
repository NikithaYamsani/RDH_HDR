"""Append cross-image and spread4 results for the integer CNNP gate."""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import numba

from experiments.ps5_int_cnn_gate import (
    FIELDNAMES,
    IMAGE_DIR,
    IMAGE_NAMES,
    PAYLOAD_SIZE,
    PAYLOAD_SEED,
    REPORT_PATH,
    half_up_float,
    load_gray,
    psnr,
    target_mask,
)
from experiments.repro_cnn import pytorch_predict
from src.ps5.int_cnn_numpy import load_integer_weights
from src.ps5.int_cnn_numba import predict_numba


ROOT = Path(__file__).resolve().parents[1]
EXTRA_IMAGES = ("Barbara.bmp", "Peppers.bmp", "yacht.bmp")
HDR_HEIGHT = 4183
HDR_WIDTH = 2353


def write_prediction_comparison(
    writer: csv.DictWriter,
    handle,
    image_name: str,
    pass_number: int,
    rule_name: str,
    float_values: np.ndarray,
    float_rounded: np.ndarray,
    integer_rounded: np.ndarray,
) -> int:
    mask = target_mask(float_values.shape, pass_number)
    difference_mask = mask & (float_rounded != integer_rounded)
    coords = np.argwhere(difference_mask)
    differences = np.abs(float_rounded[difference_mask] - integer_rounded[difference_mask])
    summary = {
        "image": image_name,
        "pass": pass_number,
        "rounding_rule": rule_name,
        "method": "integer_numba",
        "differing_pixels": int(len(coords)),
        "max_abs_rounded_difference": (
            float(np.max(differences)) if differences.size else 0
        ),
    }
    if not len(coords):
        writer.writerow({"record_type": "prediction_summary", **summary})
        handle.flush()
        return 0

    fractions = float_values - np.floor(float_values)
    for row, col in coords:
        writer.writerow(
            {
                "record_type": "prediction_difference",
                **summary,
                "row": int(row),
                "col": int(col),
                "float_prediction": float(float_values[row, col]),
                "integer_prediction": int(integer_rounded[row, col]),
                "float_distance_to_nearest_half": float(
                    abs(fractions[row, col] - 0.5)
                ),
            }
        )
    handle.flush()
    return int(len(coords))


def spread4(image: np.ndarray, row: int, col: int) -> float:
    values = np.array(
        [
            image[row, col - 1],
            image[row - 1, col],
            image[row, col + 1],
            image[row + 1, col],
        ],
        dtype=np.float64,
    )
    return float(np.std(values))


def run_embedding(
    image: np.ndarray,
    message: np.ndarray,
    backend: str,
    embedding_order: str,
    integer_weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, bool, bool]:
    import sys

    sys.path.insert(0, str(ROOT / "code"))
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R
    from decode import decode_pass

    previous_spread = R.calculate_lsbc_spread
    if embedding_order == "spread4":
        R.calculate_lsbc_spread = spread4
        complexity = spread4
        use_lsbc = True
        lsbc_mode = "spread"
    else:
        complexity = R.calculate_complexity
        use_lsbc = False
        lsbc_mode = "mean"

    def prediction(carrier: np.ndarray, pass_number: int) -> np.ndarray:
        if backend == "float_torch_cpu":
            result = np.around(pytorch_predict(carrier, pass_number, "cpu"))
        else:
            integer_carrier = np.asarray(carrier)
            if not np.all(integer_carrier == np.floor(integer_carrier)):
                raise ValueError("Integer CNNP requires integer-valued carrier pixels")
            result = predict_numba(
                integer_carrier.astype(np.int64),
                pass_number,
                integer_weights,
            )
        return result.astype(np.float64)

    try:
        half = len(message) // 2
        marked = image.astype(np.float64, copy=True)
        for pass_number in (0, 1):
            step_started = time.perf_counter()
            print(
                f"starting embed {embedding_order} {backend} pass={pass_number}",
                flush=True,
            )
            marked = R.cnn_histogram_shifting(
                marked,
                prediction(marked, pass_number),
                message[pass_number * half:(pass_number + 1) * half],
                pass_number,
                use_lsbc=use_lsbc,
                lsbc_mode=lsbc_mode,
            )
            print(
                f"finished embed {embedding_order} {backend} pass={pass_number} "
                f"seconds={time.perf_counter() - step_started:.3f}",
                flush=True,
            )

        restored = marked.copy()
        extracted_by_pass = [None, None]
        for pass_number in (1, 0):
            step_started = time.perf_counter()
            print(
                f"starting extract {embedding_order} {backend} pass={pass_number}",
                flush=True,
            )
            restored, extracted_by_pass[pass_number] = decode_pass(
                restored,
                prediction(restored, pass_number),
                pass_number,
                complexity,
            )
            print(
                f"finished extract {embedding_order} {backend} pass={pass_number} "
                f"seconds={time.perf_counter() - step_started:.3f}",
                flush=True,
            )

        extracted = np.concatenate(
            [np.asarray(extracted_by_pass[p], dtype=np.uint8) for p in (0, 1)]
        )
        return (
            marked,
            bool(np.array_equal(restored, image)),
            bool(np.array_equal(extracted, message)),
        )
    finally:
        R.calculate_lsbc_spread = previous_spread


def append_embedding_rows(
    writer: csv.DictWriter,
    handle,
    image_name: str,
    image: np.ndarray,
    payload_size: int,
    embedding_order: str,
    integer_weights: dict[str, np.ndarray],
) -> None:
    seed = 1234 + payload_size
    message = np.random.RandomState(seed).randint(
        0,
        2,
        size=payload_size,
    ).astype(np.uint8)
    scores = {}
    for backend in ("float_torch_cpu", "integer_numba"):
        method = f"{embedding_order}_{backend}"
        started = time.perf_counter()
        print(
            f"starting {method} {image_name} payload={payload_size}",
            flush=True,
        )
        try:
            marked, exact_image, exact_message = run_embedding(
                image,
                message,
                backend,
                embedding_order,
                integer_weights,
            )
            score = psnr(marked, image)
            status, reason = "success", ""
        except Exception as exc:
            score = ""
            exact_image = ""
            exact_message = ""
            status = "error"
            reason = f"{type(exc).__name__}: {str(exc)[:500]}"
        scores[backend] = score
        writer.writerow(
            {
                "record_type": "embedding",
                "image": image_name,
                "method": method,
                "payload_size": payload_size,
                "payload_seed": seed,
                "psnr_db": score,
                "exact_image_recovery": exact_image,
                "exact_message_recovery": exact_message,
                "seconds": time.perf_counter() - started,
                "status": status,
                "reason": reason,
            }
        )
        handle.flush()
        print(
            f"finished {method} {image_name} payload={payload_size} "
            f"PSNR={score} exact_image={exact_image} "
            f"exact_message={exact_message} "
            f"seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )

    if all(isinstance(value, (int, float, np.number)) for value in scores.values()):
        writer.writerow(
            {
                "record_type": "embedding_psnr_delta",
                "image": image_name,
                "method": embedding_order,
                "payload_size": payload_size,
                "payload_seed": seed,
                "psnr_delta_db_integer_minus_float": (
                    scores["integer_numba"] - scores["float_torch_cpu"]
                ),
                "status": "success",
            }
        )
        handle.flush()


def benchmark_one_pass(
    integer_weights: dict[str, np.ndarray],
    threads: int,
) -> tuple[float, dict]:
    numba.set_num_threads(threads)
    warmup = np.zeros((32, 32), dtype=np.uint8)
    predict_numba(warmup, 0, integer_weights)
    image = cv2.imread(
        str(IMAGE_DIR / "Lena.bmp"),
        cv2.IMREAD_GRAYSCALE,
    )
    started = time.perf_counter()
    output = predict_numba(image, 0, integer_weights)
    seconds = time.perf_counter() - started
    return seconds, output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", choices=EXTRA_IMAGES, default=EXTRA_IMAGES)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--threads", type=int, default=4)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark-only", action="store_true")
    mode.add_argument("--skip-benchmark", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.threads < 1 or args.threads > numba.config.NUMBA_NUM_THREADS:
        raise ValueError(
            f"--threads must be from 1 to {numba.config.NUMBA_NUM_THREADS}"
        )
    output = args.out if args.out.is_absolute() else ROOT / args.out
    if not output.is_file():
        raise FileNotFoundError(f"Expected Stage 2 report to append: {output}")
    with output.open("r", newline="", encoding="utf-8") as existing:
        if tuple(next(csv.reader(existing))) != FIELDNAMES:
            raise RuntimeError(f"Unexpected CSV schema in {output}")

    integer_weights = load_integer_weights()
    numba.set_num_threads(args.threads)
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if not args.skip_benchmark:
            benchmark_seconds, _ = benchmark_one_pass(integer_weights, args.threads)
            hdr_area_ratio = (HDR_HEIGHT * HDR_WIDTH) / (512 * 512)
            benchmark_row = {
                "record_type": "numba_benchmark",
                "image": "Lena.bmp",
                "pass": 0,
                "method": "integer_numba",
                "thread_setting_a": args.threads,
                "seconds": benchmark_seconds,
                "status": "success",
                "reason": (
                    f"warm JIT; threads={args.threads}; "
                    f"HDR area ratio={hdr_area_ratio:.3f}; "
                    f"estimated HDR seconds/pass="
                    f"{benchmark_seconds * hdr_area_ratio:.3f}"
                ),
            }
            writer.writerow(benchmark_row)
            handle.flush()
            print(
                f"Numba warm pass benchmark: {benchmark_seconds:.6f}s "
                f"with {args.threads} threads; "
                f"HDR area-scaled estimate="
                f"{benchmark_seconds * hdr_area_ratio:.3f}s/pass",
                flush=True,
            )
            if args.benchmark_only:
                print(f"appended benchmark to {output}")
                return 0
        elif args.benchmark_only:
            raise ValueError("--benchmark-only and --skip-benchmark conflict")

        for image_name in args.images:
            image = load_gray(IMAGE_DIR / image_name)
            for pass_number in (0, 1):
                started = time.perf_counter()
                print(
                    f"starting prediction comparison {image_name} "
                    f"pass={pass_number}",
                    flush=True,
                )
                float_values = pytorch_predict(image, pass_number, "cpu")
                integer_values = predict_numba(
                    image.astype(np.uint8),
                    pass_number,
                    integer_weights,
                )
                even_count = write_prediction_comparison(
                    writer,
                    handle,
                    image_name,
                    pass_number,
                    "ties_to_even",
                    float_values,
                    np.around(float_values),
                    integer_values,
                )
                half_up_count = write_prediction_comparison(
                    writer,
                    handle,
                    image_name,
                    pass_number,
                    "half_up",
                    float_values,
                    half_up_float(float_values),
                    integer_values,
                )
                print(
                    f"finished prediction comparison {image_name} "
                    f"pass={pass_number} "
                    f"ties_to_even={even_count} half_up={half_up_count} "
                    f"seconds={time.perf_counter() - started:.3f}",
                    flush=True,
                )

        for image_name in args.images:
            image = load_gray(IMAGE_DIR / image_name)
            for payload_size in (10_000, 100_000):
                append_embedding_rows(
                    writer,
                    handle,
                    image_name,
                    image,
                    payload_size,
                    "baseline",
                    integer_weights,
                )

        for image_name in IMAGE_NAMES:
            image = load_gray(IMAGE_DIR / image_name)
            append_embedding_rows(
                writer,
                handle,
                image_name,
                image,
                PAYLOAD_SIZE,
                "spread4",
                integer_weights,
            )

    print(f"appended Stage 3 results to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
