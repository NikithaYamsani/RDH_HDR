"""Run accuracy, RDH, and process-reproducibility checks for integer CNNP."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from experiments.repro_cnn import pytorch_predict
from src.ps5.int_cnn_numpy import load_integer_weights, predict_int64


ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "standard_test_images"
REPORT_PATH = ROOT / "reports" / "ps5" / "int_cnn_gate.csv"
IMAGE_NAMES = ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")
PAYLOAD_SIZE = 10_000
PAYLOAD_SEED = 1234 + PAYLOAD_SIZE
FIELDNAMES = (
    "record_type",
    "image",
    "pass",
    "rounding_rule",
    "differing_pixels",
    "max_abs_rounded_difference",
    "row",
    "col",
    "float_prediction",
    "integer_prediction",
    "float_distance_to_nearest_half",
    "method",
    "payload_size",
    "payload_seed",
    "psnr_db",
    "psnr_delta_db_integer_minus_float",
    "exact_image_recovery",
    "exact_message_recovery",
    "thread_setting_a",
    "thread_setting_b",
    "process_outputs_bit_identical",
    "sha256_a",
    "sha256_b",
    "seconds",
    "status",
    "reason",
)


def load_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None or image.shape != (512, 512):
        raise RuntimeError(f"Expected a readable 512x512 image: {path}")
    return image.astype(np.float64)


def target_mask(shape: tuple[int, int], pass_number: int) -> np.ndarray:
    rows, cols = np.indices(shape)
    mask = ((rows + cols) & 1) == pass_number
    mask[:1, :] = False
    mask[-1:, :] = False
    mask[:, :1] = False
    mask[:, -1:] = False
    return mask


def half_up_float(values: np.ndarray) -> np.ndarray:
    return np.floor(values + 0.5)


def emit_prediction_rows(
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
    different = mask & (float_rounded != integer_rounded)
    coords = np.argwhere(different)
    differences = np.abs(float_rounded[different] - integer_rounded[different])
    summary = {
        "image": image_name,
        "pass": pass_number,
        "rounding_rule": rule_name,
        "differing_pixels": int(coords.shape[0]),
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
    return int(coords.shape[0])


def predict_for_method(
    method: str,
    image: np.ndarray,
    pass_number: int,
    integer_weights: dict[str, np.ndarray],
) -> np.ndarray:
    if method == "float_torch_cpu":
        return np.around(pytorch_predict(image, pass_number, "cpu"))
    integer_image = np.asarray(image)
    if not np.all(integer_image == np.floor(integer_image)):
        raise ValueError("Integer CNNP requires integer-valued marked pixels")
    return predict_int64(
        integer_image.astype(np.int64),
        pass_number,
        integer_weights,
    )


def psnr(marked: np.ndarray, original: np.ndarray) -> float:
    mse = float(np.mean((marked.astype(np.float64) - original.astype(np.float64)) ** 2))
    return 100.0 if mse < 1e-10 else 10.0 * np.log10((255.0**2) / mse)


def embed_and_extract(
    image: np.ndarray,
    message: np.ndarray,
    method: str,
    integer_weights: dict[str, np.ndarray],
) -> tuple[np.ndarray, bool, bool]:
    sys.path.insert(0, str(ROOT / "code"))
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R
    from decode import decode_pass

    half = len(message) // 2
    marked = image.astype(np.float64, copy=True)
    for pass_number in (0, 1):
        started = time.perf_counter()
        print(
            f"starting embed {method} pass={pass_number}",
            flush=True,
        )
        prediction = predict_for_method(
            method,
            marked,
            pass_number,
            integer_weights,
        )
        marked = R.cnn_histogram_shifting(
            marked,
            prediction.astype(np.float64),
            message[pass_number * half:(pass_number + 1) * half],
            pass_number,
            use_lsbc=False,
            lsbc_mode="mean",
        )
        print(
            f"finished embed {method} pass={pass_number} "
            f"seconds={time.perf_counter() - started:.3f}",
            flush=True,
        )

    restored = marked.copy()
    extracted_by_pass = [None, None]
    for pass_number in (1, 0):
        started = time.perf_counter()
        print(
            f"starting extract {method} pass={pass_number}",
            flush=True,
        )
        prediction = predict_for_method(
            method,
            restored,
            pass_number,
            integer_weights,
        )
        restored, extracted_by_pass[pass_number] = decode_pass(
            restored,
            prediction.astype(np.float64),
            pass_number,
            R.calculate_complexity,
        )
        print(
            f"finished extract {method} pass={pass_number} "
            f"seconds={time.perf_counter() - started:.3f}",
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


def verify_process_reproducibility(image_path: Path) -> dict:
    child_code = r"""
import sys
import cv2
import numpy as np
from src.ps5.int_cnn_numpy import load_integer_weights, predict_int64
image = cv2.imread(sys.argv[1], cv2.IMREAD_GRAYSCALE)
prediction = predict_int64(image, 0, load_integer_weights())
np.save(sys.argv[2], prediction)
"""
    results = []
    with tempfile.TemporaryDirectory(prefix="ps5-int-cnn-") as temp_dir:
        temp = Path(temp_dir)
        for setting in ("1", "4"):
            output = temp / f"prediction_threads_{setting}.npy"
            environment = os.environ.copy()
            environment["OPENBLAS_NUM_THREADS"] = setting
            started = time.perf_counter()
            completed = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child_code,
                    str(image_path),
                    str(output),
                ],
                cwd=str(ROOT),
                env=environment,
                capture_output=True,
                text=True,
            )
            seconds = time.perf_counter() - started
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Child with OPENBLAS_NUM_THREADS={setting} failed:\n"
                    f"{completed.stderr[-3000:]}"
                )
            results.append((setting, output, seconds))

        first = np.load(results[0][1])
        second = np.load(results[1][1])
        first_hash = hashlib.sha256(first.tobytes()).hexdigest()
        second_hash = hashlib.sha256(second.tobytes()).hexdigest()
        return {
            "thread_setting_a": results[0][0],
            "thread_setting_b": results[1][0],
            "process_outputs_bit_identical": bool(
                first.dtype == second.dtype
                and first.shape == second.shape
                and first.tobytes() == second.tobytes()
            ),
            "sha256_a": first_hash,
            "sha256_b": second_hash,
            "seconds": results[0][2] + results[1][2],
            "status": "success",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", choices=IMAGE_NAMES, default=IMAGE_NAMES)
    parser.add_argument("--out", type=Path, default=REPORT_PATH)
    parser.add_argument("--append", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.out if args.out.is_absolute() else ROOT / args.out
    if args.append:
        if not output.is_file():
            raise FileNotFoundError(f"Cannot append; report does not exist: {output}")
        mode = "a"
    else:
        if output.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing report: {output}; use --append"
            )
        mode = "w"
    output.parent.mkdir(parents=True, exist_ok=True)

    integer_weights = load_integer_weights()
    with output.open(mode, newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        if mode == "w":
            writer.writeheader()
            handle.flush()

        if "Lena.bmp" in args.images:
            process_result = verify_process_reproducibility(IMAGE_DIR / "Lena.bmp")
            writer.writerow(
                {
                    "record_type": "process_reproducibility",
                    "image": "Lena.bmp",
                    **process_result,
                }
            )
            handle.flush()
            print(
                "process reproducibility: "
                f"identical={process_result['process_outputs_bit_identical']} "
                f"seconds={process_result['seconds']:.3f}",
                flush=True,
            )

        max_lena_difference = 0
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
                integer_values = predict_int64(
                    image.astype(np.uint8),
                    pass_number,
                    integer_weights,
                )
                even_count = emit_prediction_rows(
                    writer,
                    handle,
                    image_name,
                    pass_number,
                    "ties_to_even",
                    float_values,
                    np.around(float_values),
                    integer_values,
                )
                half_up_count = emit_prediction_rows(
                    writer,
                    handle,
                    image_name,
                    pass_number,
                    "half_up",
                    float_values,
                    half_up_float(float_values),
                    integer_values,
                )
                if image_name == "Lena.bmp":
                    max_lena_difference = max(
                        max_lena_difference,
                        even_count,
                        half_up_count,
                    )
                print(
                    f"finished prediction comparison {image_name} "
                    f"pass={pass_number} "
                    f"ties_to_even={even_count} half_up={half_up_count} "
                    f"seconds={time.perf_counter() - started:.3f}",
                    flush=True,
                )

        if "Lena.bmp" in args.images:
            message = np.random.RandomState(PAYLOAD_SEED).randint(
                0,
                2,
                size=PAYLOAD_SIZE,
            ).astype(np.uint8)
            image = load_gray(IMAGE_DIR / "Lena.bmp")
            psnr_values = {}
            for method in ("float_torch_cpu", "integer_int64"):
                started = time.perf_counter()
                try:
                    marked, exact_image, exact_message = embed_and_extract(
                        image,
                        message,
                        method,
                        integer_weights,
                    )
                    score = psnr(marked, image)
                    status = "success"
                    reason = ""
                except Exception as exc:
                    score = ""
                    exact_image = ""
                    exact_message = ""
                    status = "error"
                    reason = f"{type(exc).__name__}: {str(exc)[:500]}"
                psnr_values[method] = score
                writer.writerow(
                    {
                        "record_type": "embedding",
                        "image": "Lena.bmp",
                        "method": method,
                        "payload_size": PAYLOAD_SIZE,
                        "payload_seed": PAYLOAD_SEED,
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
                    f"finished embedding {method} PSNR={score} "
                    f"exact_image={exact_image} exact_message={exact_message} "
                    f"seconds={time.perf_counter() - started:.3f}",
                    flush=True,
                )
            if all(isinstance(value, (int, float, np.number)) for value in psnr_values.values()):
                writer.writerow(
                    {
                        "record_type": "embedding_psnr_delta",
                        "image": "Lena.bmp",
                        "payload_size": PAYLOAD_SIZE,
                        "payload_seed": PAYLOAD_SEED,
                        "psnr_delta_db_integer_minus_float": (
                            psnr_values["integer_int64"]
                            - psnr_values["float_torch_cpu"]
                        ),
                        "status": "success",
                    }
                )
                handle.flush()

    print(f"report: {output}")
    print(f"Lena maximum per-pass prediction difference count: {max_lena_difference}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
