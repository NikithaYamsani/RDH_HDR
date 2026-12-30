from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code"
IMAGE_DIR = ROOT / "standard_test_images"
REPORT_DIR = ROOT / "reports" / "ps5"
IMAGE_NAMES = ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")
PAYLOAD_SIZES = (10_000, 100_000)
FIXED_SEED = 1234


def set_child_thread_environment(thread_mode: str) -> None:
    if thread_mode == "1":
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[name] = "1"
    else:
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.pop(name, None)


def numpy_blas_description() -> str:
    fallback = "scipy-openblas 0.3.31 (DYNAMIC_ARCH)"
    try:
        from threadpoolctl import threadpool_info

        descriptions = []
        for pool in threadpool_info():
            if not isinstance(pool, dict):
                continue
            api = str(pool.get("user_api", "")).lower()
            internal_api = str(pool.get("internal_api", ""))
            if api != "blas" and internal_api.lower() not in {
                "openblas",
                "mkl",
                "blis",
            }:
                continue
            name = internal_api or str(pool.get("prefix", ""))
            version = pool.get("version")
            threading_layer = pool.get("threading_layer")
            description = " ".join(
                str(part)
                for part in (name, version)
                if part is not None and str(part)
            )
            if threading_layer:
                description += f" ({threading_layer})"
            if description:
                descriptions.append(description)
        result = "; ".join(dict.fromkeys(descriptions)) or fallback
    except Exception:
        result = fallback
    print(f"BLAS: {result}", flush=True)
    return result


def load_image(image_path: Path):
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise RuntimeError(f"Unable to read {image_path}")
    if os.environ.get("REPRO_CNN_ALLOW_TINY") == "1":
        if len(image.shape) != 2 or image.shape[0] < 3 or image.shape[1] < 3:
            raise RuntimeError(f"{image_path.name} is too small: {image.shape}")
    elif image.shape != (512, 512):
        raise RuntimeError(
            f"{image_path.name} is {image.shape}, expected (512, 512)"
        )
    return np.asarray(image, dtype=np.float64)


def parse_sample_numpy(image, pass_number: int):
    import cv2
    import numpy as np

    source = np.zeros(image.shape, dtype=image.dtype)
    rows, cols = np.indices(image.shape)
    mask = (
        (rows > 0)
        & (rows < image.shape[0] - 1)
        & (cols > 0)
        & (cols < image.shape[1] - 1)
        & (((rows + cols) & 1) == pass_number)
    )
    source[rows[mask] - 1, cols[mask]] = image[rows[mask] - 1, cols[mask]]
    source[rows[mask] + 1, cols[mask]] = image[rows[mask] + 1, cols[mask]]
    source[rows[mask], cols[mask] - 1] = image[rows[mask], cols[mask] - 1]
    source[rows[mask], cols[mask] + 1] = image[rows[mask], cols[mask] + 1]
    if pass_number == 1:
        source = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE)
    return source


def im2col_conv_float64(image, weight, bias, pad: int) -> object:
    import numpy as np

    cin, height, width = image.shape
    cout, _, kernel_height, kernel_width = weight.shape
    padded = np.pad(
        image,
        ((0, 0), (pad, pad), (pad, pad)),
        mode="constant",
    )
    output_height = padded.shape[1] - kernel_height + 1
    output_width = padded.shape[2] - kernel_width + 1
    columns = np.empty(
        (cin * kernel_height * kernel_width, output_height * output_width),
        dtype=np.float64,
    )
    column = 0
    for channel in range(cin):
        for row_offset in range(kernel_height):
            for col_offset in range(kernel_width):
                columns[column] = padded[
                    channel,
                    row_offset:row_offset + output_height,
                    col_offset:col_offset + output_width,
                ].reshape(-1)
                column += 1
    return (
        weight.reshape(cout, -1).astype(np.float64)
        @ columns
        + bias[:, None].astype(np.float64)
    ).reshape(cout, output_height, output_width)


def numpy_float64_predict(image: object, pass_number: int) -> object:
    import cv2
    import numpy as np

    weights = np.load(str(ROOT / "code" / "cnnp_weights.npz"))
    source = parse_sample_numpy(image, pass_number)
    values = source[None, :, :].astype(np.float64)

    def sequence(input_values: object, name: str, pad0: int, pad2: int) -> object:
        convolved = im2col_conv_float64(
            input_values,
            weights[f"{name}.0.weight"],
            weights[f"{name}.0.bias"],
            pad0,
        )
        convolved = np.where(convolved > 0, convolved, 0.01 * convolved).astype(np.float64)
        return im2col_conv_float64(
            convolved,
            weights[f"{name}.2.weight"],
            weights[f"{name}.2.bias"],
            pad2,
        )

    out1 = sequence(values, "conv1", 0, 1)
    out2 = sequence(values, "conv2", 1, 1)
    out3 = sequence(values, "conv3", 2, 1)
    summed = out1 + out2 + out3

    out4 = sequence(summed, "conv4", 1, 1)
    out5 = sequence(summed + out4, "conv5", 1, 1)
    prediction = out5[0]
    if pass_number == 1:
        prediction = cv2.rotate(prediction, cv2.ROTATE_90_COUNTERCLOCKWISE)
    result = np.zeros(image.shape, dtype=np.float64)
    result[1:-1, 1:-1] = prediction
    return result


def numpy_float32_predict(image: object, pass_number: int) -> object:
    import cv2
    import numpy as np

    sys.path.insert(0, str(CODE_DIR))
    import nnp

    source = parse_sample_numpy(image, pass_number)
    prediction = np.asarray(nnp.forward(source), dtype=np.float32)
    if pass_number == 1:
        prediction = cv2.rotate(prediction, cv2.ROTATE_90_COUNTERCLOCKWISE)
    result = np.zeros(image.shape, dtype=np.float32)
    result[1:-1, 1:-1] = prediction
    return result.astype(np.float64)


def pytorch_predict(image: object, pass_number: int, device: str) -> object:
    import cv2
    import numpy as np
    import torch

    sys.path.insert(0, str(ROOT))
    from model.cnnp import CNNP

    torch_device = torch.device(device)
    model = CNNP().to(torch_device)
    checkpoint = torch.load(
        str(ROOT / "model_parameter" / "model_state.pth"),
        map_location=torch_device,
    )
    model.load_state_dict(checkpoint["network"])
    model.eval()

    source = parse_sample_numpy(image, pass_number)
    input_tensor = (
        torch.from_numpy(source.astype(np.float32))[None, None, :, :]
        .to(torch_device)
    )
    with torch.no_grad():
        prediction = model(input_tensor)
    prediction = prediction.squeeze().detach().cpu().numpy()
    if pass_number == 1:
        prediction = cv2.rotate(prediction, cv2.ROTATE_90_COUNTERCLOCKWISE)
    result = np.zeros(image.shape, dtype=np.float64)
    result[1:-1, 1:-1] = prediction
    return result


def target_mask(shape, pass_number: int):
    import numpy as np

    rows, cols = np.indices(shape)
    mask = ((rows + cols) & 1) == pass_number
    mask[:1, :] = False
    mask[-1:, :] = False
    mask[:, :1] = False
    mask[:, -1:] = False
    return mask


def perturbation_check(image: object, pass_number: int, predict_fn) -> tuple[bool, bool]:
    import numpy as np

    original_source = parse_sample_numpy(image, pass_number)
    original_prediction = predict_fn(image, pass_number)

    perturbation = np.asarray(image, dtype=np.float64).copy()
    rng = np.random.default_rng(20261230 + pass_number)
    mask = target_mask(perturbation.shape, pass_number)
    perturbation[mask] = rng.integers(
        0, 256, size=int(np.count_nonzero(mask)), dtype=np.uint16
    )

    perturbed_source = parse_sample_numpy(perturbation, pass_number)
    perturbed_prediction = predict_fn(perturbation, pass_number)
    mask_prediction = target_mask(image.shape, pass_number)
    input_unchanged = bool(np.array_equal(original_source, perturbed_source))
    prediction_unchanged = bool(
        np.array_equal(
            original_prediction[mask_prediction],
            perturbed_prediction[mask_prediction],
        )
    )
    return input_unchanged, prediction_unchanged


def run_child_condition(
    condition: str,
    thread_mode: str,
    output_dir: Path,
) -> dict:
    set_child_thread_environment(thread_mode)
    import numpy as np
    import torch

    if condition == "numpy_float32":
        predict_fn = lambda image, pass_number: numpy_float32_predict(image, pass_number)
    elif condition == "numpy_float64":
        predict_fn = lambda image, pass_number: numpy_float64_predict(image, pass_number)
    elif condition == "torch_cpu":
        predict_fn = lambda image, pass_number: pytorch_predict(image, pass_number, "cpu")
    elif condition == "torch_cuda":
        if not torch.cuda.is_available():
            return {"status": "skipped", "reason": "CUDA is not available"}
        predict_fn = lambda image, pass_number: pytorch_predict(image, pass_number, "cuda")
    else:
        raise ValueError(f"Unknown condition: {condition}")

    if condition.startswith("torch"):
        try:
            import torch

            if thread_mode == "1":
                torch.set_num_threads(1)
                torch.set_num_interop_threads(1)
        except Exception:
            pass

    metadata = {
        "condition": condition,
        "thread_mode": thread_mode,
        "torch_version": getattr(torch, "__version__", "not-installed"),
        "numpy_version": np.__version__,
        "blas": numpy_blas_description(),
        "device": "cuda" if condition == "torch_cuda" else "cpu",
        "perturbation": {},
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    selected_names = json.loads(os.environ.get("REPRO_CNN_IMAGES", "[]"))
    child_images = tuple(selected_names) if selected_names else IMAGE_NAMES
    passes = (
        (0,)
        if os.environ.get("REPRO_CNN_PASSES") == "0"
        else (0, 1)
    )
    image_dir = Path(os.environ.get("REPRO_CNN_IMAGE_DIR", str(IMAGE_DIR)))
    for image_name in child_images:
        image = load_image(image_dir / image_name)
        stem = image_name[:-4]
        for pass_number in passes:
            step_started = time.perf_counter()
            print(
                f"starting prediction {image_name} pass={pass_number} "
                f"condition={condition}",
                flush=True,
            )
            raw = predict_fn(image, pass_number)
            rounded = np.around(raw)
            np.save(
                output_dir / f"{stem}_pass{pass_number}_raw.npy",
                np.asarray(raw, dtype=np.float64),
            )
            np.save(
                output_dir / f"{stem}_pass{pass_number}_rounded.npy",
                np.asarray(rounded, dtype=np.float64),
            )
            input_unchanged, prediction_unchanged = perturbation_check(
                image,
                pass_number,
                predict_fn,
            )
            mask = target_mask(image.shape, pass_number)
            values = np.asarray(raw, dtype=np.float64)[mask]
            fractional = values - np.floor(values)
            metadata.setdefault("at_risk", {})[
                f"{stem}_pass{pass_number}"
            ] = {
                f"at_risk_{threshold:g}": int(
                    np.count_nonzero(np.abs(fractional - 0.5) <= threshold)
                )
                for threshold in (1e-3, 1e-4, 1e-5)
            }
            metadata["perturbation"][
                f"{stem}_pass{pass_number}"
            ] = {
                "input": input_unchanged,
                "predictions": prediction_unchanged,
            }
            print(
                f"finished prediction {image_name} pass={pass_number} "
                f"condition={condition} "
                f"seconds={time.perf_counter() - step_started:.3f}",
                flush=True,
            )

    (output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )
    return {"status": "ok", "metadata": metadata}


def launch_child(
    condition: str,
    thread_mode: str,
    report_dir: Path,
    image_names: tuple[str, ...],
) -> tuple[dict, Path]:
    condition_dir = report_dir / "predictions" / f"{condition}_threads{thread_mode}"
    child_env = os.environ.copy()
    child_env["REPRO_CNN_IMAGES"] = json.dumps(list(image_names))
    child_started = time.perf_counter()
    print(
        f"starting child {condition} threads={thread_mode}",
        flush=True,
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.repro_cnn",
            "--child-condition",
            condition,
            "--child-thread-mode",
            thread_mode,
            "--child-output",
            str(condition_dir),
        ],
        cwd=str(ROOT),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    print(
        f"finished child {condition} threads={thread_mode} "
        f"seconds={time.perf_counter() - child_started:.3f}",
        flush=True,
    )
    report_dir.mkdir(parents=True, exist_ok=True)
    child_log = report_dir / f"child_{condition}.log"
    child_log.write_text(result.stderr, encoding="utf-8")
    stderr_tail = result.stderr[-3000:]
    if result.returncode != 0:
        return {
            "status": "skipped",
            "reason": f"child process failed:\n{stderr_tail}",
        }, condition_dir
    metadata_path = condition_dir / "metadata.json"
    if not metadata_path.exists():
        return {
            "status": "skipped",
            "reason": "child process did not save metadata:\n" + stderr_tail,
        }, condition_dir
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    return {"status": "ok", "metadata": metadata}, condition_dir


def load_predictions(condition_dir: Path, image_name: str, pass_number: int):
    import numpy as np

    stem = image_name[:-4]
    raw = np.load(condition_dir / f"{stem}_pass{pass_number}_raw.npy")
    rounded = np.load(condition_dir / f"{stem}_pass{pass_number}_rounded.npy")
    return raw, rounded


def embed_with_predictions(
    image,
    message,
    predictions,
    pass_name: str,
):
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R

    marked = np.asarray(image, dtype=np.float64).copy()
    half = int(len(message) // 2)
    for pass_number in (0, 1):
        half_message = message[
            pass_number * half:(pass_number + 1) * half
        ]
        marked = R.cnn_histogram_shifting(
            marked,
            predictions[pass_number],
            half_message,
            pass_number,
            use_lsbc=False,
            lsbc_mode="mean",
        )
    return np.asarray(marked, dtype=np.float64)


def extract_with_predictions(
    marked,
    predictions,
) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(CODE_DIR))
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R
    import run_exp as X

    current = np.asarray(marked, dtype=np.float64).copy()
    extracted_by_pass = [None, None]
    for pass_number in (1, 0):
        import decode

        current, extracted = decode.decode_pass(
            current,
            predictions[pass_number],
            pass_number,
            R.calculate_complexity,
        )
        extracted_by_pass[pass_number] = extracted
    combined = np.concatenate(
        (np.asarray(extracted_by_pass[0]), np.asarray(extracted_by_pass[1]))
    )
    return np.asarray(current, dtype=np.float64), combined


def embed_one_pass_with_predictions(image, message, predictions) -> np.ndarray:
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R

    return np.asarray(
        R.cnn_histogram_shifting(
            np.asarray(image, dtype=np.float64).copy(),
            predictions[0],
            np.asarray(message, dtype=np.uint8),
            0,
            use_lsbc=False,
            lsbc_mode="mean",
        ),
        dtype=np.float64,
    )


def extract_one_pass_with_predictions(marked, predictions) -> tuple[np.ndarray, np.ndarray]:
    sys.path.insert(0, str(CODE_DIR))
    sys.path.insert(0, str(ROOT))
    import rdh_embed as R
    from decode import decode_pass

    restored, extracted = decode_pass(
        np.asarray(marked, dtype=np.float64).copy(),
        predictions[0],
        0,
        R.calculate_complexity,
    )
    return np.asarray(restored, dtype=np.float64), np.asarray(extracted)


def run_roundtrip(
    image,
    message,
    embed_predictions,
    extract_predictions,
    *,
    one_pass: bool,
) -> dict:
    try:
        if one_pass:
            marked = embed_one_pass_with_predictions(
                image,
                message,
                embed_predictions,
            )
            restored, extracted = extract_one_pass_with_predictions(
                marked,
                extract_predictions,
            )
        else:
            marked = embed_with_predictions(
                image,
                message,
                embed_predictions,
                "both",
            )
            restored, extracted = extract_with_predictions(
                marked,
                extract_predictions,
            )
        message_array = np.asarray(message).reshape(-1)
        extracted_array = np.asarray(extracted).reshape(-1)
        compared_bits = min(message_array.size, extracted_array.size)
        message_bit_errors = min(
            int(message_array.size),
            np.count_nonzero(
                message_array[:compared_bits] != extracted_array[:compared_bits]
            )
            + abs(message_array.size - extracted_array.size),
        )
        original_image = np.asarray(image)
        restored_image = np.asarray(restored)
        image_pixel_mismatches = (
            int(np.count_nonzero(restored_image != original_image))
            if restored_image.shape == original_image.shape
            else int(original_image.size)
        )
        return {
            "status": "success",
            "exact_image_recovery": bool(
                np.array_equal(restored_image, original_image)
            ),
            "exact_message_recovery": bool(
                np.array_equal(extracted_array, message_array)
            ),
            "message_bit_errors": message_bit_errors,
            "image_pixel_mismatches": image_pixel_mismatches,
        }
    except Exception as exc:
        return {
            "status": "skipped",
            "reason": f"{type(exc).__name__}: {str(exc)[:300]}",
        }


def row_base(image_name: str, payload_size: int, seed: int, metadata: dict) -> dict:
    return {
        "image": image_name,
        "payload_size": payload_size,
        "seed": seed,
        "torch_version": metadata.get("torch_version", ""),
        "numpy_version": metadata.get("numpy_version", ""),
        "blas": metadata.get("blas", ""),
        "device": metadata.get("device", ""),
        "device_a": "",
        "device_b": "",
        "pass": "",
        "condition_a": "",
        "condition_b": "",
        "direction": "",
        "metric_type": "",
        "rounded_prediction_pixel_diffs": "",
        "maximum_rounded_prediction_difference": "",
        "at_risk_1e-3": "",
        "at_risk_1e-4": "",
        "at_risk_1e-5": "",
        "perturbation_input_unchanged": "",
        "perturbation_prediction_unchanged": "",
        "exact_image_recovery": "",
        "exact_message_recovery": "",
        "status": "",
        "reason": "",
        "message_bit_errors": "",
        "image_pixel_mismatches": "",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--child-condition")
    parser.add_argument("--child-thread-mode")
    parser.add_argument("--child-output")
    parser.add_argument("--images", nargs="+")
    parser.add_argument("--payloads", nargs="+", type=int)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--quick", action="store_true")
    return parser


def resolve_run_options(args: argparse.Namespace) -> tuple[tuple[str, ...], tuple[int, ...], Path, bool]:
    if args.quick:
        return ("Lena.bmp",), (10_000,), args.out_dir or REPORT_DIR, True
    images = tuple(args.images) if args.images else IMAGE_NAMES
    payloads = tuple(args.payloads) if args.payloads else PAYLOAD_SIZES
    return images, payloads, args.out_dir or REPORT_DIR, False


def main() -> int:
    args = build_arg_parser().parse_args()

    if args.child_condition:
        run_child_condition(
            args.child_condition,
            args.child_thread_mode or "default",
            Path(args.child_output),
        )
        return 0

    import numpy as np
    import cv2
    import torch

    selected_images, selected_payloads, report_dir, quick_mode = resolve_run_options(args)
    report_dir.mkdir(parents=True, exist_ok=True)
    output_csv = report_dir / "repro_cnn.csv"

    missing_images = [
        name for name in selected_images
        if not (IMAGE_DIR / name).is_file()
    ]
    if missing_images:
        raise RuntimeError(
            "Missing standard image(s): " + ", ".join(missing_images)
        )
    if any(payload <= 0 for payload in selected_payloads):
        raise RuntimeError("Payload sizes must be positive")

    IMAGE_NAMES = selected_images
    conditions = [
        ("numpy_float32_threads1", "numpy_float32", "1"),
        ("numpy_float32_threadsdefault", "numpy_float32", "default"),
        ("numpy_float64_threads1", "numpy_float64", "1"),
        ("numpy_float64_threadsdefault", "numpy_float64", "default"),
        ("torch_cpu", "torch_cpu", "default"),
    ]
    if torch.cuda.is_available():
        conditions.append(("torch_cuda", "torch_cuda", "default"))

    children = {}
    for condition_name, condition, thread_mode in conditions:
        child_result, condition_dir = launch_child(
            condition,
            thread_mode,
            report_dir,
            selected_images,
        )
        children[condition_name] = {
            "result": child_result,
            "dir": condition_dir,
        }

    fieldnames = list(row_base("", 0, FIXED_SEED, {}))
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        for image_name in selected_images:
            image = load_image(IMAGE_DIR / image_name)
            for condition_name, child in children.items():
                child_result = child["result"]
                if child_result["status"] != "ok":
                    row = row_base(
                        image_name,
                        "",
                        FIXED_SEED,
                        child_result,
                    )
                    row.update({
                        "condition_a": condition_name,
                        "metric_type": "condition",
                        "status": "skipped",
                        "reason": child_result["reason"],
                    })
                    writer.writerow(row)
                    handle.flush()
                    continue

                metadata = child_result["metadata"]
                condition_dir = child["dir"]
                for pass_number in (0, 1):
                    at_risk_started = time.perf_counter()
                    print(
                        f"starting at-risk/perturbation {image_name} "
                        f"pass={pass_number} condition={condition_name}",
                        flush=True,
                    )
                    at_risk = metadata["at_risk"][
                        f"{image_name[:-4]}_pass{pass_number}"
                    ]
                    row = row_base(
                        image_name,
                        "",
                        FIXED_SEED,
                        metadata,
                    )
                    row.update({
                        "pass": pass_number,
                        "condition_a": condition_name,
                        "metric_type": "at_risk_and_perturbation",
                        "device": metadata["device"],
                        "device_a": metadata["device"],
                        "at_risk_1e-3": at_risk["at_risk_0.001"],
                        "at_risk_1e-4": at_risk["at_risk_0.0001"],
                        "at_risk_1e-5": at_risk["at_risk_1e-05"],
                        "perturbation_input_unchanged": metadata["perturbation"][
                            f"{image_name[:-4]}_pass{pass_number}"
                        ]["input"],
                        "perturbation_prediction_unchanged": metadata["perturbation"][
                            f"{image_name[:-4]}_pass{pass_number}"
                        ]["predictions"],
                        "status": "success",
                    })
                    writer.writerow(row)
                    handle.flush()
                    print(
                        f"finished at-risk/perturbation {image_name} "
                        f"pass={pass_number} condition={condition_name} "
                        f"seconds={time.perf_counter() - at_risk_started:.3f}",
                        flush=True,
                    )

        available_conditions = {
            name: child
            for name, child in children.items()
            if child["result"]["status"] == "ok"
        }
        pair_names = [
            ("torch_cpu", "numpy_float32_threadsdefault"),
            ("torch_cpu", "numpy_float64_threadsdefault"),
            ("numpy_float32_threads1", "numpy_float32_threadsdefault"),
            ("numpy_float64_threads1", "numpy_float64_threadsdefault"),
            ("numpy_float32_threadsdefault", "numpy_float64_threadsdefault"),
        ]
        if "torch_cuda" in available_conditions:
            pair_names.append(("torch_cpu", "torch_cuda"))
            pair_names.append(("torch_cuda", "numpy_float32_threadsdefault"))
            pair_names.append(("torch_cuda", "numpy_float64_threadsdefault"))

        sys.path.insert(0, str(CODE_DIR))
        sys.path.insert(0, str(ROOT))
        import rdh_embed as R

        for image_name in selected_images:
            image = load_image(IMAGE_DIR / image_name)
            for condition_a, condition_b in pair_names:
                if condition_a not in available_conditions or condition_b not in available_conditions:
                    continue
                child_a = available_conditions[condition_a]
                child_b = available_conditions[condition_b]
                metadata_a = child_a["result"]["metadata"]
                metadata_b = child_b["result"]["metadata"]

                predictions_a = {}
                predictions_b = {}
                pass_numbers = (0,) if quick_mode else (0, 1)
                for pass_number in pass_numbers:
                    pair_started = time.perf_counter()
                    print(
                        f"starting pair {image_name} pass={pass_number} "
                        f"{condition_a} vs {condition_b}",
                        flush=True,
                    )
                    _, rounded_a = load_predictions(
                        child_a["dir"], image_name, pass_number
                    )
                    _, rounded_b = load_predictions(
                        child_b["dir"], image_name, pass_number
                    )
                    predictions_a[pass_number] = rounded_a
                    predictions_b[pass_number] = rounded_b

                    mask = target_mask(image.shape, pass_number)
                    differences = np.abs(
                        rounded_a[mask] - rounded_b[mask]
                    )
                    row = row_base(
                        image_name,
                        "",
                        FIXED_SEED,
                        metadata_a,
                    )
                    row.update({
                        "pass": pass_number,
                        "condition_a": condition_a,
                        "condition_b": condition_b,
                        "metric_type": "rounded_prediction_pair",
                        "device_a": metadata_a["device"],
                        "device_b": metadata_b["device"],
                        "rounded_prediction_pixel_diffs": int(
                            np.count_nonzero(differences != 0)
                        ),
                        "maximum_rounded_prediction_difference": float(
                            np.max(differences) if differences.size else 0.0
                        ),
                        "status": "success",
                    })
                    writer.writerow(row)
                    handle.flush()
                    print(
                        f"finished pair {image_name} pass={pass_number} "
                        f"{condition_a} vs {condition_b} "
                        f"seconds={time.perf_counter() - pair_started:.3f}",
                        flush=True,
                    )

                for payload_size in selected_payloads:
                    rng = np.random.default_rng(FIXED_SEED + payload_size)
                    message = rng.integers(
                        0, 2, size=payload_size, dtype=np.uint8
                    )
                    for embed_condition, embed_predictions, extract_condition, extract_predictions in (
                        (condition_a, predictions_a, condition_b, predictions_b),
                        (condition_b, predictions_b, condition_a, predictions_a),
                    ):
                        row = row_base(
                            image_name,
                            payload_size,
                            FIXED_SEED + payload_size,
                            metadata_a,
                        )
                        row.update({
                            "pass": 0 if quick_mode else "both",
                            "condition_a": embed_condition,
                            "condition_b": extract_condition,
                            "direction": "embed_A_extract_B",
                            "metric_type": "roundtrip",
                            "device_a": (
                                metadata_a["device"]
                                if embed_condition == condition_a
                                else metadata_b["device"]
                            ),
                            "device_b": (
                                metadata_b["device"]
                                if embed_condition == condition_a
                                else metadata_a["device"]
                            ),
                        })
                        roundtrip_started = time.perf_counter()
                        print(
                            f"starting roundtrip {image_name} "
                            f"payload={payload_size} "
                            f"embed={embed_condition} extract={extract_condition}",
                            flush=True,
                        )
                        outcome = run_roundtrip(
                            image,
                            message,
                            embed_predictions,
                            extract_predictions,
                            one_pass=args.quick,
                        )
                        row.update(outcome)
                        writer.writerow(row)
                        handle.flush()
                        print(
                            f"finished roundtrip {image_name} "
                            f"payload={payload_size} "
                            f"embed={embed_condition} extract={extract_condition} "
                            f"seconds={time.perf_counter() - roundtrip_started:.3f}",
                            flush=True,
                        )

    print(output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
