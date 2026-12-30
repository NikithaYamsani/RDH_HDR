from pathlib import Path
import os
import subprocess
import sys

import numpy as np
import cv2

import experiments.repro_cnn as repro_cnn
from experiments.repro_cnn import (
    IMAGE_DIR,
    REPORT_DIR,
    build_arg_parser,
    load_image,
    numpy_blas_description,
    numpy_float32_predict,
    parse_sample_numpy,
    pytorch_predict,
    resolve_run_options,
    run_roundtrip,
)


def test_repro_cnn_option_defaults_and_quick():
    parser = build_arg_parser()
    default_args = parser.parse_args([])
    images, payloads, out_dir, quick = resolve_run_options(default_args)
    assert images == ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")
    assert payloads == (10_000, 100_000)
    assert out_dir == REPORT_DIR
    assert quick is False

    quick_args = parser.parse_args(["--quick"])
    images, payloads, out_dir, quick = resolve_run_options(quick_args)
    assert images == ("Lena.bmp",)
    assert payloads == (10_000,)
    assert out_dir == REPORT_DIR
    assert quick is True


def test_repro_cnn_custom_options():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--images", "Peppers.bmp",
        "--payloads", "10000", "50000",
        "--out-dir", "reports/custom",
    ])
    images, payloads, out_dir, quick = resolve_run_options(args)
    assert images == ("Peppers.bmp",)
    assert payloads == (10_000, 50_000)
    assert out_dir == Path("reports/custom")
    assert quick is False


def test_vectorized_parse_sample_matches_original_loop():
    image = np.arange(512 * 512, dtype=np.uint16).reshape(512, 512).astype(np.float64)
    for pass_number in (0, 1):
        original = np.zeros(image.shape, dtype=image.dtype)
        for row in range(1, image.shape[0] - 1):
            for col in range(1, image.shape[1] - 1):
                if (row + col) % 2 == pass_number:
                    original[row - 1, col] = image[row - 1, col]
                    original[row + 1, col] = image[row + 1, col]
                    original[row, col - 1] = image[row, col - 1]
                    original[row, col + 1] = image[row, col + 1]
        import cv2
        if pass_number == 1:
            original = cv2.rotate(original, cv2.ROTATE_90_CLOCKWISE)
        vectorized = parse_sample_numpy(image, pass_number)
        assert np.array_equal(vectorized, original)


def test_numpy_blas_description_is_safe_and_prints(capsys):
    description = numpy_blas_description()
    assert isinstance(description, str)
    assert description
    assert "BLAS:" in capsys.readouterr().out


def test_tiny_torch_cpu_child_exits_zero(tmp_path):
    image_dir = tmp_path / "images"
    image_dir.mkdir()
    tiny = np.full((32, 32), 128, dtype=np.uint8)
    cv2.imwrite(str(image_dir / "tiny.bmp"), tiny)

    child_output = tmp_path / "child_output"
    env = os.environ.copy()
    env["REPRO_CNN_ALLOW_TINY"] = "1"
    env["REPRO_CNN_PASSES"] = "0"
    env["REPRO_CNN_IMAGES"] = '["tiny.bmp"]'
    env["REPRO_CNN_IMAGE_DIR"] = str(image_dir)
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.repro_cnn",
            "--child-condition",
            "torch_cpu",
            "--child-thread-mode",
            "default",
            "--child-output",
            str(child_output),
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_tiny_one_pass_torch_to_numpy_roundtrip_is_not_skipped():
    image = load_image(IMAGE_DIR / "Lena.bmp")
    message = np.random.default_rng(42).integers(0, 2, size=100, dtype=np.uint8)
    torch_prediction = np.around(pytorch_predict(image, 0, "cpu"))
    numpy_prediction = np.around(numpy_float32_predict(image, 0))

    outcome = run_roundtrip(
        image,
        message,
        {0: torch_prediction},
        {0: numpy_prediction},
        one_pass=True,
    )

    assert outcome["status"] != "skipped", outcome.get("reason", "")
    assert outcome["message_bit_errors"] == 0
    assert outcome["image_pixel_mismatches"] == 0


def test_roundtrip_reports_mismatch_counts(monkeypatch):
    image = np.zeros((2, 2), dtype=np.float64)
    restored = image.copy()
    restored[0, 0] = 1
    restored[1, 1] = 1
    extracted = np.array([1, 1, 0], dtype=np.uint8)
    monkeypatch.setattr(
        repro_cnn,
        "embed_one_pass_with_predictions",
        lambda image, message, predictions: image.copy(),
    )
    monkeypatch.setattr(
        repro_cnn,
        "extract_one_pass_with_predictions",
        lambda marked, predictions: (restored, extracted),
    )

    outcome = run_roundtrip(
        image,
        np.array([0, 1, 1, 0], dtype=np.uint8),
        {0: np.zeros_like(image)},
        {0: np.zeros_like(image)},
        one_pass=True,
    )

    assert outcome["message_bit_errors"] == 3
    assert outcome["image_pixel_mismatches"] == 2
