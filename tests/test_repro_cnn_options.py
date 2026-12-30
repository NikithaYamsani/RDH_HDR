from pathlib import Path

import numpy as np

from experiments.repro_cnn import (
    REPORT_DIR,
    build_arg_parser,
    parse_sample_numpy,
    resolve_run_options,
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
