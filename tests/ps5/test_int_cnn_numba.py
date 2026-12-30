import os
from pathlib import Path
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import numba

from src.ps5.int_cnn_numpy import predict_int64 as predict_numpy
from src.ps5.int_cnn_numba import predict_numba, predict_numba_tiled


ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "standard_test_images"
IMAGE_NAMES = ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")


def _read_image(name: str) -> np.ndarray:
    image = cv2.imread(str(IMAGE_DIR / name), cv2.IMREAD_GRAYSCALE)
    assert image is not None and image.shape == (512, 512), name
    return image


def test_numba_matches_numpy_reference_on_all_images_and_passes():
    numba.set_num_threads(min(4, numba.config.NUMBA_NUM_THREADS))
    for image_name in IMAGE_NAMES:
        image = _read_image(image_name)
        for pass_number in (0, 1):
            expected = predict_numpy(image, pass_number)
            actual = predict_numba(image, pass_number)
            assert actual.dtype == np.int64
            assert np.array_equal(actual, expected), (image_name, pass_number)


def test_numba_tiled_matches_untiled_on_512_image_both_passes():
    image = _read_image("Lena.bmp")
    for pass_number in (0, 1):
        untiled = predict_numba(image, pass_number)
        tiled = predict_numba_tiled(
            image,
            pass_number,
            tile_shape=(128, 128),
        )
        assert np.array_equal(tiled, untiled), pass_number


def test_numba_process_output_matches_across_thread_settings():
    child_code = r"""
import os
import sys
import cv2
import numpy as np
import numba
from src.ps5.int_cnn_numba import predict_numba
threads = int(os.environ["NUMBA_NUM_THREADS"])
numba.set_num_threads(threads)
arrays = {"numba_threads": np.array([numba.get_num_threads()], dtype=np.int64)}
for image_name in ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp"):
    image = cv2.imread(os.path.join(sys.argv[1], image_name), cv2.IMREAD_GRAYSCALE)
    for pass_number in (0, 1):
        arrays[f"{image_name}_{pass_number}"] = predict_numba(image, pass_number)
np.savez(sys.argv[2], **arrays)
"""
    with tempfile.TemporaryDirectory(prefix="ps5-numba-test-") as temp_dir:
        paths = []
        for thread_count in (1, 4):
            output_path = Path(temp_dir) / f"predictions_{thread_count}.npz"
            environment = os.environ.copy()
            environment["OPENBLAS_NUM_THREADS"] = str(thread_count)
            environment["NUMBA_NUM_THREADS"] = str(thread_count)
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    child_code,
                    str(IMAGE_DIR),
                    str(output_path),
                ],
                cwd=str(ROOT),
                env=environment,
                capture_output=True,
                text=True,
                timeout=300,
            )
            assert result.returncode == 0, result.stderr[-3000:]
            paths.append(output_path)

        with np.load(paths[0], allow_pickle=False) as one, np.load(
            paths[1],
            allow_pickle=False,
        ) as four:
            assert int(one["numba_threads"][0]) == 1
            assert int(four["numba_threads"][0]) == 4
            for image_name in IMAGE_NAMES:
                for pass_number in (0, 1):
                    name = f"{image_name}_{pass_number}"
                    assert np.array_equal(one[name], four[name]), name
