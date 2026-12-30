import hashlib
from pathlib import Path

import numpy as np
import torch

from src.ps5.int_cnn_numpy import (
    INTEGER_WEIGHTS_PATH,
    WEIGHT_SCALE,
    _conv2d_q12,
    load_integer_weights,
    round_divide_half_up,
)


ROOT = Path(__file__).resolve().parents[2]
BIAS_SCALE = (1 << 12) * WEIGHT_SCALE


def _quantize_source(value: np.ndarray, scale: int, dtype: np.dtype) -> np.ndarray:
    return np.rint(value.astype(np.float64) * scale).astype(dtype)


def test_integer_weight_artifact_matches_both_float_sources_and_hash():
    checkpoint = torch.load(
        ROOT / "model_parameter" / "model_state.pth",
        map_location="cpu",
        weights_only=True,
    )["network"]
    numpy_source = np.load(ROOT / "code" / "cnnp_weights.npz", allow_pickle=False)
    integer_weights = load_integer_weights()
    assert set(checkpoint) == set(numpy_source.files) == set(integer_weights)

    for name in numpy_source.files:
        is_weight = name.endswith(".weight")
        scale = WEIGHT_SCALE if is_weight else BIAS_SCALE
        dtype = np.int16 if is_weight else np.int64
        from_numpy = _quantize_source(numpy_source[name], scale, dtype)
        from_torch = _quantize_source(
            checkpoint[name].detach().cpu().numpy(),
            scale,
            dtype,
        )
        assert np.array_equal(from_numpy, from_torch), name
        assert np.array_equal(from_numpy, integer_weights[name]), name

    digest_file = INTEGER_WEIGHTS_PATH.with_suffix(
        INTEGER_WEIGHTS_PATH.suffix + ".sha256"
    )
    expected_hash = digest_file.read_text(encoding="ascii").split()[0]
    actual_hash = hashlib.sha256(INTEGER_WEIGHTS_PATH.read_bytes()).hexdigest()
    assert actual_hash == expected_hash


def test_int64_convolution_and_signed_half_up_rounding():
    q12 = 1 << 12
    image = np.array([[[1, 2], [3, 4]]], dtype=np.int64) * q12
    weights = np.array([[[[1, -1], [1, 0]]]], dtype=np.int16) * WEIGHT_SCALE
    output = _conv2d_q12(
        image,
        weights,
        np.array([0], dtype=np.int64),
        padding=0,
    )
    assert output.dtype == np.int64
    assert output.tolist() == [[[2 * q12]]]

    half_steps = np.array([q12 // 2, -(q12 // 2)], dtype=np.int64)
    assert round_divide_half_up(half_steps, q12).tolist() == [1, 0]
