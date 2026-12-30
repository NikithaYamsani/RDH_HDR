"""Predictor dispatch for uint16 HDR carrier processing."""

from __future__ import annotations

import numpy as np

from .integer_predictor import embeddable_coordinates, predict_four_orthogonal


CNN_BIAS_BITS = 8
CNN_BIAS_MAX = (1 << CNN_BIAS_BITS) - 1


def _raw_cnn_mapped_prediction(carrier: np.ndarray, parity: int) -> np.ndarray:
    from src.ps5.hdr_cnn import forward_hdr_q12_numba
    from src.ps5.int_cnn_numpy import ACTIVATION_SCALE

    q12 = forward_hdr_q12_numba(carrier, parity)
    prediction = np.zeros(carrier.shape, dtype=np.int64)
    prediction[1:-1, 1:-1] = np.floor_divide(
        q12 * 257 + 2048,
        ACTIVATION_SCALE,
    )
    return prediction


def cnn_bias_from_cover(
    carrier: np.ndarray,
    raw_prediction: np.ndarray,
    parity: int,
) -> int:
    coordinates = embeddable_coordinates(carrier.shape, parity)
    rows, cols = coordinates.T
    signed_errors = (
        raw_prediction[rows, cols].astype(np.int64)
        - carrier[rows, cols].astype(np.int64)
    )
    median = float(np.median(signed_errors))
    rounded = int(np.floor(abs(median) + 0.5))
    bias = rounded if median >= 0 else -rounded
    return int(np.clip(bias, 0, CNN_BIAS_MAX))


def confidence_scores_uint16(
    carrier: np.ndarray,
    parity: int = 0,
) -> np.ndarray:
    """Return unbiased CNN/four-neighbour disagreement for embeddable pixels."""
    if carrier.dtype != np.uint16 or carrier.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional uint16 array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")

    coordinates = embeddable_coordinates(carrier.shape, parity)
    if coordinates.size == 0:
        return np.empty(0, dtype=np.int64)

    from src.ps5.hdr_cnn import predict_hdr_numba_raw

    cnn_prediction = predict_hdr_numba_raw(carrier, pass_number=parity)
    four_prediction = predict_four_orthogonal(carrier)
    rows, cols = coordinates.T
    cnn_values = cnn_prediction[rows, cols].astype(np.int64)
    four_values = four_prediction[rows, cols].astype(np.int64)
    return np.abs(cnn_values - four_values)


def predict_uint16(
    carrier: np.ndarray,
    *,
    predictor: str = "four",
    parity: int = 0,
    cnn_bias: int | None = None,
) -> tuple[np.ndarray, int | None]:
    """Return a full-size prediction and its CNN bias byte, if applicable."""
    if carrier.dtype != np.uint16 or carrier.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional uint16 array")
    if parity not in (0, 1):
        raise ValueError("Parity must be 0 or 1")
    if predictor == "four":
        if cnn_bias is not None:
            raise ValueError("cnn_bias is only valid with predictor='cnn'")
        return predict_four_orthogonal(carrier), None
    if predictor != "cnn":
        raise ValueError("Predictor must be 'four' or 'cnn'")

    raw_prediction = _raw_cnn_mapped_prediction(carrier, parity)
    bias = cnn_bias_from_cover(carrier, raw_prediction, parity) if cnn_bias is None else cnn_bias
    if not isinstance(bias, (int, np.integer)) or not 0 <= int(bias) <= CNN_BIAS_MAX:
        raise ValueError(f"CNN bias must be an integer in [0, {CNN_BIAS_MAX}]")
    corrected = np.zeros(carrier.shape, dtype=np.uint16)
    corrected[1:-1, 1:-1] = np.clip(
        raw_prediction[1:-1, 1:-1] - int(bias),
        0,
        65535,
    ).astype(np.uint16)
    return corrected, int(bias)
