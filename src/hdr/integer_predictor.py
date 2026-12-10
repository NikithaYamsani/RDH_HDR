from __future__ import annotations

import numpy as np


def predict_four_orthogonal(carrier: np.ndarray) -> np.ndarray:
    """Baseline integer predictor using only left, right, up, and down neighbors."""
    if carrier.ndim != 2:
        raise ValueError("Carrier must be a two-dimensional array")
    if carrier.dtype != np.uint16:
        raise ValueError("Carrier must use uint16")

    prediction = np.zeros(carrier.shape, dtype=np.uint16)
    height, width = carrier.shape
    if height >= 3 and width >= 3:
        left = carrier[1:-1, :-2].astype(np.uint32)
        right = carrier[1:-1, 2:].astype(np.uint32)
        up = carrier[:-2, 1:-1].astype(np.uint32)
        down = carrier[2:, 1:-1].astype(np.uint32)
        prediction[1:-1, 1:-1] = ((left + right + up + down) // 4).astype(np.uint16)
    return prediction


def embeddable_coordinates(shape: tuple[int, int], parity: int) -> list[tuple[int, int]]:
    height, width = shape
    if height < 3 or width < 3:
        return np.empty((0, 2), dtype=np.int32)
    rows = np.arange(1, height - 1, dtype=np.int32)
    cols = np.arange(1, width - 1, dtype=np.int32)
    parity_mask = ((rows[:, None] + cols[None, :]) & 1) == parity
    row_indices, col_indices = np.nonzero(parity_mask)
    coordinates = np.empty((row_indices.size, 2), dtype=np.int32)
    coordinates[:, 0] = row_indices + 1
    coordinates[:, 1] = col_indices + 1
    return coordinates
