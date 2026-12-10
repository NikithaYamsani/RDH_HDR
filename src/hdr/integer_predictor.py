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


def _enc_complexity_grid(carrier: np.ndarray) -> np.ndarray:
    """Compute ENC complexity for every interior center with shifted array views."""
    if carrier.ndim != 2 or carrier.dtype != np.uint16:
        raise ValueError("Carrier must be a two-dimensional uint16 array")
    height, width = carrier.shape
    if height < 3 or width < 3:
        return np.empty((max(height - 2, 0), max(width - 2, 0)), dtype=np.float64)

    image = carrier.astype(np.float64)
    left = image[1:-1, :-2]
    up = image[:-2, 1:-1]
    right = image[1:-1, 2:]
    down = image[2:, 1:-1]
    c0 = np.abs(left - up)
    c0 += np.abs(up - right)
    c0 += np.abs(right - down)
    c0 += np.abs(down - left)
    c0 *= 0.25

    offsets = (
        (-1, 0), (1, 0), (0, -1), (0, 1),
        (-1, -2), (-1, 2), (1, -2), (1, 2),
        (-2, -1), (-2, 1), (2, -1), (2, 1),
    )
    total = np.zeros((height - 2, width - 2), dtype=np.float64)
    total_squares = np.zeros_like(total)
    sample_count = np.zeros(total.shape, dtype=np.uint8)
    for row_offset, col_offset in offsets:
        row_start = max(1, -row_offset)
        row_end = min(height - 1, height - row_offset)
        col_start = max(1, -col_offset)
        col_end = min(width - 1, width - col_offset)
        center_rows = slice(row_start - 1, row_end - 1)
        center_cols = slice(col_start - 1, col_end - 1)
        values = image[
            row_start + row_offset:row_end + row_offset,
            col_start + col_offset:col_end + col_offset,
        ]
        total[center_rows, center_cols] += values
        total_squares[center_rows, center_cols] += values * values
        sample_count[center_rows, center_cols] += 1

    mean = np.divide(
        total,
        sample_count,
        out=np.zeros_like(total),
        where=sample_count > 0,
    )
    variance = np.divide(
        total_squares, sample_count, out=np.zeros_like(total_squares), where=sample_count > 0
    ) - mean * mean
    sigma12 = np.sqrt(np.maximum(variance, 0.0))
    return c0 + 0.5 * sigma12


def enc_complexity(carrier: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Return ENC complexity scores using only opposite-checkerboard samples."""
    coordinates = np.asarray(coordinates)
    if coordinates.ndim != 2 or coordinates.shape[1] != 2:
        raise ValueError("Coordinates must have shape (n, 2)")
    grid = _enc_complexity_grid(carrier)
    if coordinates.size == 0:
        return np.empty(0, dtype=np.float64)
    rows = coordinates[:, 0].astype(np.intp, copy=False)
    cols = coordinates[:, 1].astype(np.intp, copy=False)
    height, width = carrier.shape
    if np.any(rows < 1) or np.any(rows >= height - 1):
        raise ValueError("Coordinate rows must be interior pixels")
    if np.any(cols < 1) or np.any(cols >= width - 1):
        raise ValueError("Coordinate columns must be interior pixels")
    return grid[rows - 1, cols - 1]


def enc_order(carrier: np.ndarray, coordinates: np.ndarray) -> np.ndarray:
    """Return coordinate indices sorted by ENC complexity, then raster index."""
    complexity = enc_complexity(carrier, coordinates)
    raster_indices = np.arange(complexity.size, dtype=np.int64)
    return np.lexsort((raster_indices, complexity))
