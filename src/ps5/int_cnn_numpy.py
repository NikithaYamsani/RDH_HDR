"""NumPy int64 reference inference for the CNNP predictor."""

from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
INTEGER_WEIGHTS_PATH = Path(__file__).with_name("cnnp_int_q14_q12.npz")
WEIGHT_SCALE = 1 << 14
ACTIVATION_SCALE = 1 << 12
SPATIAL_TILE_SIZE = 4096


def load_integer_weights(path: Path = INTEGER_WEIGHTS_PATH) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        weights = {name: archive[name] for name in archive.files}
    for name, value in weights.items():
        expected_dtype = np.int16 if name.endswith(".weight") else np.int64
        if value.dtype != expected_dtype:
            raise TypeError(f"{name} has dtype {value.dtype}; expected {expected_dtype}")
    return weights


def make_input(image: np.ndarray, pass_number: int) -> np.ndarray:
    image = np.asarray(image)
    if image.ndim != 2 or image.size == 0:
        raise ValueError(f"Expected a non-empty 2-D grayscale image; got {image.shape}")
    if pass_number not in (0, 1):
        raise ValueError(f"pass_number must be 0 or 1; got {pass_number}")
    if not np.issubdtype(image.dtype, np.integer):
        raise TypeError(f"Expected integer grayscale pixels; got {image.dtype}")
    if np.any(image < 0) or np.any(image > 255):
        raise ValueError("Grayscale pixels must be in [0, 255]")

    image = image.astype(np.int64, copy=False)
    source = np.zeros(image.shape, dtype=np.int64)
    rows, cols = np.indices(image.shape)
    targets = (
        (rows > 0)
        & (rows < image.shape[0] - 1)
        & (cols > 0)
        & (cols < image.shape[1] - 1)
        & (((rows + cols) & 1) == pass_number)
    )
    source[rows[targets] - 1, cols[targets]] = image[rows[targets] - 1, cols[targets]]
    source[rows[targets] + 1, cols[targets]] = image[rows[targets] + 1, cols[targets]]
    source[rows[targets], cols[targets] - 1] = image[rows[targets], cols[targets] - 1]
    source[rows[targets], cols[targets] + 1] = image[rows[targets], cols[targets] + 1]
    if pass_number == 1:
        source = np.rot90(source, k=3)
    return source * ACTIVATION_SCALE


def round_divide_half_up(values: np.ndarray, denominator: int) -> np.ndarray:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    values = np.asarray(values, dtype=np.int64)
    return np.floor_divide(2 * values + denominator, 2 * denominator)


def _conv2d_q12(
    image: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    padding: int,
) -> np.ndarray:
    image = np.asarray(image, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.int64)
    bias = np.asarray(bias, dtype=np.int64)
    if image.ndim != 3 or weights.ndim != 4:
        raise ValueError("Convolution expects CHW input and OIHW weights")
    if weights.shape[1] != image.shape[0] or bias.shape != (weights.shape[0],):
        raise ValueError("Convolution input, weights, and bias shapes do not match")
    if padding < 0:
        raise ValueError("padding must be non-negative")

    channels, height, width = image.shape
    outputs, _, kernel_height, kernel_width = weights.shape
    padded = np.pad(
        image,
        ((0, 0), (padding, padding), (padding, padding)),
        mode="constant",
    )
    output_height = padded.shape[1] - kernel_height + 1
    output_width = padded.shape[2] - kernel_width + 1
    spatial_size = output_height * output_width
    windows = np.lib.stride_tricks.sliding_window_view(
        padded,
        (kernel_height, kernel_width),
        axis=(1, 2),
    )
    weight_matrix = weights.reshape(outputs, channels * kernel_height * kernel_width)
    output = np.empty((outputs, spatial_size), dtype=np.int64)

    for start in range(0, spatial_size, SPATIAL_TILE_SIZE):
        end = min(start + SPATIAL_TILE_SIZE, spatial_size)
        flat_indices = np.arange(start, end)
        row_indices, col_indices = np.divmod(flat_indices, output_width)
        patches = windows[:, row_indices, col_indices, :, :]
        columns = patches.transpose(0, 2, 3, 1).reshape(
            channels * kernel_height * kernel_width,
            end - start,
        )
        accumulator = weight_matrix @ columns
        accumulator += bias[:, None]
        output[:, start:end] = round_divide_half_up(
            accumulator,
            WEIGHT_SCALE,
        )

    return output.reshape(outputs, output_height, output_width)


def _leaky_relu_q12(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.int64)
    result = values.copy()
    negative = values < 0
    result[negative] = round_divide_half_up(values[negative], 100)
    return result


def _sequence(
    values: np.ndarray,
    weights: dict[str, np.ndarray],
    name: str,
    first_padding: int,
) -> np.ndarray:
    first = _conv2d_q12(
        values,
        weights[f"{name}.0.weight"],
        weights[f"{name}.0.bias"],
        first_padding,
    )
    first = _leaky_relu_q12(first)
    return _conv2d_q12(
        first,
        weights[f"{name}.2.weight"],
        weights[f"{name}.2.bias"],
        1,
    )


def forward_q12(
    image: np.ndarray,
    pass_number: int,
    weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    if weights is None:
        weights = load_integer_weights()
    source = make_input(image, pass_number)
    branch1 = _sequence(source[None, :, :], weights, "conv1", 0)
    branch2 = _sequence(source[None, :, :], weights, "conv2", 1)
    branch3 = _sequence(source[None, :, :], weights, "conv3", 2)
    summed = branch1 + branch2 + branch3
    branch4 = _sequence(summed, weights, "conv4", 1)
    return _sequence(summed + branch4, weights, "conv5", 1)[0]


def forward_q12_tiled(
    image: np.ndarray,
    pass_number: int,
    weights: dict[str, np.ndarray] | None = None,
    *,
    tile_shape: tuple[int, int] = (128, 128),
) -> np.ndarray:
    if len(tile_shape) != 2 or min(tile_shape) <= 0:
        raise ValueError(f"tile_shape must contain two positive sizes: {tile_shape}")
    if weights is None:
        weights = load_integer_weights()
    source = make_input(image, pass_number)
    output_height, output_width = source.shape[0] - 2, source.shape[1] - 2
    output = np.empty((output_height, output_width), dtype=np.int64)
    tile_height, tile_width = tile_shape

    for row_start in range(0, output_height, tile_height):
        row_end = min(row_start + tile_height, output_height)
        source_row_start = max(0, row_start - 7)
        source_row_end = min(source.shape[0], row_end + 9)
        local_row_start = row_start - source_row_start
        local_row_end = row_end - source_row_start
        for col_start in range(0, output_width, tile_width):
            col_end = min(col_start + tile_width, output_width)
            source_col_start = max(0, col_start - 7)
            source_col_end = min(source.shape[1], col_end + 9)
            local_col_start = col_start - source_col_start
            local_col_end = col_end - source_col_start
            source_tile = source[
                source_row_start:source_row_end,
                source_col_start:source_col_end,
            ]
            values = source_tile[None, :, :]
            branch1 = _sequence(values, weights, "conv1", 0)
            branch2 = _sequence(values, weights, "conv2", 1)
            branch3 = _sequence(values, weights, "conv3", 2)
            summed = branch1 + branch2 + branch3
            branch4 = _sequence(summed, weights, "conv4", 1)
            tile_output = _sequence(summed + branch4, weights, "conv5", 1)[0]
            output[row_start:row_end, col_start:col_end] = tile_output[
                local_row_start:local_row_end,
                local_col_start:local_col_end,
            ]

    return output


def predict_int64(
    image: np.ndarray,
    pass_number: int,
    weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    image = np.asarray(image)
    fixed_prediction = forward_q12(image, pass_number, weights)
    rounded = round_divide_half_up(fixed_prediction, ACTIVATION_SCALE)
    if pass_number == 1:
        rounded = np.rot90(rounded, k=1)
    result = np.zeros(image.shape, dtype=np.int64)
    result[1:-1, 1:-1] = rounded
    return result


def predict_int64_tiled(
    image: np.ndarray,
    pass_number: int,
    weights: dict[str, np.ndarray] | None = None,
    *,
    tile_shape: tuple[int, int] = (128, 128),
) -> np.ndarray:
    image = np.asarray(image)
    fixed_prediction = forward_q12_tiled(
        image,
        pass_number,
        weights,
        tile_shape=tile_shape,
    )
    rounded = round_divide_half_up(fixed_prediction, ACTIVATION_SCALE)
    if pass_number == 1:
        rounded = np.rot90(rounded, k=1)
    result = np.zeros(image.shape, dtype=np.int64)
    result[1:-1, 1:-1] = rounded
    return result
