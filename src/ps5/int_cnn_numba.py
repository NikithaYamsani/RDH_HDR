"""Default Numba int64 CNNP backend; see int_cnn_numpy for the reference."""

import numpy as np
from numba import njit, prange

from src.ps5.int_cnn_numpy import (
    ACTIVATION_SCALE,
    load_integer_weights,
    make_input,
    round_divide_half_up,
)


@njit(inline="always")
def _round_divide_half_up_scalar(value: np.int64, denominator: np.int64) -> np.int64:
    return (2 * value + denominator) // (2 * denominator)


@njit(parallel=True, cache=True)
def _conv2d_q12(
    image: np.ndarray,
    weights: np.ndarray,
    bias: np.ndarray,
    padding: int,
) -> np.ndarray:
    channels, height, width = image.shape
    outputs, _, kernel_height, kernel_width = weights.shape
    output_height = height + 2 * padding - kernel_height + 1
    output_width = width + 2 * padding - kernel_width + 1
    output = np.empty((outputs, output_height, output_width), dtype=np.int64)
    spatial = output_height * output_width

    for flat_index in prange(outputs * spatial):
        output_channel = flat_index // spatial
        position = flat_index - output_channel * spatial
        output_row = position // output_width
        output_col = position - output_row * output_width
        accumulator = np.int64(0)
        for input_channel in range(channels):
            for kernel_row in range(kernel_height):
                input_row = output_row + kernel_row - padding
                if 0 <= input_row < height:
                    for kernel_col in range(kernel_width):
                        input_col = output_col + kernel_col - padding
                        if 0 <= input_col < width:
                            accumulator += (
                                image[input_channel, input_row, input_col]
                                * np.int64(
                                    weights[
                                        output_channel,
                                        input_channel,
                                        kernel_row,
                                        kernel_col,
                                    ]
                                )
                            )
        accumulator += bias[output_channel]
        output[output_channel, output_row, output_col] = (
            _round_divide_half_up_scalar(accumulator, np.int64(1 << 14))
        )
    return output


@njit(parallel=True, cache=True)
def _leaky_relu_q12(values: np.ndarray) -> np.ndarray:
    output = np.empty_like(values)
    for index in prange(values.size):
        value = values.flat[index]
        if value < 0:
            output.flat[index] = _round_divide_half_up_scalar(
                value,
                np.int64(100),
            )
        else:
            output.flat[index] = value
    return output


@njit(cache=True)
def _sequence(
    values: np.ndarray,
    weight0: np.ndarray,
    bias0: np.ndarray,
    weight2: np.ndarray,
    bias2: np.ndarray,
    first_padding: int,
) -> np.ndarray:
    first = _conv2d_q12(values, weight0, bias0, first_padding)
    first = _leaky_relu_q12(first)
    return _conv2d_q12(first, weight2, bias2, 1)


@njit(parallel=True, cache=True)
def _add_arrays(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    output = np.empty_like(left)
    for index in prange(left.size):
        output.flat[index] = left.flat[index] + right.flat[index]
    return output


@njit(parallel=True, cache=True)
def _add_three_arrays(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
) -> np.ndarray:
    output = np.empty_like(first)
    for index in prange(first.size):
        output.flat[index] = (
            first.flat[index] + second.flat[index] + third.flat[index]
        )
    return output


@njit(cache=True)
def _forward_source(
    source: np.ndarray,
    weights: tuple,
    biases: tuple,
) -> np.ndarray:
    values = source[None, :, :]
    branch1 = _sequence(
        values,
        weights[0],
        biases[0],
        weights[1],
        biases[1],
        0,
    )
    branch2 = _sequence(
        values,
        weights[2],
        biases[2],
        weights[3],
        biases[3],
        1,
    )
    branch3 = _sequence(
        values,
        weights[4],
        biases[4],
        weights[5],
        biases[5],
        2,
    )
    summed = _add_three_arrays(branch1, branch2, branch3)
    branch4 = _sequence(
        summed,
        weights[6],
        biases[6],
        weights[7],
        biases[7],
        1,
    )
    summed_with_branch4 = _add_arrays(summed, branch4)
    return _sequence(
        summed_with_branch4,
        weights[8],
        biases[8],
        weights[9],
        biases[9],
        1,
    )[0]


def _parameter_tuples(
    integer_weights: dict[str, np.ndarray],
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    names = (
        "conv1.0",
        "conv1.2",
        "conv2.0",
        "conv2.2",
        "conv3.0",
        "conv3.2",
        "conv4.0",
        "conv4.2",
        "conv5.0",
        "conv5.2",
    )
    weights = tuple(integer_weights[f"{name}.weight"] for name in names)
    biases = tuple(integer_weights[f"{name}.bias"] for name in names)
    return weights, biases


def forward_q12_numba(
    image: np.ndarray,
    pass_number: int,
    integer_weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    if integer_weights is None:
        integer_weights = load_integer_weights()
    weights, biases = _parameter_tuples(integer_weights)
    source = np.ascontiguousarray(make_input(image, pass_number))
    return _forward_source(source, weights, biases)


def _rounded_result(
    image: np.ndarray,
    pass_number: int,
    fixed_prediction: np.ndarray,
) -> np.ndarray:
    rounded = round_divide_half_up(fixed_prediction, ACTIVATION_SCALE)
    if pass_number == 1:
        rounded = np.rot90(rounded, k=1)
    result = np.zeros(image.shape, dtype=np.int64)
    result[1:-1, 1:-1] = rounded
    return result


def predict_numba(
    image: np.ndarray,
    pass_number: int,
    integer_weights: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    image = np.asarray(image)
    fixed_prediction = forward_q12_numba(image, pass_number, integer_weights)
    return _rounded_result(image, pass_number, fixed_prediction)


def predict_numba_tiled(
    image: np.ndarray,
    pass_number: int,
    integer_weights: dict[str, np.ndarray] | None = None,
    *,
    tile_shape: tuple[int, int] = (128, 128),
) -> np.ndarray:
    """Predict in output tiles with the 17x17 receptive field's 8-pixel halo.

    Output coordinates are shifted by one input pixel by the first
    valid convolution, so each tile's source crop is [row-7, row_end+9)
    and similarly for columns. Crops are clipped only at image borders;
    each convolution retains its original zero-padding rule there.
    """
    image = np.asarray(image)
    if len(tile_shape) != 2 or min(tile_shape) <= 0:
        raise ValueError(f"tile_shape must contain two positive sizes: {tile_shape}")
    if integer_weights is None:
        integer_weights = load_integer_weights()
    weights, biases = _parameter_tuples(integer_weights)
    source = np.ascontiguousarray(make_input(image, pass_number))
    output_height, output_width = source.shape[0] - 2, source.shape[1] - 2
    fixed_prediction = np.empty(
        (output_height, output_width),
        dtype=np.int64,
    )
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
            source_tile = np.ascontiguousarray(
                source[
                    source_row_start:source_row_end,
                    source_col_start:source_col_end,
                ]
            )
            tile_output = _forward_source(source_tile, weights, biases)
            fixed_prediction[row_start:row_end, col_start:col_end] = (
                tile_output[
                    local_row_start:local_row_end,
                    local_col_start:local_col_end,
                ]
            )

    return _rounded_result(image, pass_number, fixed_prediction)


predict_int64 = predict_numba
predict_int64_tiled = predict_numba_tiled
