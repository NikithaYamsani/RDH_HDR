import numpy as np
import pytest

from src.hdr.ordered_map import map_bits, inverse_map_bits
from src.hdr.bitcast import float_to_bits


@pytest.mark.parametrize(
    ("dtype", "uint_dtype", "patterns"),
    [
        ("float16", np.uint16, [0x8000, 0x0000, 0x0001, 0x8001, 0x7C00, 0xFC00, 0x7FFF]),
        ("float32", np.uint32, [0x80000000, 0x00000000, 0x00000001, 0x80000001,
                                0x7F800000, 0xFF800000, 0x7FC12345]),
    ],
)
def test_ordered_map_round_trip(dtype, uint_dtype, patterns):
    original = np.array(patterns, dtype=uint_dtype)
    mapped = map_bits(original, dtype)
    recovered = inverse_map_bits(mapped, dtype)
    assert np.array_equal(recovered, original)


@pytest.mark.parametrize(
    ("dtype", "patterns"),
    [
        ("float16", np.array([0x8001, 0x8000, 0x0000, 0x0001, 0x7C00], dtype=np.uint16)),
        ("float32", np.array([0x80000001, 0x80000000, 0x00000000, 0x00000001, 0x7F800000], dtype=np.uint32)),
    ],
)
def test_mapped_values_follow_numerical_order(dtype, patterns):
    values = patterns.view(np.dtype(dtype))
    valid = ~np.isnan(values)
    values = values[valid]
    order = np.argsort(values)
    mapped = map_bits(patterns, dtype)
    mapped_valid = mapped[valid]
    assert np.all(mapped_valid[order][1:] >= mapped_valid[order][:-1])
