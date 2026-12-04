import numpy as np
import pytest

from src.hdr.bitcast import float_to_bits, bits_to_float


@pytest.mark.parametrize(
    ("dtype", "uint_dtype", "patterns"),
    [
        ("float16", np.uint16, [0x8000, 0x0000, 0x0001, 0x03FF, 0x7C00, 0xFC00, 0x7FFF]),
        ("float32", np.uint32, [0x80000000, 0x00000000, 0x00000001, 0x007FFFFF,
                                0x00800000, 0x7F800000, 0xFF800000, 0x7FC12345]),
    ],
)
def test_bitcast_preserves_patterns(dtype, uint_dtype, patterns):
    uints = np.array(patterns, dtype=uint_dtype)
    values = uints.view(np.dtype(dtype))
    assert np.array_equal(float_to_bits(values, dtype), uints)
    assert np.array_equal(bits_to_float(uints, dtype).view(uints.dtype), uints)


@pytest.mark.parametrize("dtype", ["float64", "int16"])
def test_bitcast_rejects_unsupported(dtype):
    with pytest.raises(ValueError):
        float_to_bits(np.array([1]), dtype)
