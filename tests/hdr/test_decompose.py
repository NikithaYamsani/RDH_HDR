import numpy as np
import pytest

from src.hdr.decompose import decompose, reconstruct


@pytest.mark.parametrize(
    ("dtype", "uint_dtype", "pattern"),
    [
        ("float16", np.uint16, 0xD3A5),
        ("float32", np.uint32, 0xD1234567),
    ],
)
def test_decompose_reconstruct(dtype, uint_dtype, pattern):
    bits = np.array([pattern, 0, 0x8000 if dtype == "float16" else 0x80000000], dtype=uint_dtype)
    fields = decompose(bits, dtype)
    recovered = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], dtype)
    assert np.array_equal(recovered, bits)


def test_decomposition_field_layout_half():
    fields = decompose(np.array([0xB321], dtype=np.uint16), "float16")
    assert fields["sign"].item() == 1
    assert fields["exponent"].item() == 0x0C
    assert fields["mantissa"].item() == 0x321


def test_decomposition_field_layout_float():
    fields = decompose(np.array([0xC1234567], dtype=np.uint32), "float32")
    assert fields["sign"].item() == 1
    assert fields["exponent"].item() == 0x82
    assert fields["mantissa"].item() == 0x234567
