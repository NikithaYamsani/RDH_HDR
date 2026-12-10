import numpy as np
import pytest

from src.hdr.hdr_embed import HdrCapacityError, embed_uint16
from src.hdr.hdr_extract import extract_uint16


@pytest.mark.parametrize("shape", [(16, 16), (32, 19), (64, 64), (128, 128)])
@pytest.mark.parametrize("kind", ["constant", "gradient", "random", "boundaries"])
def test_uint16_exact_roundtrip(shape, kind):
    rng = np.random.default_rng(1234)
    if kind == "constant":
        original = np.full(shape, 12345, dtype=np.uint16)
    elif kind == "gradient":
        original = (
            np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) % 65536
        ).astype(np.uint16)
    elif kind == "random":
        original = rng.integers(0, 65536, size=shape, dtype=np.uint32).astype(np.uint16)
    else:
        original = np.zeros(shape, dtype=np.uint16)
        original.flat[0] = 65535
        original.flat[-1] = 0
        original[shape[0] // 2, shape[1] // 2] = 65535

    payload_size = 100 if np.prod(shape) < 2000 else 1000
    payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
    can_fit = (shape, kind) in {
        ((64, 64), "constant"),
        ((64, 64), "gradient"),
        ((128, 128), "constant"),
        ((128, 128), "gradient"),
        ((128, 128), "boundaries"),
    }
    if not can_fit:
        with pytest.raises(HdrCapacityError):
            embed_uint16(original, payload, parity=0)
        return

    watermarked, metadata = embed_uint16(original, payload, parity=0)
    restored, extracted, extract_metadata = extract_uint16(watermarked, parity=0)
    assert np.array_equal(restored, original)
    assert np.array_equal(extracted, payload)
    assert extract_metadata.location_map_size == metadata.location_map_size
    assert extract_metadata.header_size == metadata.header_size


def test_high_variance_carrier_reports_capacity_failure():
    original = np.random.default_rng(4321).integers(0, 65536, size=(64, 64), dtype=np.uint32).astype(np.uint16)
    with pytest.raises(HdrCapacityError):
        embed_uint16(original, np.ones(1000, dtype=np.uint8), parity=0)


def test_boundary_samples_are_location_mapped_and_restored():
    original = np.full((128, 128), 32768, dtype=np.uint16)
    original[64, 64] = 0
    original[65, 65] = 65535
    payload = np.random.default_rng(9).integers(0, 2, size=1000, dtype=np.uint8)
    watermarked, metadata = embed_uint16(original, payload, parity=0)
    restored, extracted, _ = extract_uint16(watermarked, parity=0)
    assert metadata.underflow_count > 0
    assert metadata.overflow_count > 0
    assert np.array_equal(restored, original)
    assert np.array_equal(extracted, payload)
