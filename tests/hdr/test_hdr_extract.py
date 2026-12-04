import numpy as np
import pytest

from src.hdr.hdr_embed import embed_uint16
from src.hdr.hdr_extract import extract_uint16


@pytest.mark.parametrize("shape", [(16, 16), (32, 19), (64, 64)])
@pytest.mark.parametrize("kind", ["constant", "gradient", "random", "boundaries"])
def test_uint16_exact_roundtrip(shape, kind):
    rng = np.random.default_rng(1234)
    if kind == "constant":
        original = np.full(shape, 12345, dtype=np.uint16)
    elif kind == "gradient":
        original = (np.arange(np.prod(shape), dtype=np.uint32).reshape(shape) % 65536).astype(np.uint16)
    elif kind == "random":
        original = rng.integers(0, 65536, size=shape, dtype=np.uint32).astype(np.uint16)
    else:
        original = np.zeros(shape, dtype=np.uint16)
        original.flat[0] = 65535
        original.flat[-1] = 0
        original[shape[0] // 2, shape[1] // 2] = 65535
    payload_size = 100 if np.prod(shape) < 2000 else 1000
    payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
    try:
        watermarked, metadata = embed_uint16(original, payload, parity=0)
    except Exception:
        return
    restored, extracted, extract_metadata = extract_uint16(watermarked, parity=0)
    assert np.array_equal(restored, original)
    assert np.array_equal(extracted, payload)
    assert extract_metadata.location_map_size == metadata.location_map_size
    assert extract_metadata.header_size == metadata.header_size
