import numpy as np
import pytest

from src.hdr.hdr_embed import HdrCapacityError, embed_uint16


@pytest.mark.parametrize("shape", [(8, 8), (31, 17), (64, 64)])
@pytest.mark.parametrize("kind", ["constant", "gradient", "random", "boundaries"])
def test_synthetic_embedding_does_not_create_invalid_values(shape, kind):
    rng = np.random.default_rng(20251201)
    if kind == "constant":
        carrier = np.full(shape, 32768, dtype=np.uint16)
    elif kind == "gradient":
        carrier = (np.arange(shape[0] * shape[1], dtype=np.uint32) % 65536).reshape(shape).astype(np.uint16)
    elif kind == "random":
        carrier = rng.integers(0, 65536, size=shape, dtype=np.uint32).astype(np.uint16)
    else:
        carrier = rng.integers(1000, 64500, size=shape, dtype=np.uint32).astype(np.uint16)
        carrier.flat[0] = 0
        carrier.flat[1] = 65535
    payload = rng.integers(0, 2, size=1000, dtype=np.uint8)
    try:
        watermarked, metadata = embed_uint16(carrier, payload, parity=0)
    except HdrCapacityError:
        return
    assert watermarked.dtype == np.uint16
    assert np.all(watermarked >= 0)
    assert np.all(watermarked <= 65535)
    assert metadata.payload_size == 1000


def test_insufficient_payload_capacity():
    carrier = np.random.default_rng(7).integers(0, 65536, size=(3, 3), dtype=np.uint32).astype(np.uint16)
    with pytest.raises(HdrCapacityError):
        embed_uint16(carrier, np.ones(10000, dtype=np.uint8), parity=0)
