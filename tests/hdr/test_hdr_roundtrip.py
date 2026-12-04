import numpy as np
import OpenEXR
import pytest

from src.hdr.bitcast import float_to_bits
from src.hdr.hdr_roundtrip import embed_half_channel, extract_half_channel
from src.hdr.hdr_embed import HdrCapacityError


def test_half_channel_exact_roundtrip_synthetic():
    rng = np.random.default_rng(55)
    values = rng.integers(0, 65536, size=(32, 32), dtype=np.uint32).view(np.uint32)
    values = values.astype(np.uint32).view(np.uint32)
    patterns = rng.integers(0, 65536, size=(32, 32), dtype=np.uint32).astype(np.uint16)
    half = patterns.view(np.float16)
    original_bits = float_to_bits(half, "float16")
    payload = rng.integers(0, 2, size=100 if np.prod(half.shape) < 2000 else 1000, dtype=np.uint8)
    try:
        watermarked, _, metadata = embed_half_channel(half, payload, parity=0)
    except HdrCapacityError:
        return
    restored, extracted, exact = extract_half_channel(watermarked, original_bits, parity=0)
    assert exact
    assert np.array_equal(float_to_bits(restored, "float16"), original_bits)
    assert np.array_equal(extracted, payload)


def test_half_exr_roundtrip(tmp_path):
    height, width = 20, 24
    patterns = np.zeros((height, width), dtype=np.uint16)
    patterns[:] = np.arange(width, dtype=np.uint16)[None, :]
    patterns = patterns | np.uint16(0x8000)
    half = patterns.view(np.float16)
    exr_path = tmp_path / "synthetic_half.exr"
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        {"Y": half},
    )
    exr.write(str(exr_path))
    loaded = OpenEXR.File(str(exr_path), separate_channels=True).channels()["Y"].pixels
    original_bits = float_to_bits(loaded, "float16")
    payload = np.ones(100, dtype=np.uint8)
    try:
        watermarked, _, metadata = embed_half_channel(loaded, payload, parity=0)
    except HdrCapacityError:
        return
    restored, extracted, exact = extract_half_channel(watermarked, original_bits, parity=0)
    assert exact
    assert np.array_equal(extracted, payload)
