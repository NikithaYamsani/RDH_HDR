import numpy as np
import OpenEXR
import pytest

from src.hdr.bitcast import float_to_bits
from src.hdr.hdr_roundtrip import embed_half_channel, extract_half_channel
from src.hdr.hdr_embed import HdrCapacityError


def test_half_channel_exact_roundtrip_synthetic():
    patterns = np.full((64, 64), 0x7800, dtype=np.uint16)
    half = patterns.view(np.float16)
    original_bits = float_to_bits(half, "float16")
    payload = np.random.default_rng(55).integers(0, 2, size=1000, dtype=np.uint8)
    watermarked, _, metadata = embed_half_channel(half, payload, parity=0)
    restored, extracted, exact = extract_half_channel(watermarked, original_bits, parity=0)
    assert exact
    assert np.array_equal(float_to_bits(restored, "float16"), original_bits)
    assert np.array_equal(extracted, payload)


def test_random_half_patterns_report_capacity_failure():
    patterns = np.random.default_rng(55).integers(
        0, 65536, size=(32, 32), dtype=np.uint32
    ).astype(np.uint16)
    half = patterns.view(np.float16)
    payload = np.random.default_rng(55).integers(0, 2, size=100, dtype=np.uint8)
    with pytest.raises(HdrCapacityError, match="Header exceeds the available parity region"):
        embed_half_channel(half, payload, parity=0)


def test_half_exr_roundtrip(tmp_path):
    height, width = 64, 64
    patterns = np.full((height, width), 0x3C00, dtype=np.uint16)
    half = patterns.view(np.float16)
    exr_path = tmp_path / "synthetic_half.exr"
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        {"Y": half},
    )
    exr.write(str(exr_path))
    loaded = OpenEXR.File(str(exr_path), separate_channels=True).channels()["Y"].pixels
    original_bits = float_to_bits(loaded, "float16")
    payload = np.ones(1000, dtype=np.uint8)
    watermarked, _, metadata = embed_half_channel(loaded, payload, parity=0)
    restored, extracted, exact = extract_half_channel(watermarked, original_bits, parity=0)
    assert exact
    assert np.array_equal(extracted, payload)


def test_small_half_exr_reports_capacity_failure(tmp_path):
    height, width = 20, 24
    patterns = np.zeros((height, width), dtype=np.uint16)
    patterns[:] = np.arange(width, dtype=np.uint16)[None, :]
    patterns |= np.uint16(0x8000)
    half = patterns.view(np.float16)
    exr_path = tmp_path / "small_synthetic_half.exr"
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        {"Y": half},
    )
    exr.write(str(exr_path))
    loaded = OpenEXR.File(str(exr_path), separate_channels=True).channels()["Y"].pixels
    with pytest.raises(HdrCapacityError, match="Insufficient capacity"):
        embed_half_channel(loaded, np.ones(100, dtype=np.uint8), parity=0)
