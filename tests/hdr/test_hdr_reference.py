from pathlib import Path

import numpy as np
import OpenEXR
import pytest

from src.hdr.bitcast import float_to_bits
from src.hdr.hdr_embed import embed_uint16
from src.hdr.hdr_extract import extract_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16, mapped_uint16_to_half
from tests.hdr.reference_head import hdr_embed as reference_hdr_embed
from tests.hdr.reference_head import hdr_extract as reference_hdr_extract
from tests.hdr.reference_head.hdr_embed import (
    embed_uint16 as reference_embed_uint16,
)
from tests.hdr.reference_head.hdr_extract import (
    extract_uint16 as reference_extract_uint16,
)


@pytest.fixture(autouse=True)
def _reference_modules_resolve_repository_root(monkeypatch):
    source_dir = Path(__file__).resolve().parents[2] / "src" / "hdr"
    monkeypatch.setattr(
        reference_hdr_embed, "__file__", str(source_dir / "hdr_embed.py")
    )
    monkeypatch.setattr(
        reference_hdr_extract, "__file__", str(source_dir / "hdr_extract.py")
    )


def _assert_matches_head_reference(
    carrier: np.ndarray,
    payload: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    expected_marked, expected_embed_metadata = reference_embed_uint16(
        carrier, payload, parity=0
    )
    actual_marked, actual_embed_metadata = embed_uint16(
        carrier, payload, parity=0
    )

    assert np.array_equal(actual_marked, expected_marked)
    for field in (
        "threshold_positive",
        "threshold_negative",
        "header_size",
        "location_map_size",
    ):
        assert getattr(actual_embed_metadata, field) == getattr(
            expected_embed_metadata, field
        )

    actual_restored, actual_payload, _ = extract_uint16(actual_marked, parity=0)
    expected_restored, expected_payload, _ = reference_extract_uint16(
        actual_marked, parity=0
    )
    assert np.array_equal(actual_restored, expected_restored)
    assert np.array_equal(actual_payload, expected_payload)
    assert np.array_equal(actual_restored, carrier)
    assert np.array_equal(actual_payload, payload)
    return actual_restored, actual_payload


@pytest.mark.parametrize(
    ("shape", "payload_size"),
    [
        ((64, 64), 100),
        ((96, 80), 2_000),
        ((256, 256), 10_000),
    ],
)
def test_synthetic_embed_and_extract_match_head_reference(shape, payload_size):
    rng = np.random.default_rng(20261210 + payload_size)
    carrier = rng.integers(
        32_700, 32_836, size=shape, dtype=np.uint32
    ).astype(np.uint16)
    payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
    _assert_matches_head_reference(carrier, payload)


def test_real_exr_channel_embed_and_extract_match_head_reference():
    dataset_dir = Path(__file__).resolve().parents[2] / "datasets" / "hdr"
    exr_path = dataset_dir / "LuxoDoubleChecker.exr"
    exr = OpenEXR.File(str(exr_path), separate_channels=True)
    channel = next(
        channel
        for channel in exr.channels().values()
        if channel.type() == OpenEXR.PixelType.HALF
    )
    carrier = half_to_mapped_uint16(channel.pixels)
    payload = np.random.default_rng(20261210).integers(
        0, 2, size=100_000, dtype=np.uint8
    )
    restored, extracted = _assert_matches_head_reference(carrier, payload)

    original_bits = float_to_bits(channel.pixels, "float16")
    restored_bits = float_to_bits(mapped_uint16_to_half(restored), "float16")
    assert np.array_equal(restored_bits, original_bits)
    assert np.array_equal(extracted, payload)
