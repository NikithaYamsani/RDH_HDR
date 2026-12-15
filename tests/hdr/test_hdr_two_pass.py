from pathlib import Path

import numpy as np
import OpenEXR
import pytest

from src.hdr.hdr_embed import HdrCapacityError, embed_uint16
from src.hdr.hdr_extract import extract_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16
from src.hdr.integer_predictor import enc_order, embeddable_coordinates


@pytest.mark.parametrize("method", ["baseline", "enc", "enc_gt"])
def test_single_pass_never_decoded_as_two_pass(method):
    rows, cols = np.indices((256, 256))
    carrier = (30000 + cols + rows).astype(np.uint16)
    payload = np.random.default_rng(100 + len(method)).integers(
        0, 2, size=2_000, dtype=np.uint8
    )
    marked, metadata = embed_uint16(carrier, payload, method=method)
    restored, extracted, decoded = extract_uint16(marked)
    assert not metadata.two_pass
    assert not decoded.two_pass
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)


@pytest.mark.parametrize("method", ["baseline", "enc"])
def test_two_pass_synthetic_exact_and_payload_order(method):
    rows, cols = np.indices((1024, 1024))
    carrier = (30000 + cols + rows).astype(np.uint16)
    rng = np.random.default_rng(20261215 + len(method))
    payload = rng.integers(0, 2, size=1_000_000, dtype=np.uint8)
    marked, metadata = embed_uint16(carrier, payload, method=method, two_pass=True)
    assert metadata.two_pass
    assert metadata.pass_payload_sizes[0] > 0
    assert metadata.pass_payload_sizes[1] > 0
    restored, extracted, decoded = extract_uint16(marked)
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
    assert decoded.pass_payload_sizes == metadata.pass_payload_sizes
    assert np.array_equal(
        extracted[:decoded.pass_payload_sizes[0]],
        payload[:decoded.pass_payload_sizes[0]],
    )
    assert np.array_equal(
        extracted[decoded.pass_payload_sizes[0]:],
        payload[decoded.pass_payload_sizes[0]:],
    )


@pytest.mark.parametrize("method", ["baseline", "enc"])
def test_two_pass_payload_beyond_both_passes_raises(method):
    carrier = np.full((128, 128), 32768, dtype=np.uint16)
    payload = np.ones(1_000_000, dtype=np.uint8)
    with pytest.raises(HdrCapacityError):
        embed_uint16(carrier, payload, method=method, two_pass=True)


@pytest.mark.parametrize("method", ["enc", "enc_gt"])
def test_enc_order_uses_opposite_parity_in_both_passes(method):
    rows, cols = np.indices((256, 256))
    carrier = (30000 + cols + rows).astype(np.uint16)
    payload = np.random.default_rng(77).integers(
        0, 2, size=100_000, dtype=np.uint8
    )
    for every_pass in (0, 1):
        coordinates = embeddable_coordinates(carrier.shape, every_pass)
        cover_order = enc_order(carrier, coordinates)
        marked, metadata = embed_uint16(
            carrier,
            payload[:20_000],
            parity=every_pass,
            method=method,
            two_pass=False,
        )
        marked_order = enc_order(marked, coordinates)
        assert np.array_equal(cover_order, marked_order)
        restored, extracted, _ = extract_uint16(marked, parity=every_pass)
        assert np.array_equal(restored, carrier)
        assert np.array_equal(extracted, payload[:20_000])


@pytest.mark.parametrize("method", ["enc"])
def test_two_pass_cover_marked_enc_order_checks(method):
    rows, cols = np.indices((1024, 1024))
    carrier = (30000 + cols + rows).astype(np.uint16)
    payload = np.random.default_rng(515).integers(
        0, 2, size=1_000_000, dtype=np.uint8
    )
    marked, metadata = embed_uint16(
        carrier, payload, method=method, two_pass=True
    )
    pass1_size, pass2_size = metadata.pass_payload_sizes
    if pass2_size == 0:
        pytest.skip("Synthetic carrier did not require pass 2")

    coordinates0 = embeddable_coordinates(carrier.shape, 0)
    pass1_marked = embed_uint16(
        carrier,
        payload[:pass1_size],
        parity=0,
        method=method,
    )[0]
    assert np.array_equal(
        enc_order(carrier, coordinates0),
        enc_order(pass1_marked, coordinates0),
    )
    coordinates1 = embeddable_coordinates(pass1_marked.shape, 1)
    assert np.array_equal(
        enc_order(pass1_marked, coordinates1),
        enc_order(marked, coordinates1),
    )
    restored, extracted, decoded = extract_uint16(marked)
    assert decoded.two_pass
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)


def test_real_channel_one_million_bit_two_pass_enc():
    exr_path = Path(__file__).resolve().parents[2] / "datasets" / "hdr" / "LuxoDoubleChecker.exr"
    exr = OpenEXR.File(str(exr_path), separate_channels=True)
    half_channel = exr.channels()["R"]
    carrier = half_to_mapped_uint16(half_channel.pixels)
    rng = np.random.default_rng(20261215)
    payload = rng.integers(0, 2, size=1_000_000, dtype=np.uint8)
    marked, metadata = embed_uint16(carrier, payload, method="enc", two_pass=True)
    assert metadata.two_pass
    restored, extracted, decoded = extract_uint16(marked)
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)
    assert decoded.two_pass
