from __future__ import annotations

from dataclasses import fields, is_dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

from src.hdr.hdr_embed import embed_uint16
from src.hdr.hdr_extract import HdrHeaderError, extract_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16
from src.hdr.integer_predictor import embeddable_coordinates
from src.hdr.predictor import predict_uint16


ROOT = Path(__file__).resolve().parents[2]
FIXTURE_PATH = Path(__file__).parent / "fixtures" / "hdr_four_hashes.json"
REAL_CROP = (slice(0, 512), slice(0, 512))


def _array_sha(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    prefix = json.dumps(
        {"dtype": array.dtype.str, "shape": list(array.shape)},
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return sha256(prefix + b"\0" + array.tobytes()).hexdigest()


def _canonical(value):
    if is_dataclass(value):
        return {
            "dataclass": type(value).__name__,
            "fields": {
                field.name: _canonical(getattr(value, field.name))
                for field in fields(value)
            },
        }
    if isinstance(value, np.ndarray):
        return {
            "ndarray_sha256": _array_sha(value),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
        }
    if isinstance(value, dict):
        return {
            str(key): _canonical(value[key])
            for key in sorted(value, key=lambda item: str(item))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _metadata_sha(metadata) -> str:
    encoded = json.dumps(
        _canonical(metadata),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode()
    return sha256(encoded).hexdigest()


@lru_cache(maxsize=1)
def _fixed_carriers() -> dict[str, np.ndarray]:
    rows, cols = np.indices((512, 512), dtype=np.int64)
    synthetic = (30000 + rows + cols).astype(np.uint16)
    exr = OpenEXR.File(
        str(ROOT / "datasets" / "hdr" / "LuxoDoubleChecker.exr"),
        separate_channels=True,
    )
    real = half_to_mapped_uint16(exr.channels(0)["R"].pixels)[REAL_CROP]
    return {
        "synthetic_512": synthetic,
        "LuxoDoubleChecker_R_top_left_512": np.ascontiguousarray(real),
    }


@pytest.mark.parametrize(
    "fixture_index",
    range(8),
)
def test_default_four_predictor_matches_prechange_hashes(fixture_index):
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))["entries"][fixture_index]
    carrier = _fixed_carriers()[fixture["dataset"]]
    payload = np.random.default_rng(fixture["payload_seed"]).integers(
        0,
        2,
        size=fixture["payload_size"],
        dtype=np.uint8,
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        parity=0,
        method=fixture["method"],
        two_pass=fixture["two_pass"],
        predictor="four",
    )
    assert _array_sha(marked) == fixture["marked_carrier_sha256"]
    assert _metadata_sha(metadata) == fixture["metadata_sha256"]


def test_default_argument_and_explicit_four_are_identical():
    rows, cols = np.indices((128, 128))
    carrier = (30000 + rows + cols).astype(np.uint16)
    payload = np.random.default_rng(515).integers(0, 2, size=500, dtype=np.uint8)
    implicit, implicit_metadata = embed_uint16(carrier, payload, method="enc")
    explicit, explicit_metadata = embed_uint16(
        carrier,
        payload,
        method="enc",
        predictor="four",
    )
    np.testing.assert_array_equal(implicit, explicit)
    assert _metadata_sha(implicit_metadata) == _metadata_sha(explicit_metadata)


def test_parity_zero_cnn_prediction_is_cover_marked_invariant():
    rows, cols = np.indices((256, 256))
    carrier = (30000 + rows + cols).astype(np.uint16)
    payload = np.random.default_rng(91).integers(0, 2, size=2_000, dtype=np.uint8)
    marked, _ = embed_uint16(
        carrier,
        payload,
        method="enc",
        predictor="cnn",
    )
    cover_prediction, cover_bias = predict_uint16(
        carrier,
        predictor="cnn",
        parity=0,
    )
    marked_prediction, _ = predict_uint16(
        marked,
        predictor="cnn",
        parity=0,
        cnn_bias=cover_bias,
    )
    coordinates = embeddable_coordinates(carrier.shape, 0)
    rows, cols = coordinates.T
    np.testing.assert_array_equal(
        cover_prediction[rows, cols],
        marked_prediction[rows, cols],
    )
    all_rows, all_cols = np.indices(carrier.shape)
    opposite_parity = ((all_rows + all_cols) & 1) == 1
    np.testing.assert_array_equal(
        carrier[opposite_parity],
        marked[opposite_parity],
    )
    assert np.any(carrier[~opposite_parity] != marked[~opposite_parity])


@pytest.mark.parametrize("method", ("enc", "enc_gt"))
@pytest.mark.parametrize("carrier_name", ("synthetic", "real"))
def test_cnn_predictor_exact_image_and_message_recovery(method, carrier_name):
    if carrier_name == "synthetic":
        rows, cols = np.indices((256, 256))
        carrier = (30000 + rows + cols).astype(np.uint16)
        payload_size = 2_000
    else:
        carrier = _fixed_carriers()["LuxoDoubleChecker_R_top_left_512"]
        payload_size = 10_000
    payload = np.random.default_rng(20261230 + len(method)).integers(
        0,
        2,
        size=payload_size,
        dtype=np.uint8,
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        parity=0,
        method=method,
        predictor="cnn",
    )
    restored, extracted, decoded = extract_uint16(
        marked,
        parity=0,
        predictor="cnn",
    )
    assert not metadata.two_pass
    assert not decoded.two_pass
    assert np.array_equal(restored, carrier)
    assert np.array_equal(extracted, payload)


def test_cnn_predictor_rejects_baseline_and_two_pass():
    carrier = np.full((128, 128), 32768, dtype=np.uint16)
    payload = np.zeros(32, dtype=np.uint8)
    with pytest.raises(ValueError, match="only with method='enc' or 'enc_gt'"):
        embed_uint16(carrier, payload, method="baseline", predictor="cnn")
    with pytest.raises(ValueError, match="does not support two_pass=True"):
        embed_uint16(carrier, payload, method="enc", two_pass=True, predictor="cnn")
    with pytest.raises(ValueError, match="does not support two_pass=True"):
        extract_uint16(carrier, two_pass=True, predictor="cnn")


def test_cnn_predictor_rejects_legacy_baseline_header():
    carrier = np.full((128, 128), 32768, dtype=np.uint16)
    payload = np.zeros(32, dtype=np.uint8)
    marked, _ = embed_uint16(carrier, payload, method="baseline")
    with pytest.raises(HdrHeaderError, match="requires an enc or enc_gt extended header"):
        extract_uint16(marked, predictor="cnn")

