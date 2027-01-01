from __future__ import annotations

import csv
from dataclasses import fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

from experiments.hdr_embedding.run_compare import run_compare
from src.hdr.hdr_embed import embed_uint16
from src.hdr.hdr_extract import HdrHeaderError, extract_uint16
from src.hdr.integer_predictor import embeddable_coordinates


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "hdr_compact_hashes.json"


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


def _carrier() -> np.ndarray:
    return np.full((128, 128), 30000, dtype=np.uint16)


@pytest.mark.parametrize("method", ("enc", "enc_gt"))
def test_compact_header_roundtrip_and_single_flag(method):
    carrier = _carrier()
    payload = np.random.default_rng(20270102).integers(
        0, 2, size=256, dtype=np.uint8
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        method=method,
        compact_header=True,
    )

    assert metadata.location_map_size == 1
    assert metadata.underflow_count == 0
    assert metadata.overflow_count == 0
    restored, extracted, extracted_metadata = extract_uint16(marked)
    np.testing.assert_array_equal(restored, carrier)
    np.testing.assert_array_equal(extracted, payload)
    assert extracted_metadata.header_size == metadata.header_size
    assert extracted_metadata.location_map_size == 1


def test_compact_mode_falls_back_to_compressed_map_for_boundary_pixels():
    carrier = _carrier()
    carrier[40, 40] = 0
    payload = np.random.default_rng(20270103).integers(
        0, 2, size=128, dtype=np.uint8
    )

    compact_requested, compact_metadata = embed_uint16(
        carrier,
        payload,
        method="enc",
        compact_header=True,
    )
    default, default_metadata = embed_uint16(carrier, payload, method="enc")

    assert compact_metadata.underflow_count > 0
    assert compact_metadata.location_map_size > 1
    np.testing.assert_array_equal(compact_requested, default)
    assert compact_metadata.header_size == default_metadata.header_size


def test_compact_header_settling_cycle_uses_zero_padding():
    carrier = _carrier()
    coordinates = embeddable_coordinates(carrier.shape, 0)
    row, col = coordinates[-154]
    carrier[row, col] = 0
    payload = np.zeros(64, dtype=np.uint8)

    marked, metadata = embed_uint16(
        carrier,
        payload,
        method="enc",
        compact_header=True,
    )
    fixed_header_size = 5 * metadata.mn + 64 + 2 + 8 + 8
    assert metadata.underflow_count + metadata.overflow_count == 1
    assert metadata.location_map_size == 1
    assert metadata.header_size > fixed_header_size + 1

    restored, extracted, _ = extract_uint16(marked)
    np.testing.assert_array_equal(restored, carrier)
    np.testing.assert_array_equal(extracted, payload)

    header_coordinates = coordinates[-metadata.header_size:]
    padding_row, padding_col = header_coordinates[1]
    corrupted = marked.copy()
    corrupted[padding_row, padding_col] ^= np.uint16(1)
    with pytest.raises(HdrHeaderError, match="flag or padding"):
        extract_uint16(corrupted)


def test_compact_header_two_pass_roundtrip():
    carrier = _carrier()
    payload = np.random.default_rng(20270106).integers(
        0, 2, size=1_000, dtype=np.uint8
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        method="enc",
        two_pass=True,
        compact_header=True,
    )

    restored, extracted, extracted_metadata = extract_uint16(marked)
    np.testing.assert_array_equal(restored, carrier)
    np.testing.assert_array_equal(extracted, payload)
    assert metadata.two_pass is True
    assert extracted_metadata.two_pass is True


def test_every_single_compact_header_bit_is_rejected_or_roundtrips_exactly():
    carrier = _carrier()
    payload = np.random.default_rng(20270104).integers(
        0, 2, size=64, dtype=np.uint8
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        method="enc",
        compact_header=True,
    )
    coordinates = embeddable_coordinates(carrier.shape, 0)
    header_coordinates = coordinates[-metadata.header_size:]

    for row, col in header_coordinates:
        corrupted = marked.copy()
        corrupted[row, col] ^= np.uint16(1)
        try:
            restored, extracted, _ = extract_uint16(corrupted)
        except HdrHeaderError:
            continue
        np.testing.assert_array_equal(restored, carrier)
        np.testing.assert_array_equal(extracted, payload)


def test_compact_mode_has_a_fixed_sha256_fixture():
    fixture = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    carrier = _carrier()
    payload = np.random.default_rng(fixture["payload_seed"]).integers(
        0, 2, size=fixture["payload_size"], dtype=np.uint8
    )
    marked, metadata = embed_uint16(
        carrier,
        payload,
        method=fixture["method"],
        compact_header=True,
    )

    assert _array_sha(marked) == fixture["marked_carrier_sha256"]
    assert _metadata_sha(metadata) == fixture["metadata_sha256"]


def test_run_compare_records_compact_header_option(tmp_path):
    dataset_dir = tmp_path / "datasets"
    report_dir = tmp_path / "reports"
    dataset_dir.mkdir()
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        {"Y": np.ones((128, 128), dtype=np.float16)},
    )
    exr.write(str(dataset_dir / "synthetic.exr"))

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=report_dir,
        payload_sizes=(64,),
        methods=("enc",),
        compact_header=True,
    )

    assert report["rows"][0]["compact_header"] is True
    with (report_dir / "compare_methods.csv").open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        row = next(csv.DictReader(handle))
    assert row["compact_header"] == "True"
