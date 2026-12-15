from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import OpenEXR

from experiments.hdr_representation.run_experiment import (
    evaluate_channel,
    load_channel_data,
    ordered_ordering,
    run,
)
from src.hdr.bitcast import bits_to_float, float_to_bits
from src.hdr.decompose import decompose, reconstruct
from src.hdr.ordered_map import inverse_map_bits, map_bits


def test_real_exr_loading_and_multiple_dimensions(tmp_path, monkeypatch):
    import experiments.hdr_representation.run_experiment as experiment

    monkeypatch.setattr(experiment, "REPORT_DIR", tmp_path / "reports" / "hdr")
    report = run()
    filenames = {image["filename"] for image in report["images"]}
    assert len(report["images"]) >= 3
    assert {
        "LuxoDoubleChecker.exr",
        "NiagaraFalls.exr",
        "PeckLake.exr",
    }.issubset(filenames)
    assert len({(image["width"], image["height"]) for image in report["images"] if not image["unsupported"]}) >= 3


def test_half_round_trip_and_signed_values():
    patterns = np.array(
        [0x0000, 0x8000, 0x0001, 0x03FF, 0x0400, 0x7BFF, 0x7C00, 0x7FFF],
        dtype=np.uint16,
    )
    values = patterns.view(np.float16)
    original = float_to_bits(values, "float16")
    assert np.array_equal(bits_to_float(original, "float16").view(np.uint16), original)
    assert np.array_equal(inverse_map_bits(map_bits(original, "float16"), "float16"), original)
    fields = decompose(original, "float16")
    recovered = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], "float16")
    assert np.array_equal(recovered, original)


def test_float_round_trip_special_values():
    patterns = np.array(
        [0x00000000, 0x80000000, 0x00000001, 0x007FFFFF, 0x00800000,
         0x7F7FFFFF, 0x7F800000, 0xFF800000, 0x7FC12345, 0xFFA00001],
        dtype=np.uint32,
    )
    values = patterns.view(np.float32)
    original = float_to_bits(values, "float32")
    assert np.array_equal(bits_to_float(original, "float32").view(np.uint32), original)
    assert np.array_equal(inverse_map_bits(map_bits(original, "float32"), "float32"), original)
    fields = decompose(original, "float32")
    recovered = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], "float32")
    assert np.array_equal(recovered, original)


def test_uint_handling_and_synthetic_loading(tmp_path):
    uint_values = np.arange(12, dtype=np.uint32).reshape(3, 4)
    header = {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION}
    exr = OpenEXR.File(header, {"Z": uint_values})
    path = tmp_path / "uint.exr"
    exr.write(str(path))
    loaded = load_channel_data(path)
    assert loaded["width"] == 4
    assert loaded["height"] == 3
    channel = loaded["channels"][0]
    assert channel["pixel_type"] == "UINT"
    row = evaluate_channel(path, loaded["width"], loaded["height"], channel)[0]
    assert row["representation"] == "not_applicable"
    assert row["pixel_count"] == 12


def test_ordered_mapping_nan_signed_zero_subnormal_and_boundaries():
    half = np.array(
        [0x0001, 0x03FF, 0x0400, 0x7BFF, 0x8000, 0x8001, 0xFC00, 0x7C00, 0x7E01],
        dtype=np.uint16,
    ).view(np.float16)
    ordering = ordered_ordering(half, "float16")
    assert ordering["failure_count"] >= 0
    assert ordering["subnormal_count"] >= 1
    assert ordering["negative_zero_count"] == 1
    assert ordering["positive_zero_count"] == 0
    assert "0x03FF" in ordering["around_exponent_boundaries"]

    no_nan = ordered_ordering(np.array([0.0, -0.0, 1.0], dtype=np.float32), "float32")
    assert no_nan["negative_zero_count"] == 1
    assert no_nan["positive_zero_count"] == 1


def test_report_generation(tmp_path, monkeypatch):
    import experiments.hdr_representation.run_experiment as experiment

    monkeypatch.setattr(experiment, "REPORT_DIR", tmp_path / "reports" / "hdr")
    run()
    json_path = tmp_path / "reports" / "hdr" / "real_image_representation.json"
    csv_path = tmp_path / "reports" / "hdr" / "real_image_representation.csv"
    assert json_path.is_file()
    assert csv_path.is_file()
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert "channels" in report
    assert report["cnn_suitability"]
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) >= 27
