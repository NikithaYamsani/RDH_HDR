import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import OpenEXR
import pytest

from experiments.hdr_embedding.run_compare import run_compare
from src.hdr.hdr_embed import embed_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16


def test_compare_methods_writes_metrics_and_exact_recovery_flags(tmp_path):
    dataset_dir = tmp_path / "datasets"
    report_dir = tmp_path / "reports" / "hdr"
    dataset_dir.mkdir()
    pixels = np.full((128, 128), 1.0, dtype=np.float16)
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        {"Y": pixels},
    )
    exr.write(str(dataset_dir / "synthetic.exr"))

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=report_dir,
        payload_sizes=(64,),
    )

    assert len(report["rows"]) == 3
    assert {row["method"] for row in report["rows"]} == {
        "baseline", "enc", "enc_gt"
    }
    for row in report["rows"]:
        assert row["status"] == "success"
        assert row["side_information_bits"] == 0
        assert row["exact_image_recovery"] is True
        assert row["exact_message_recovery"] is True
        assert row["embedding_time_seconds"] >= 0
        assert row["extraction_time_seconds"] >= 0
        assert row["threshold_negative"] <= 0
        assert row["threshold_positive"] >= 0
        assert row["payload_capacity"] >= row["payload_size"]
        assert row["total_capacity"] == row["payload_capacity"]
        assert row["carrier_psnr_db"] is not None
        assert row["log2_psnr_db"] is not None
        assert row["pu_psnr_db"] is not None
        assert row["pu_peak_luminance_cd_m2"] == 1000.0
        assert row["pu_clamped_low_frac"] is not None
        assert row["pu_clamped_high_frac"] is not None
        assert row["pu_excluded_nan_count"] >= 0
        assert row["mean_relative_error"] is not None
        assert row["changed_pixel_count"] >= 0

    json_report = json.loads(
        (report_dir / "compare_methods.json").read_text(encoding="utf-8")
    )
    assert len(json_report["rows"]) == 3
    with (report_dir / "compare_methods.csv").open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    assert "total_capacity" in csv_rows[0]
    assert "pu_psnr_db" in csv_rows[0]
    assert "pu_peak_luminance_cd_m2" in csv_rows[0]

    with pytest.raises(FileExistsError):
        run_compare(dataset_dir, report_dir, payload_sizes=(64,))


def _write_half_exr(path, value, channel_names=("Y",)):
    channels = {
        name: np.full((128, 128), value, dtype=np.float16)
        for name in channel_names
    }
    exr = OpenEXR.File(
        {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION},
        channels,
    )
    exr.write(str(path))


def test_compare_filters_images_and_payloads_and_reports_both_pass_modes(tmp_path):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    _write_half_exr(dataset_dir / "first.exr", 1.0)
    _write_half_exr(dataset_dir / "second.exr", 2.0, ("R", "G"))

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=tmp_path / "filtered",
        payload_sizes=(64, 128),
        image_names=("second.exr",),
        channel_names=("R",),
        methods=("enc",),
    )
    assert len(report["rows"]) == 2
    assert {row["image"] for row in report["rows"]} == {"second.exr"}
    assert {row["channel"] for row in report["rows"]} == {"R"}
    assert {row["method"] for row in report["rows"]} == {"enc"}
    assert {row["payload_size"] for row in report["rows"]} == {64, 128}
    assert {row["two_pass"] for row in report["rows"]} == {False}
    for row in report["rows"]:
        assert row["total_capacity"] == row["payload_capacity"]

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=tmp_path / "both_pass_modes",
        payload_sizes=(64,),
        image_names=("second.exr",),
        two_pass=True,
        channel_names=("R",),
        methods=("enc",),
    )
    assert len(report["rows"]) == 2
    assert {row["image"] for row in report["rows"]} == {"second.exr"}
    assert {row["channel"] for row in report["rows"]} == {"R"}
    assert {row["method"] for row in report["rows"]} == {"enc"}
    assert {row["payload_size"] for row in report["rows"]} == {64}
    assert {row["two_pass"] for row in report["rows"]} == {False, True}
    pixels = np.full((128, 128), 2.0, dtype=np.float16)
    carrier = half_to_mapped_uint16(pixels)
    seed = (
        20261210
        + sum(map(ord, "second.exr"))
        + sum(map(ord, "R"))
        + 64
    )
    payload = np.random.default_rng(seed).integers(0, 2, size=64, dtype=np.uint8)
    _, metadata = embed_uint16(carrier, payload, parity=0, method="enc", two_pass=True)
    two_pass_row = next(row for row in report["rows"] if row["two_pass"])
    assert two_pass_row["payload_capacity"] == metadata.pass_metadata[1].capacity
    assert two_pass_row["total_capacity"] == sum(
        pass_data.capacity for pass_data in metadata.pass_metadata
    )


def test_compare_rejects_missing_image_names_before_embedding(tmp_path, monkeypatch):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    _write_half_exr(dataset_dir / "present.exr", 1.0)

    def fail_if_embedded(*args, **kwargs):
        raise AssertionError("Embedding should not start for missing image names")

    monkeypatch.setattr("experiments.hdr_embedding.run_compare.embed_uint16", fail_if_embedded)
    with pytest.raises(FileNotFoundError, match="missing.exr"):
        run_compare(
            dataset_dir=dataset_dir,
            report_dir=tmp_path / "reports",
            payload_sizes=(64,),
            image_names=("present.exr", "missing.exr"),
        )
    assert not (tmp_path / "reports").exists()


def test_compare_reports_unreadable_exr_instead_of_skipping_or_crashing(tmp_path):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    (dataset_dir / "broken.exr").write_text("not an EXR file", encoding="utf-8")

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=tmp_path / "reports",
        payload_sizes=(64,),
    )
    assert len(report["rows"]) == 1
    assert report["rows"][0]["image"] == "broken.exr"
    assert report["rows"][0]["status"] == "read_error"
    assert report["rows"][0]["error"]
    assert report["rows"][0]["two_pass"] is False


def test_compare_flushes_completed_rows_to_csv_and_stdout(tmp_path, monkeypatch, capsys):
    import experiments.hdr_embedding.run_compare as compare

    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    _write_half_exr(dataset_dir / "synthetic.exr", 1.0)
    original_embed = compare.embed_uint16
    calls = 0

    def fail_second_row(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("interrupt after first row")
        return original_embed(*args, **kwargs)

    monkeypatch.setattr(compare, "embed_uint16", fail_second_row)
    report_dir = tmp_path / "reports"
    with pytest.raises(RuntimeError, match="interrupt"):
        run_compare(
            dataset_dir=dataset_dir,
            report_dir=report_dir,
            payload_sizes=(64, 128),
            methods=("baseline",),
        )

    with (report_dir / "compare_methods.csv").open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert rows[0]["payload_size"] == "64"
    output = capsys.readouterr().out
    assert "synthetic.exr channel=Y method=baseline" in output
    assert "payload=64 seconds=" in output


def test_compare_cnn_predictor_reports_side_information_and_rejects_two_pass(tmp_path):
    dataset_dir = tmp_path / "datasets"
    dataset_dir.mkdir()
    _write_half_exr(dataset_dir / "synthetic.exr", 1.0)

    report = run_compare(
        dataset_dir=dataset_dir,
        report_dir=tmp_path / "cnn",
        payload_sizes=(64,),
        image_names=("synthetic.exr",),
        channel_names=("Y",),
        methods=("enc",),
        predictor="cnn",
    )
    row = report["rows"][0]
    assert row["status"] == "success"
    assert row["side_information_bits"] == 8
    assert row["exact_image_recovery"] is True
    assert row["exact_message_recovery"] is True
    with (tmp_path / "cnn" / "compare_methods.csv").open(
        "r", newline="", encoding="utf-8"
    ) as handle:
        csv_row = next(csv.DictReader(handle))
    assert csv_row["side_information_bits"] == "8"

    with pytest.raises(ValueError, match="does not support two-pass"):
        run_compare(
            dataset_dir=dataset_dir,
            report_dir=tmp_path / "cnn_two_pass",
            payload_sizes=(64,),
            methods=("enc",),
            two_pass=True,
            predictor="cnn",
        )
    assert not (tmp_path / "cnn_two_pass").exists()


def test_compare_cli_rejects_cnn_with_two_pass():
    repo_root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "experiments.hdr_embedding.run_compare",
            "--predictor",
            "cnn",
            "--two-pass",
        ],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert result.returncode == 2
    assert "--predictor cnn cannot be used with --two-pass" in result.stderr
