import csv
import json

import numpy as np
import OpenEXR
import pytest

from experiments.hdr_embedding.run_compare import run_compare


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
        assert row["exact_image_recovery"] is True
        assert row["exact_message_recovery"] is True
        assert row["embedding_time_seconds"] >= 0
        assert row["extraction_time_seconds"] >= 0
        assert row["threshold_negative"] <= 0
        assert row["threshold_positive"] >= 0
        assert row["payload_capacity"] >= row["payload_size"]
        assert row["carrier_psnr_db"] is not None
        assert row["log2_psnr_db"] is not None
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

    with pytest.raises(FileExistsError):
        run_compare(dataset_dir, report_dir, payload_sizes=(64,))
