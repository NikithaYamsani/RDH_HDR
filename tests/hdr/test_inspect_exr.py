import csv
import json
import numpy as np
import OpenEXR

from src.hdr.inspect_exr import inspect_exr, write_json_csv


def test_inspect_synthetic_exr(tmp_path):
    path = tmp_path / "synthetic.exr"
    height, width = 2, 3
    half = np.array([[-0.0, 0.0, -1.0], [1.0, np.inf, -np.inf]], dtype=np.float16)
    header = {"type": OpenEXR.scanlineimage, "compression": OpenEXR.NO_COMPRESSION}
    exr = OpenEXR.File(header, {"Y": half})
    exr.write(str(path))

    report = inspect_exr(path)
    assert report["width"] == width
    assert report["height"] == height
    channel = report["channels"][0]
    assert channel["name"] == "Y"
    assert channel["pixel_type"] == "HALF"
    assert channel["positive_zero_count"] == 1
    assert channel["negative_zero_count"] == 1
    assert channel["pos_infinity_count"] == 1
    assert channel["neg_infinity_count"] == 1
    assert channel["negative_finite_count"] == 1

    json_path = tmp_path / "report.json"
    csv_path = tmp_path / "report.csv"
    write_json_csv(report, json_path, csv_path)
    assert json.loads(json_path.read_text(encoding="utf-8"))["width"] == width
    with csv_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["name"] == "Y"
