import csv
import json

from src.hdr.compare import generate_comparison_reports


def test_comparison_reports(tmp_path):
    report = generate_comparison_reports(tmp_path)
    assert report["HALF"]["bitcast"]["exact_recovery_percentage"] == 100.0
    assert report["HALF"]["ordered_mapping"]["exact_recovery_percentage"] == 100.0
    assert report["HALF"]["decomposition"]["exact_recovery_percentage"] == 100.0
    assert report["FLOAT"]["bitcast"]["exact_recovery_percentage"] == 100.0
    assert (tmp_path / "comparison.json").is_file()
    assert (tmp_path / "comparison.csv").is_file()
    json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    with (tmp_path / "comparison.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
