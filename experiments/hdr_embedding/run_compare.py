from __future__ import annotations

import csv
import json
import time
import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import OpenEXR

from src.hdr.bitcast import float_to_bits
from src.hdr.hdr_embed import HdrCapacityError, embed_uint16
from src.hdr.hdr_extract import extract_uint16
from src.hdr.hdr_roundtrip import half_to_mapped_uint16, mapped_uint16_to_half
from src.hdr.metrics import hdr_distortion_metrics


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "datasets" / "hdr"
REPORT_DIR = ROOT / "reports" / "hdr"
METHODS = ("baseline", "enc", "enc_gt")
PAYLOAD_SIZES = (10_000, 100_000, 500_000, 1_000_000)


def _safe_json(value):
    if isinstance(value, dict):
        return {key: _safe_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_safe_json(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


def _write_reports(report: dict, report_dir: Path) -> None:
    json_path = report_dir / "compare_methods.json"
    csv_path = report_dir / "compare_methods.csv"
    if json_path.exists() or csv_path.exists():
        raise FileExistsError("Refusing to overwrite an existing compare_methods report")
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(_safe_json(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    fields = sorted(set().union(*(row.keys() for row in report["rows"])))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(report["rows"])


def _base_row(
    image: str,
    width: int | None,
    height: int | None,
    channel: str,
    method: str,
    payload_size: int,
) -> dict:
    return {
        "image": image,
        "width": width,
        "height": height,
        "channel": channel,
        "method": method,
        "ordering_mode": "raster" if method == "baseline" else "enc",
        "payload_size": payload_size,
        "payload_capacity": None,
        "threshold_negative": None,
        "threshold_positive": None,
        "location_map_size": None,
        "header_size": None,
        "embedding_time_seconds": None,
        "extraction_time_seconds": None,
        "carrier_psnr_db": None,
        "log2_psnr_db": None,
        "mean_relative_error": None,
        "max_relative_error": None,
        "changed_pixel_count": None,
        "log2_skipped_count": None,
        "relative_error_skipped_count": None,
        "exact_image_recovery": False,
        "exact_message_recovery": False,
        "status": "pending",
        "two_pass": False,
    }


def run_compare(
    dataset_dir: Path = DATASET_DIR,
    report_dir: Path = REPORT_DIR,
    payload_sizes: Iterable[int] = PAYLOAD_SIZES,
    two_pass: bool = False,
) -> dict:
    rows = []
    dataset_dir = Path(dataset_dir)
    report_dir = Path(report_dir)
    payload_sizes = tuple(int(size) for size in payload_sizes)
    output_json = report_dir / "compare_methods.json"
    output_csv = report_dir / "compare_methods.csv"
    if output_json.exists() or output_csv.exists():
        raise FileExistsError("Refusing to overwrite an existing compare_methods report")

    for exr_path in sorted(dataset_dir.glob("*.exr")):
        exr = OpenEXR.File(str(exr_path), separate_channels=True)
        if len(exr.parts) != 1:
            rows.append({
                "image": exr_path.name,
                "status": "unsupported_multipart",
            })
            continue
        header = exr.header(0)
        if header.get("type") != OpenEXR.Storage.scanlineimage:
            rows.append({
                "image": exr_path.name,
                "status": "unsupported_storage",
            })
            continue

        data_window = header["dataWindow"]
        width = int(data_window[1][0] - data_window[0][0] + 1)
        height = int(data_window[1][1] - data_window[0][1] + 1)
        for channel_name, channel in exr.channels(0).items():
            for payload_size in payload_sizes:
                for method in METHODS:
                    row = _base_row(
                        exr_path.name, width, height, channel_name, method,
                        int(payload_size),
                    )
                    row["original_dtype"] = str(channel.pixels.dtype)
                    if channel.type() != OpenEXR.PixelType.HALF:
                        row["status"] = "unsupported_pixel_type"
                        rows.append(row)
                        continue

                    original_half = channel.pixels
                    original_bits = float_to_bits(original_half, "float16")
                    carrier = half_to_mapped_uint16(original_half)
                    seed = (
                        20261210
                        + sum(map(ord, exr_path.name))
                        + sum(map(ord, channel_name))
                        + int(payload_size)
                    )
                    payload = np.random.default_rng(seed).integers(
                        0, 2, size=int(payload_size), dtype=np.uint8
                    )
                    started = time.perf_counter()
                    try:
                        marked_carrier, metadata = embed_uint16(
                            carrier, payload, parity=0, method=method,
                            two_pass=two_pass,
                        )
                    except HdrCapacityError as exc:
                        row["embedding_time_seconds"] = time.perf_counter() - started
                        row["status"] = "capacity_failure"
                        row["error"] = str(exc)
                        rows.append(row)
                        continue
                    row["embedding_time_seconds"] = time.perf_counter() - started

                    marked_half = mapped_uint16_to_half(marked_carrier)
                    started = time.perf_counter()
                    restored_carrier, extracted_payload, extraction_metadata = extract_uint16(
                        marked_carrier, parity=0, two_pass=two_pass
                    )
                    row["extraction_time_seconds"] = time.perf_counter() - started
                    restored_half = mapped_uint16_to_half(restored_carrier)
                    restored_bits = float_to_bits(restored_half, "float16")
                    exact_image = bool(np.array_equal(original_bits, restored_bits))
                    exact_message = bool(np.array_equal(payload, extracted_payload))
                    if not exact_image:
                        raise AssertionError(
                            f"Exact HALF recovery failed: {exr_path.name}:{channel_name}:{method}:{payload_size}"
                        )
                    if not exact_message:
                        raise AssertionError(
                            f"Exact message recovery failed: {exr_path.name}:{channel_name}:{method}:{payload_size}"
                        )
                    if extraction_metadata.method != method:
                        raise AssertionError("Decoded method id does not match embedding method")

                    metrics = hdr_distortion_metrics(
                        carrier, marked_carrier, original_half, marked_half
                    )
                    row.update({
                        "payload_capacity": metadata.capacity,
                        "threshold_negative": metadata.threshold_negative,
                        "threshold_positive": metadata.threshold_positive,
                        "location_map_size": metadata.location_map_size,
                        "header_size": metadata.header_size,
                        "carrier_psnr_db": metrics["carrier_psnr_db"],
                        "log2_psnr_db": metrics["log2_psnr_db"],
                        "mean_relative_error": metrics["mean_relative_error"],
                        "max_relative_error": metrics["max_relative_error"],
                        "changed_pixel_count": metrics["changed_pixel_count"],
                        "log2_skipped_count": metrics["log2_skipped_count"],
                        "relative_error_skipped_count": metrics[
                            "relative_error_skipped_count"
                        ],
                        "exact_image_recovery": exact_image,
                        "exact_message_recovery": exact_message,
                        "ordering_mode": metadata.ordering_mode,
                        "two_pass": two_pass,
                        "status": "success",
                    })
                    rows.append(row)

    report = {
        "experiment": "hdr_uint16_method_comparison",
        "methods": list(METHODS),
        "payload_sizes": list(payload_sizes),
        "rows": rows,
    }
    _write_reports(report, report_dir)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-pass", action="store_true")
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORT_DIR,
    )
    args = parser.parse_args()
    print(json.dumps(
        _safe_json(run_compare(
            report_dir=args.report_dir,
            two_pass=args.two_pass,
        )),
        indent=2,
        allow_nan=False,
    ))
