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
from src.hdr.metrics import (
    PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
    hdr_distortion_metrics,
)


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
    if json_path.exists():
        raise FileExistsError("Refusing to overwrite an existing compare_methods report")
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(_safe_json(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _base_row(
    image: str,
    width: int | None,
    height: int | None,
    channel: str,
    method: str,
    payload_size: int,
    side_information_bits: int = 0,
) -> dict:
    return {
        "image": image,
        "width": width,
        "height": height,
        "channel": channel,
        "method": method,
        "ordering_mode": "raster" if method == "baseline" else "enc",
        "compact_header": False,
        "payload_size": payload_size,
        "side_information_bits": side_information_bits,
        "payload_capacity": None,
        "total_capacity": None,
        "threshold_negative": None,
        "threshold_positive": None,
        "location_map_size": None,
        "header_size": None,
        "embedding_time_seconds": None,
        "extraction_time_seconds": None,
        "carrier_psnr_db": None,
        "log2_psnr_db": None,
        "pu_psnr_db": None,
        "pu_peak_luminance_cd_m2": PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
        "pu_clamped_low_frac": None,
        "pu_clamped_high_frac": None,
        "pu_excluded_nan_count": None,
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
    image_names: Iterable[str] | None = None,
    channel_names: Iterable[str] | None = None,
    methods: Iterable[str] | None = None,
    predictor: str = "four",
    compact_header: bool = False,
) -> dict:
    rows = []
    dataset_dir = Path(dataset_dir)
    report_dir = Path(report_dir)
    payload_sizes = tuple(int(size) for size in payload_sizes)
    selected_methods = tuple(METHODS if methods is None else methods)
    if predictor not in ("four", "cnn"):
        raise ValueError("Predictor must be 'four' or 'cnn'")
    if predictor == "cnn" and two_pass:
        raise ValueError("predictor='cnn' does not support two-pass runs")
    invalid_methods = sorted(set(selected_methods) - set(METHODS))
    if invalid_methods:
        raise ValueError(f"Unsupported method(s): {', '.join(invalid_methods)}")
    if predictor == "cnn" and "baseline" in selected_methods:
        raise ValueError("predictor='cnn' supports only methods 'enc' and 'enc_gt'")
    side_information_bits = 8 if predictor == "cnn" else 0
    selected_channels = None if channel_names is None else set(channel_names)
    available_images = {
        path.name: path for path in sorted(dataset_dir.glob("*.exr"))
    }
    if image_names is None:
        selected_images = list(available_images.values())
    else:
        requested_images = tuple(image_names)
        missing_images = sorted(set(requested_images) - available_images.keys())
        if missing_images:
            raise FileNotFoundError(
                f"EXR image(s) not found in {dataset_dir}: "
                + ", ".join(missing_images)
            )
        selected_images = [available_images[name] for name in requested_images]

    output_json = report_dir / "compare_methods.json"
    output_csv = report_dir / "compare_methods.csv"
    if output_json.exists() or output_csv.exists():
        raise FileExistsError("Refusing to overwrite an existing compare_methods report")

    report_dir.mkdir(parents=True, exist_ok=True)
    fields = sorted(set(_base_row("", None, None, "", "", 0)) | {"original_dtype", "error"})
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        csv.DictWriter(handle, fieldnames=fields).writeheader()
        handle.flush()

    def record_row(row: dict, started: float | None = None) -> None:
        elapsed = 0.0 if started is None else time.perf_counter() - started
        row.setdefault("side_information_bits", side_information_bits)
        row.setdefault("compact_header", False)
        rows.append(row)
        with output_csv.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writerow({field: row.get(field, "") for field in fields})
            handle.flush()
        print(
            f"{row.get('image', '-')} channel={row.get('channel', '-')} "
            f"method={row.get('method', '-')} "
            f"two_pass={row.get('two_pass', False)} "
            f"payload={row.get('payload_size', '-')} "
            f"seconds={elapsed:.3f} status={row.get('status', '-')}",
            flush=True,
        )

    pass_modes = (False, True) if two_pass else (False,)
    for exr_path in selected_images:
        try:
            exr = OpenEXR.File(str(exr_path), separate_channels=True)
            if len(exr.parts) != 1:
                record_row({
                    "image": exr_path.name,
                    "status": "unsupported_multipart",
                    "two_pass": False,
                })
                continue
            header = exr.header(0)
            if header.get("type") != OpenEXR.Storage.scanlineimage:
                record_row({
                    "image": exr_path.name,
                    "status": "unsupported_storage",
                    "two_pass": False,
                })
                continue
            data_window = header["dataWindow"]
            width = int(data_window[1][0] - data_window[0][0] + 1)
            height = int(data_window[1][1] - data_window[0][1] + 1)
            channels = [
                (name, channel, channel.pixels)
                for name, channel in exr.channels(0).items()
            ]
        except (OSError, RuntimeError, ValueError, KeyError, IndexError) as exc:
            record_row({
                "image": exr_path.name,
                "status": "read_error",
                "error": str(exc),
                "two_pass": False,
            })
            continue

        for channel_name, channel, original_half in channels:
            if selected_channels is not None and channel_name not in selected_channels:
                continue
            for payload_size in payload_sizes:
                for method in selected_methods:
                    for pass_mode in pass_modes:
                        row = _base_row(
                            exr_path.name, width, height, channel_name, method,
                            int(payload_size), side_information_bits,
                        )
                        row_started = time.perf_counter()
                        row["two_pass"] = pass_mode
                        row["compact_header"] = bool(
                            compact_header and method in ("enc", "enc_gt")
                        )
                        row["original_dtype"] = str(original_half.dtype)
                        if channel.type() != OpenEXR.PixelType.HALF:
                            row["status"] = "unsupported_pixel_type"
                            record_row(row, row_started)
                            continue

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
                                two_pass=pass_mode,
                                predictor=predictor,
                                compact_header=row["compact_header"],
                            )
                        except HdrCapacityError as exc:
                            row["embedding_time_seconds"] = time.perf_counter() - started
                            row["status"] = "capacity_failure"
                            row["error"] = str(exc)
                            record_row(row, row_started)
                            continue
                        row["embedding_time_seconds"] = time.perf_counter() - started

                        marked_half = mapped_uint16_to_half(marked_carrier)
                        started = time.perf_counter()
                        restored_carrier, extracted_payload, extraction_metadata = extract_uint16(
                            marked_carrier,
                            parity=0,
                            two_pass=pass_mode,
                            predictor=predictor,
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
                            carrier,
                            marked_carrier,
                            original_half,
                            marked_half,
                            pu_peak_luminance_cd_m2=PU21_DEFAULT_PEAK_LUMINANCE_CD_M2,
                        )
                        total_capacity = (
                            sum(pass_metadata.capacity for pass_metadata in metadata.pass_metadata)
                            if metadata.two_pass
                            else metadata.capacity
                        )
                        row.update({
                            "payload_capacity": metadata.capacity,
                            "total_capacity": total_capacity,
                            "threshold_negative": metadata.threshold_negative,
                            "threshold_positive": metadata.threshold_positive,
                            "location_map_size": metadata.location_map_size,
                            "header_size": metadata.header_size,
                            "carrier_psnr_db": metrics["carrier_psnr_db"],
                            "log2_psnr_db": metrics["log2_psnr_db"],
                            "pu_psnr_db": metrics["pu_psnr_db"],
                            "pu_peak_luminance_cd_m2": metrics[
                                "pu_peak_luminance_cd_m2"
                            ],
                            "pu_clamped_low_frac": metrics["pu_clamped_low_frac"],
                            "pu_clamped_high_frac": metrics["pu_clamped_high_frac"],
                            "pu_excluded_nan_count": metrics["pu_excluded_nan_count"],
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
                            "two_pass": metadata.two_pass,
                            "status": "success",
                        })
                        record_row(row, row_started)

    report = {
        "experiment": "hdr_uint16_method_comparison",
        "methods": list(selected_methods),
        "payload_sizes": list(payload_sizes),
        "rows": rows,
    }
    _write_reports(report, report_dir)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--two-pass", action="store_true")
    parser.add_argument("--compact-header", action="store_true")
    parser.add_argument(
        "--predictor",
        choices=("four", "cnn"),
        default="four",
    )
    parser.add_argument("--images", nargs="+")
    parser.add_argument("--channels", nargs="+")
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--payloads", nargs="+", type=int, default=PAYLOAD_SIZES)
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=REPORT_DIR,
    )
    args = parser.parse_args()
    if args.predictor == "cnn" and args.two_pass:
        parser.error("--predictor cnn cannot be used with --two-pass")
    if args.predictor == "cnn" and (
        args.methods is None or "baseline" in args.methods
    ):
        parser.error("--predictor cnn requires --methods enc and/or enc_gt")
    print(json.dumps(
        _safe_json(run_compare(
            report_dir=args.report_dir,
            payload_sizes=args.payloads,
            two_pass=args.two_pass,
            image_names=args.images,
            channel_names=args.channels,
            methods=args.methods,
            predictor=args.predictor,
            compact_header=args.compact_header,
        )),
        indent=2,
        allow_nan=False,
    ))
