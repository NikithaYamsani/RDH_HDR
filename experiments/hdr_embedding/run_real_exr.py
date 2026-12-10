from __future__ import annotations

import csv
import json
import time
from pathlib import Path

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
PAYLOAD_SIZES = (10_000, 100_000, 500_000)


def run_real() -> dict:
    rows = []
    for path in sorted(DATASET_DIR.glob("*.exr")):
        filename = path.name
        exr = OpenEXR.File(str(path), separate_channels=True)
        header = exr.header(0)
        if len(exr.parts) != 1 or header.get("type") != OpenEXR.Storage.scanlineimage:
            rows.append({"image": filename, "status": "unsupported"})
            continue
        channels = exr.channels(0)
        height = int(exr.header(0)["dataWindow"][1][1] - exr.header(0)["dataWindow"][0][1] + 1)
        width = int(exr.header(0)["dataWindow"][1][0] - exr.header(0)["dataWindow"][0][0] + 1)
        rng = np.random.default_rng(20251201 + sum(map(ord, filename)))
        for channel_name, channel in channels.items():
            pixels = channel.pixels
            if channel.type() != OpenEXR.PixelType.HALF:
                continue
            original_bits = float_to_bits(pixels, "float16")
            carrier = half_to_mapped_uint16(pixels)
            for payload_size in PAYLOAD_SIZES:
                payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
                started = time.perf_counter_ns()
                try:
                    watermarked_carrier, metadata = embed_uint16(carrier, payload, parity=0)
                    embedding_time = (time.perf_counter_ns() - started) / 1e9
                    watermarked_half = mapped_uint16_to_half(watermarked_carrier)
                    started = time.perf_counter_ns()
                    restored_carrier, extracted_payload, _ = extract_uint16(watermarked_carrier, parity=0)
                    extraction_time = (time.perf_counter_ns() - started) / 1e9
                    restored_bits = float_to_bits(mapped_uint16_to_half(restored_carrier), "float16")
                    image_ok = bool(np.array_equal(original_bits, restored_bits))
                    message_ok = bool(np.array_equal(payload, extracted_payload))
                    if not image_ok:
                        raise AssertionError(f"Exact HALF bit-pattern recovery failed for {filename}:{channel_name}")
                    if not message_ok:
                        raise AssertionError(f"Exact payload recovery failed for {filename}:{channel_name}")
                    metrics = hdr_distortion_metrics(
                        carrier,
                        watermarked_carrier,
                        pixels,
                        watermarked_half,
                    )
                    row = {
                        "image": filename,
                        "height": height,
                        "width": width,
                        "channel": channel_name,
                        "original_dtype": "float16",
                        "carrier_dtype": "uint16",
                        "payload_size": payload_size,
                        "payload_capacity": metadata.capacity,
                        "status": "success" if image_ok and message_ok else "failure",
                        "exact_image_recovery_percentage": 100.0 if image_ok else 0.0,
                        "exact_message_recovery_percentage": 100.0 if message_ok else 0.0,
                        "location_map_size": metadata.location_map_size,
                        "header_size": metadata.header_size,
                        "overflow_count": metadata.overflow_count,
                        "underflow_count": metadata.underflow_count,
                        "threshold_positive": metadata.threshold_positive,
                        "threshold_negative": metadata.threshold_negative,
                        "embedding_time_seconds": embedding_time,
                        "extraction_time_seconds": extraction_time,
                        **metrics,
                    }
                except HdrCapacityError as exc:
                    embedding_time = (time.perf_counter_ns() - started) / 1e9
                    row = {
                        "image": filename,
                        "height": height,
                        "width": width,
                        "channel": channel_name,
                        "original_dtype": "float16",
                        "carrier_dtype": "uint16",
                        "payload_size": payload_size,
                        "status": "capacity_failure",
                        "error": str(exc),
                        "exact_image_recovery_percentage": 0.0,
                        "exact_message_recovery_percentage": 0.0,
                        "embedding_time_seconds": embedding_time,
                        "extraction_time_seconds": 0.0,
                    }
                rows.append(row)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "real_exr_uint16_embedding", "rows": rows}
    (REPORT_DIR / "embedding_real_profiled.json").write_text(
        json.dumps(_json_safe(report), indent=2, allow_nan=False),
        encoding="utf-8",
    )
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (REPORT_DIR / "embedding_real_profiled.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return report


def _json_safe(value):
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return "Infinity" if value > 0 else "-Infinity" if value < 0 else None
    return value


if __name__ == "__main__":
    print(json.dumps(run_real(), indent=2))
