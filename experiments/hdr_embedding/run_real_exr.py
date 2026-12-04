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


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "datasets" / "hdr"
REPORT_DIR = ROOT / "reports" / "hdr"
IMAGE_NAMES = ("LuxoDoubleChecker.exr", "NiagaraFalls.exr", "PeckLake.exr")


def run_real() -> dict:
    rows = []
    for filename in IMAGE_NAMES:
        path = DATASET_DIR / filename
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
            for payload_size in (1000,):
                payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
                started = time.perf_counter_ns()
                try:
                    watermarked_carrier, metadata = embed_uint16(carrier, payload, parity=0)
                    embedding_time = (time.perf_counter_ns() - started) / 1e9
                    started = time.perf_counter_ns()
                    restored_carrier, extracted_payload, _ = extract_uint16(watermarked_carrier, parity=0)
                    extraction_time = (time.perf_counter_ns() - started) / 1e9
                    restored_bits = float_to_bits(mapped_uint16_to_half(restored_carrier), "float16")
                    image_ok = bool(np.array_equal(original_bits, restored_bits))
                    message_ok = bool(np.array_equal(payload, extracted_payload))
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
                        "embedding_time_seconds": embedding_time,
                        "extraction_time_seconds": extraction_time,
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
    (REPORT_DIR / "embedding_real.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (REPORT_DIR / "embedding_real.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    print(json.dumps(run_real(), indent=2))
