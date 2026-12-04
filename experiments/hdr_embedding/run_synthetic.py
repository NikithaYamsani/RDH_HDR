from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from src.hdr.hdr_embed import HdrCapacityError, embed_uint16
from src.hdr.hdr_extract import extract_uint16


ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "hdr"


def run_synthetic() -> dict:
    rng = np.random.default_rng(20251201)
    sizes = [(16, 16), (32, 32), (64, 64), (128, 128)]
    kinds = ("constant", "random", "gradient", "boundaries", "repeated")
    payload_sizes = (1000, 5000, 10000)
    rows = []
    for shape in sizes:
        for kind in kinds:
            if kind == "constant":
                carrier = np.full(shape, 32768, dtype=np.uint16)
            elif kind == "random":
                carrier = rng.integers(0, 65536, size=shape, dtype=np.uint32).astype(np.uint16)
            elif kind == "gradient":
                carrier = (np.arange(shape[0] * shape[1], dtype=np.uint32).reshape(shape) % 65536).astype(np.uint16)
            elif kind == "boundaries":
                carrier = rng.integers(1, 65534, size=shape, dtype=np.uint32).astype(np.uint16)
                carrier.flat[0] = 0
                carrier.flat[-1] = 65535
            else:
                carrier = np.resize(np.array([0, 1, 32767, 32768, 65534, 65535], dtype=np.uint16), shape)
            for payload_size in payload_sizes:
                payload = rng.integers(0, 2, size=payload_size, dtype=np.uint8)
                started = time.perf_counter_ns()
                try:
                    watermarked, metadata = embed_uint16(carrier, payload, parity=0)
                    embedding_time = (time.perf_counter_ns() - started) / 1e9
                    started = time.perf_counter_ns()
                    restored, extracted, _ = extract_uint16(watermarked, parity=0)
                    extraction_time = (time.perf_counter_ns() - started) / 1e9
                    carrier_ok = bool(np.array_equal(carrier, restored))
                    message_ok = bool(np.array_equal(payload, extracted))
                    row = {
                        "shape": f"{shape[0]}x{shape[1]}",
                        "kind": kind,
                        "payload_size": payload_size,
                        "status": "success" if carrier_ok and message_ok else "failure",
                        "capacity": metadata.capacity,
                        "threshold_positive": metadata.threshold_positive,
                        "threshold_negative": metadata.threshold_negative,
                        "location_map_size": metadata.location_map_size,
                        "header_size": metadata.header_size,
                        "overflow_count": metadata.overflow_count,
                        "underflow_count": metadata.underflow_count,
                        "carrier_exact_recovery": carrier_ok,
                        "message_exact_recovery": message_ok,
                        "embedding_time_seconds": embedding_time,
                        "extraction_time_seconds": extraction_time,
                    }
                except HdrCapacityError as exc:
                    embedding_time = (time.perf_counter_ns() - started) / 1e9
                    row = {
                        "shape": f"{shape[0]}x{shape[1]}",
                        "kind": kind,
                        "payload_size": payload_size,
                        "status": "capacity_failure",
                        "error": str(exc),
                        "carrier_exact_recovery": False,
                        "message_exact_recovery": False,
                        "embedding_time_seconds": embedding_time,
                        "extraction_time_seconds": 0.0,
                    }
                rows.append(row)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report = {"experiment": "synthetic_uint16_embedding", "rows": rows}
    (REPORT_DIR / "embedding_synthetic.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (REPORT_DIR / "embedding_synthetic.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    print(json.dumps(run_synthetic(), indent=2))
