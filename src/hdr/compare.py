from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np

from .bitcast import float_to_bits, bits_to_float
from .ordered_map import map_bits, inverse_map_bits
from .decompose import decompose, reconstruct
from .validate import validate_bitcast, validate_ordered_map, validate_decomposition


def half_samples() -> np.ndarray:
    bits = np.arange(65536, dtype=np.uint16)
    return bits.view(np.float16)


def float_samples() -> np.ndarray:
    patterns = set()
    for sign in (0, 1):
        sign_base = sign << 31
        for exponent in range(256):
            for mantissa in (0, 1, 0x3FFFFF, 0x400000, 0x7FFFFF):
                patterns.add(sign_base | (exponent << 23) | mantissa)
        for value in (0x00000001, 0x007FFFFF, 0x00800000, 0x00800001,
                      0x7F7FFFFF, 0x7F800000, 0x7FC00000, 0x7FA12345):
            patterns.add(sign_base | value)
    rng = np.random.default_rng(20251201)
    patterns.update(int(x) for x in rng.integers(0, 1 << 32, size=10000, dtype=np.uint32))
    return np.asarray(list(patterns), dtype=np.uint32).view(np.float32)


def _median_time(operation, repeats: int = 7) -> float:
    times = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        times.append((time.perf_counter_ns() - start) / 1e9)
    return float(np.median(times))


def compare_dtype(dtype: str, samples: np.ndarray) -> dict:
    dtype = np.dtype(dtype)
    original_bits = float_to_bits(samples, str(dtype))

    def bitcast_op():
        recovered = bits_to_float(float_to_bits(samples, str(dtype)), str(dtype))
        return recovered

    def map_op():
        mapped = map_bits(original_bits, str(dtype))
        return bits_to_float(inverse_map_bits(mapped, str(dtype)), str(dtype))

    def decompose_op():
        fields = decompose(original_bits, str(dtype))
        recovered_bits = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], str(dtype))
        return bits_to_float(recovered_bits, str(dtype))

    operations = {
        "bitcast": (bitcast_op, validate_bitcast(dtype.name, samples)),
        "ordered_mapping": (map_op, validate_ordered_map(dtype.name, samples)),
        "decomposition": (decompose_op, validate_decomposition(dtype.name, samples)),
    }
    report = {}
    for name, (operation, validation) in operations.items():
        mapped_bits = operation()
        monotonic_fraction = None
        if name == "ordered_mapping":
            valid = ~np.isnan(samples)
            finite_values = samples[valid]
            if finite_values.size > 1:
                finite_bits = float_to_bits(finite_values, str(dtype))
                order = np.argsort(finite_values, kind="stable")
                mapped = map_bits(finite_bits, str(dtype))
                ordered_mapped = mapped[order]
                monotonic_fraction = float(np.mean(ordered_mapped[1:] >= ordered_mapped[:-1]))
        report[name] = {
            "exact_recovery_percentage": validation["recovery_percentage"],
            "failure_count": validation["failure_count"],
            "bytes_per_sample": dtype.itemsize,
            "median_conversion_restoration_seconds": _median_time(operation),
            "consecutive_non_nan_pair_monotonic_fraction": monotonic_fraction,
        }
    return report


def generate_comparison_reports(output_dir: str | Path = "reports/hdr") -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "HALF": compare_dtype("float16", half_samples()),
        "FLOAT": compare_dtype("float32", float_samples()),
    }
    report["explanation"] = {
        "bitcast": "Bitcast is exact but not numerically monotonic across the sign boundary.",
        "ordered_mapping": "Ordered mapping is exact and monotonic for non-NaN values, but integer spacing is uneven across exponent boundaries.",
        "decomposition": "Decomposition is exact only when all fields are retained.",
        "cnn_suitability": "These representations are reversible data-format preparations. The existing CNN predictor has not been modified or validated for HDR.",
    }
    (output_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    rows = []
    for dtype_name, methods in report.items():
        if dtype_name == "explanation":
            continue
        for method_name, metrics in methods.items():
            rows.append({"dtype": dtype_name, "method": method_name, **metrics})
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["dtype", "method", "exact_recovery_percentage", "failure_count",
                                                    "bytes_per_sample", "median_conversion_restoration_seconds",
                                                    "consecutive_non_nan_pair_monotonic_fraction"])
        writer.writeheader()
        writer.writerows(rows)
    return report


if __name__ == "__main__":
    print(json.dumps(generate_comparison_reports(), indent=2))
