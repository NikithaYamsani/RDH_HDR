from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import OpenEXR

from src.hdr.bitcast import bits_to_float, float_to_bits
from src.hdr.decompose import decompose, reconstruct
from src.hdr.ordered_map import inverse_map_bits, map_bits


ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "datasets" / "hdr"
REPORT_DIR = ROOT / "reports" / "hdr"


def median_seconds(operation, repeats: int = 5) -> float:
    durations = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        operation()
        durations.append((time.perf_counter_ns() - start) / 1e9)
    return float(np.median(durations))


def load_channel_data(path: Path) -> dict:
    exr = OpenEXR.File(str(path), separate_channels=True)
    if len(exr.parts) != 1:
        return {"unsupported": "multipart"}
    header = exr.header(0)
    if header.get("type") != OpenEXR.Storage.scanlineimage:
        return {"unsupported": str(header.get("type"))}
    data_window = header["dataWindow"]
    width = int(data_window[1][0] - data_window[0][0] + 1)
    height = int(data_window[1][1] - data_window[0][1] + 1)
    channels = []
    for name, channel in exr.channels(0).items():
        pixel_type = channel.type()
        if pixel_type == OpenEXR.PixelType.HALF:
            type_name = "HALF"
        elif pixel_type == OpenEXR.PixelType.FLOAT:
            type_name = "FLOAT"
        elif pixel_type == OpenEXR.PixelType.UINT:
            type_name = "UINT"
        else:
            type_name = str(pixel_type)
        channels.append({
            "name": name,
            "pixel_type": type_name,
            "x_subsampling": int(channel.xSampling),
            "y_subsampling": int(channel.ySampling),
            "pixels": channel.pixels,
        })
    return {"width": width, "height": height, "channels": channels}


def channel_statistics(pixels: np.ndarray, pixel_type: str) -> dict:
    if pixel_type == "UINT":
        uints = pixels.astype(np.uint32, copy=False)
        finite = uints.astype(np.float64)
        return {
            "pixel_count": int(uints.size),
            "minimum_finite": int(uints.min()),
            "maximum_finite": int(uints.max()),
            "nan_count": 0,
            "positive_infinity_count": 0,
            "negative_infinity_count": 0,
            "negative_finite_count": 0,
            "positive_zero_count": int(np.count_nonzero(uints == 0)),
            "negative_zero_count": 0,
        }

    dtype = np.dtype(np.float16 if pixel_type == "HALF" else np.float32)
    bits_dtype = np.dtype(np.uint16 if pixel_type == "HALF" else np.uint32)
    finite_mask = np.isfinite(pixels)
    finite_values = pixels[finite_mask].astype(np.float64)
    bits = pixels.view(bits_dtype)
    sign_mask = np.uint16(0x8000) if pixel_type == "HALF" else np.uint32(0x80000000)
    return {
        "pixel_count": int(pixels.size),
        "minimum_finite": float(finite_values.min()) if finite_values.size else None,
        "maximum_finite": float(finite_values.max()) if finite_values.size else None,
        "nan_count": int(np.count_nonzero(np.isnan(pixels))),
        "positive_infinity_count": int(np.count_nonzero(pixels == np.array(np.inf, dtype=dtype))),
        "negative_infinity_count": int(np.count_nonzero(pixels == np.array(-np.inf, dtype=dtype))),
        "negative_finite_count": int(np.count_nonzero(finite_mask & (pixels < 0))),
        "positive_zero_count": int(np.count_nonzero((pixels == 0) & ((bits & sign_mask) == 0))),
        "negative_zero_count": int(np.count_nonzero((pixels == 0) & ((bits & sign_mask) != 0))),
    }


def ordered_ordering(values: np.ndarray, dtype: str) -> dict:
    dtype = np.dtype(dtype)
    valid = ~np.isnan(values)
    values = values[valid]
    if values.size < 2:
        return {
            "score": 1.0,
            "failure_count": 0,
            "negative_value_count": int(np.count_nonzero(values < 0)),
            "subnormal_count": 0,
            "normal_count": 0,
            "negative_zero_count": int(np.count_nonzero((values == 0) & ((values.view(np.uint16 if dtype == np.dtype(np.float16) else np.uint32) & (np.uint16(0x8000) if dtype == np.dtype(np.float16) else np.uint32(0x80000000))) != 0))),
            "positive_zero_count": int(np.count_nonzero((values == 0) & ((values.view(np.uint16 if dtype == np.dtype(np.float16) else np.uint32) & (np.uint16(0x8000) if dtype == np.dtype(np.float16) else np.uint32(0x80000000))) == 0))),
            "around_exponent_boundaries": {},
        }

    bits = float_to_bits(values, str(dtype))
    mapped = map_bits(bits, str(dtype))
    sign_mask = np.uint16(0x8000) if dtype == np.dtype(np.float16) else np.uint32(0x80000000)
    zero_key = np.where(
        values == 0,
        np.where((bits & sign_mask) != 0, -1, 0),
        1,
    )
    order = np.lexsort((zero_key, values))
    ordered_mapped = mapped[order]
    failures = int(np.count_nonzero(ordered_mapped[1:] < ordered_mapped[:-1]))
    pair_count = int(ordered_mapped.size - 1)

    if dtype == np.dtype(np.float16):
        exponent_mask = 0x7C00
        exponent_min_normal = 0x0400
        subnormal_mask = (bits & exponent_mask) == 0
        subnormal = subnormal_mask & (bits & 0x03FF) != 0
        normal = (bits & exponent_mask) != 0
        boundary_patterns = [0x03FF, 0x0400, 0x7BFF, 0x7C00]
        boundary_counts = {f"0x{p:04X}": int(np.count_nonzero(bits == p) + np.count_nonzero(bits == (p | 0x8000))) for p in boundary_patterns}
    else:
        exponent_mask = 0x7F800000
        exponent_min_normal = 0x00800000
        subnormal_mask = (bits & exponent_mask) == 0
        subnormal = subnormal_mask & (bits & 0x007FFFFF) != 0
        normal = (bits & exponent_mask) != 0
        boundary_patterns = [0x007FFFFF, 0x00800000, 0x7F7FFFFF, 0x7F800000]
        boundary_counts = {f"0x{p:08X}": int(np.count_nonzero(bits == p) + np.count_nonzero(bits == (p | 0x80000000))) for p in boundary_patterns}

    neg_zero_mask = ((bits & sign_mask) != 0) & (values == 0)
    pos_zero_mask = ((bits & sign_mask) == 0) & (values == 0)
    return {
        "score": 1.0 - failures / pair_count if pair_count else 1.0,
        "failure_count": failures,
        "pair_count": pair_count,
        "negative_value_count": int(np.count_nonzero(values < 0)),
        "subnormal_count": int(np.count_nonzero(subnormal)),
        "normal_count": int(np.count_nonzero(normal)),
        "negative_zero_count": int(np.count_nonzero(neg_zero_mask)),
        "positive_zero_count": int(np.count_nonzero(pos_zero_mask)),
        "around_exponent_boundaries": boundary_counts,
    }


def integer_ranges(method: str, original_bits: np.ndarray, fields: dict | None, dtype: str) -> dict:
    if method == "decomposition" and fields is not None:
        return {
            "sign": [int(fields["sign"].min()), int(fields["sign"].max())],
            "exponent": [int(fields["exponent"].min()), int(fields["exponent"].max())],
            "mantissa": [int(fields["mantissa"].min()), int(fields["mantissa"].max())],
        }
    return [int(original_bits.min()), int(original_bits.max())]


def evaluate_channel(path: Path, width: int, height: int, channel: dict) -> list[dict]:
    name = channel["name"]
    pixel_type = channel["pixel_type"]
    pixels = channel["pixels"]
    stats = channel_statistics(pixels, pixel_type)
    rows = []
    if pixel_type not in ("HALF", "FLOAT"):
        rows.append({
            "image": path.name,
            "width": width,
            "height": height,
            "channel": name,
            "pixel_type": pixel_type,
            "representation": "not_applicable",
            "suitability_note": "UINT is already an integer representation and requires no float bitcast, ordered mapping, or IEEE decomposition.",
            "integer_range": [int(pixels.min()), int(pixels.max())],
            "integer_type": "uint32",
            "memory_nbytes": int(pixels.nbytes),
            **stats,
        })
        return rows

    dtype = str(pixels.dtype)
    original_bits = float_to_bits(pixels, dtype)
    uint_dtype = "uint16" if dtype == "float16" else "uint32"

    def bitcast_conversion():
        return float_to_bits(pixels, dtype)

    def bitcast_restoration():
        return bits_to_float(original_bits, dtype)

    bitcast_mapped = bitcast_conversion()
    bitcast_restored = bitcast_restoration()
    bitcast_conversion_time = median_seconds(bitcast_conversion)
    bitcast_restoration_time = median_seconds(bitcast_restoration)
    bitcast_restored_bits = bitcast_restored.view(np.uint16 if dtype == "float16" else np.uint32)
    bitcast_mismatches = int(np.count_nonzero(original_bits != bitcast_restored_bits))

    def ordered_conversion():
        return map_bits(original_bits, dtype)

    def ordered_restoration():
        mapped = map_bits(original_bits, dtype)
        recovered = inverse_map_bits(mapped, dtype)
        return bits_to_float(recovered, dtype)

    ordered_mapped = ordered_conversion()
    ordered_restored = ordered_restoration()
    ordered_conversion_time = median_seconds(ordered_conversion)
    ordered_restoration_time = median_seconds(ordered_restoration)
    ordered_restored_bits = ordered_restored.view(np.uint16 if dtype == "float16" else np.uint32)
    ordered_mismatches = int(np.count_nonzero(original_bits != ordered_restored_bits))
    ordering = ordered_ordering(pixels, dtype)

    def decomposition_conversion():
        return decompose(original_bits, dtype)

    def decomposition_restoration():
        fields = decompose(original_bits, dtype)
        recovered = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], dtype)
        return bits_to_float(recovered, dtype)

    fields = decomposition_conversion()
    decomposed_restored = decomposition_restoration()
    decomposition_conversion_time = median_seconds(decomposition_conversion)
    decomposition_restoration_time = median_seconds(decomposition_restoration)
    decomposition_restored_bits = decomposed_restored.view(np.uint16 if dtype == "float16" else np.uint32)
    decomposition_mismatches = int(np.count_nonzero(original_bits != decomposition_restored_bits))

    methods = [
        {
            "representation": "bitcast",
            "exact_recovery_percentage": 100.0 if bitcast_mismatches == 0 else 100.0 * (pixels.size - bitcast_mismatches) / pixels.size,
            "mismatch_count": bitcast_mismatches,
            "conversion_time_seconds": bitcast_conversion_time,
            "restoration_time_seconds": bitcast_restoration_time,
            "memory_nbytes": int(bitcast_mapped.nbytes),
            "integer_range": [int(bitcast_mapped.min()), int(bitcast_mapped.max())],
            "integer_type": uint_dtype,
            "numerical_ordering_score": None,
            "suitability_note": "Exact reversible bit carrier, but raw integer order is not numeric order across the sign boundary.",
        },
        {
            "representation": "ordered_mapping",
            "exact_recovery_percentage": 100.0 if ordered_mismatches == 0 else 100.0 * (pixels.size - ordered_mismatches) / pixels.size,
            "mismatch_count": ordered_mismatches,
            "conversion_time_seconds": ordered_conversion_time,
            "restoration_time_seconds": ordered_restoration_time,
            "memory_nbytes": int(ordered_mapped.nbytes),
            "integer_range": [int(ordered_mapped.min()), int(ordered_mapped.max())],
            "integer_type": uint_dtype,
            "numerical_ordering_score": ordering["score"],
            "numerical_ordering_details": ordering,
            "suitability_note": "Exact reversible unsigned integer carrier with strong numerical ordering, although mapped spacing is uneven across exponents.",
        },
        {
            "representation": "decomposition",
            "exact_recovery_percentage": 100.0 if decomposition_mismatches == 0 else 100.0 * (pixels.size - decomposition_mismatches) / pixels.size,
            "mismatch_count": decomposition_mismatches,
            "conversion_time_seconds": decomposition_conversion_time,
            "restoration_time_seconds": decomposition_restoration_time,
            "memory_nbytes": int(sum(field.nbytes for field in fields.values())),
            "integer_range": integer_ranges("decomposition", original_bits, fields, dtype),
            "integer_type": "uint16 fields" if dtype == "float16" else "uint32 fields",
            "numerical_ordering_score": None,
            "suitability_note": "Exact only if sign, exponent, and mantissa are all retained; field storage is reversible but not directly one unified integer carrier.",
        },
    ]
    for method in methods:
        rows.append({
            "image": path.name,
            "width": width,
            "height": height,
            "channel": name,
            "pixel_type": pixel_type,
            **stats,
            **method,
        })
    return rows


def write_reports(rows: list[dict], image_reports: list[dict]) -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    json_report = {
        "experiment": "real_image_representation",
        "images": image_reports,
        "channels": rows,
        "cnn_suitability": "The existing grayscale 0-255 CNN predictor is not compatible with these integer representations and was not used or modified.",
    }
    json_path = REPORT_DIR / "real_image_representation.json"
    json_path.write_text(json.dumps(json_report, indent=2), encoding="utf-8")

    csv_path = REPORT_DIR / "real_image_representation.csv"
    fields = [
        "image", "width", "height", "channel", "pixel_type", "pixel_count",
        "representation", "exact_recovery_percentage", "mismatch_count",
        "conversion_time_seconds", "restoration_time_seconds", "memory_nbytes",
        "integer_type", "integer_range", "numerical_ordering_score",
        "minimum_finite", "maximum_finite", "nan_count",
        "positive_infinity_count", "negative_infinity_count",
        "negative_finite_count", "positive_zero_count", "negative_zero_count",
        "suitability_note",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = {field: row.get(field) for field in fields}
            output["integer_range"] = json.dumps(output["integer_range"]) if output["integer_range"] is not None else ""
            writer.writerow(output)


def run() -> dict:
    exr_paths = sorted(DATASET_DIR.glob("*.exr"))
    rows = []
    image_reports = []
    for path in exr_paths:
        try:
            loaded = load_channel_data(path)
            if "unsupported" in loaded:
                image_reports.append({
                    "filename": path.name,
                    "unsupported": True,
                    "limitation": loaded["unsupported"],
                })
                continue
            image_report = {
                "filename": path.name,
                "width": loaded["width"],
                "height": loaded["height"],
                "unsupported": False,
                "channels": [],
            }
            for channel in loaded["channels"]:
                stats = channel_statistics(channel["pixels"], channel["pixel_type"])
                image_report["channels"].append({
                    "name": channel["name"],
                    "pixel_type": channel["pixel_type"],
                    "x_subsampling": channel["x_subsampling"],
                    "y_subsampling": channel["y_subsampling"],
                    **stats,
                })
                rows.extend(evaluate_channel(path, loaded["width"], loaded["height"], channel))
            image_reports.append(image_report)
        except Exception as exc:
            image_reports.append({
                "filename": path.name,
                "unsupported": True,
                "limitation": f"{type(exc).__name__}: {exc}",
            })
    write_reports(rows, image_reports)
    return {"images": image_reports, "channels": rows}


if __name__ == "__main__":
    report = run()
    print(json.dumps(report, indent=2))
