from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import OpenEXR


class UnsupportedEXR(ValueError):
    pass


def _is_supported_pixel_type(channel) -> str:
    pixel_type = channel.type()
    if pixel_type == OpenEXR.PixelType.HALF:
        return "HALF"
    if pixel_type == OpenEXR.PixelType.FLOAT:
        return "FLOAT"
    if pixel_type == OpenEXR.PixelType.UINT:
        return "UINT"
    raise UnsupportedEXR(f"Unsupported pixel type: {pixel_type}")


def inspect_exr(path: str | Path) -> dict:
    exr_path = Path(path)
    if not exr_path.is_file():
        raise FileNotFoundError(exr_path)
    exr = OpenEXR.File(str(exr_path), separate_channels=True)
    headers = [exr.header(i) for i in range(len(exr.parts))]
    if len(exr.parts) != 1:
        raise UnsupportedEXR("Multipart EXR files are unsupported")
    header = headers[0]
    storage = header.get("type")
    if storage == OpenEXR.Storage.tiledimage:
        raise UnsupportedEXR("Tiled EXR files are unsupported")
    if storage in (OpenEXR.Storage.deepscanline, OpenEXR.Storage.deeptile):
        raise UnsupportedEXR("Deep EXR files are unsupported")
    if storage != OpenEXR.Storage.scanlineimage:
        raise UnsupportedEXR(f"Unsupported EXR storage: {storage}")

    channels = exr.channels(0)
    data_window = header["dataWindow"]
    width = int(data_window[1][0] - data_window[0][0] + 1)
    height = int(data_window[1][1] - data_window[0][1] + 1)
    report = {"path": str(exr_path), "width": width, "height": height, "channels": []}

    for name, channel in channels.items():
        pixels = channel.pixels
        pixel_type = _is_supported_pixel_type(channel)
        bits_dtype = np.uint16 if pixel_type == "HALF" else np.uint32 if pixel_type == "FLOAT" else np.uint32
        bit_depth = 16 if pixel_type == "HALF" else 32
        finite = np.isfinite(pixels) if pixel_type != "UINT" else None
        entry = {
            "name": name,
            "pixel_type": pixel_type,
            "bit_depth": bit_depth,
            "x_subsampling": int(channel.xSampling),
            "y_subsampling": int(channel.ySampling),
        }
        if pixel_type == "UINT":
            values = pixels.astype(np.uint32, copy=False)
            entry.update({
                "min": int(values.min()), "max": int(values.max()),
                "mean": float(np.mean(values.astype(np.float64))),
                "stddev": float(np.std(values.astype(np.float64))),
                "nan_count": 0, "pos_infinity_count": 0, "neg_infinity_count": 0,
                "negative_finite_count": 0, "positive_zero_count": int(np.sum(values == 0)),
                "negative_zero_count": 0,
            })
        else:
            dtype = np.float16 if pixel_type == "HALF" else np.float32
            float64 = pixels.astype(np.float64)
            finite_values = float64[np.isfinite(float64)]
            bits = pixels.view(bits_dtype)
            sign_mask = np.uint16(0x8000) if pixel_type == "HALF" else np.uint32(0x80000000)
            finite_mask = np.isfinite(pixels)
            negative_finite = np.count_nonzero(finite_mask & (pixels < 0))
            pos_inf = np.count_nonzero(pixels == np.array(np.inf, dtype=dtype))
            neg_inf = np.count_nonzero(pixels == np.array(-np.inf, dtype=dtype))
            positive_zero = np.count_nonzero((pixels == 0) & ((bits & sign_mask) == 0))
            negative_zero = np.count_nonzero((pixels == 0) & ((bits & sign_mask) != 0))
            entry.update({
                "min": float(np.min(finite_values)) if finite_values.size else None,
                "max": float(np.max(finite_values)) if finite_values.size else None,
                "mean": float(np.mean(finite_values)) if finite_values.size else None,
                "stddev": float(np.std(finite_values)) if finite_values.size else None,
                "nan_count": int(np.count_nonzero(np.isnan(pixels))),
                "pos_infinity_count": int(pos_inf),
                "neg_infinity_count": int(neg_inf),
                "negative_finite_count": int(negative_finite),
                "positive_zero_count": int(positive_zero),
                "negative_zero_count": int(negative_zero),
            })
        report["channels"].append(entry)
    return report


def write_json_csv(report: dict, json_path: str | Path, csv_path: str | Path) -> None:
    json_path, csv_path = Path(json_path), Path(csv_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if json_path:
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    fields = ["name", "pixel_type", "bit_depth", "x_subsampling", "y_subsampling", "min", "max", "mean",
              "stddev", "nan_count", "pos_infinity_count", "neg_infinity_count", "negative_finite_count",
              "positive_zero_count", "negative_zero_count"]
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for channel in report["channels"]:
            writer.writerow({field: channel.get(field) for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect a scanline OpenEXR file")
    parser.add_argument("image")
    parser.add_argument("--json", dest="json_path")
    parser.add_argument("--csv", dest="csv_path")
    args = parser.parse_args()
    try:
        report = inspect_exr(args.image)
    except UnsupportedEXR as exc:
        print(json.dumps({"unsupported": True, "reason": str(exc)}))
        return
    print(json.dumps(report, indent=2))
    if args.json_path:
        json_path = Path(args.json_path)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.csv_path:
        write_json_csv(report, args.json_path or "report.json", args.csv_path)


if __name__ == "__main__":
    main()
