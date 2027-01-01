"""Build PS-5 evaluation tables from the repository's recorded result files."""

import csv
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
HDR_REPORT_DIR = ROOT / "reports" / "hdr"
STAGE5_DIR = ROOT / "reports" / "ps5" / "stage5_trial"
OUTPUT_PATH = ROOT / "reports" / "ps5" / "eval_tables.txt"
NOT_FOUND = "not found in files"

STANDARD_IMAGES = (
    "Lena.bmp",
    "Barbara.bmp",
    "Peppers.bmp",
    "yacht.bmp",
)
PAYLOADS = (10_000, 50_000, 100_000)
README_MEANS = {
    10_000: {
        "CNNP": 55.47,
        "ENC": 55.97,
        "ENC+GT": 56.99,
        "ENC+AT": 57.01,
    },
    50_000: {
        "CNNP": 46.81,
        "ENC": 47.05,
        "ENC+GT": 48.38,
        "ENC+AT": 48.76,
    },
    100_000: {
        "CNNP": 42.54,
        "ENC": 42.65,
        "ENC+GT": 44.12,
        "ENC+AT": 44.49,
    },
}


def _read_json_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected a JSON array of records in {path}")
    return rows


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _number(value: object) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _integer(value: object) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _boolean(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text in ("true", "1", "yes"):
        return True
    if text in ("false", "0", "no"):
        return False
    return None


def _fmt_db(value: float | None) -> str:
    return f"{value:.2f}" if value is not None else NOT_FOUND


def _fmt_exact(row: dict | None) -> str:
    if row is None:
        return NOT_FOUND
    image_exact = _boolean(row.get("image_exact"))
    message_exact = _boolean(row.get("message_exact"))
    if image_exact is None or message_exact is None:
        return NOT_FOUND
    return f"image={str(image_exact).lower()}, message={str(message_exact).lower()}"


def standard_cnnp_crosscheck(
    results_std: list[dict],
) -> tuple[list[str], list[str]]:
    lines = []
    errors = []
    for payload in PAYLOADS:
        values = [
            _number(row.get("psnr"))
            for row in results_std
            if row.get("method") == "CNNP"
            and row.get("image") in STANDARD_IMAGES
            and _integer(row.get("bits")) == payload
        ]
        values = [value for value in values if value is not None]
        expected = README_MEANS[payload]["CNNP"]
        if len(values) != len(STANDARD_IMAGES):
            errors.append(
                f"{payload:,} bits: found {len(values)} standard CNNP PSNR "
                f"records, expected {len(STANDARD_IMAGES)}"
            )
            continue
        observed = statistics.mean(values)
        lines.append(
            f"{payload:,} bits: results_std CNNP mean {observed:.4f} dB; "
            f"README {expected:.2f} dB"
        )
        if abs(observed - expected) > 0.01:
            errors.append(
                f"{payload:,} bits: CNNP mean differs by more than 0.01 dB "
                f"(results_std={observed:.4f}, README={expected:.2f})"
            )
    return lines, errors


def build_table_a(
    results_std: list[dict],
    results_extra: list[dict],
    rev_std: list[dict],
) -> str:
    check_lines, errors = standard_cnnp_crosscheck(results_std)
    if errors:
        raise ValueError("; ".join(errors))

    cnnp_rows = [
        row
        for row in results_std + results_extra
        if row.get("method") == "CNNP" and _number(row.get("psnr")) is not None
    ]
    cnnp_by_key = {
        (row.get("image"), _integer(row.get("bits"))): row
        for row in cnnp_rows
    }
    if len(cnnp_by_key) != len(cnnp_rows):
        raise ValueError("Duplicate CNNP image/payload rows in the result JSON files")

    spread_method = "CNNP+spread4 (reversible)"
    spread_rows = [
        row
        for row in rev_std
        if row.get("method") == spread_method
        and _number(row.get("psnr")) is not None
    ]
    spread_by_key = {
        (row.get("image"), _integer(row.get("bits"))): row
        for row in spread_rows
    }
    exact_by_key = {
        (row.get("image"), _integer(row.get("bits")), row.get("method")): row
        for row in rev_std
    }
    image_names = list(STANDARD_IMAGES)
    image_names.extend(
        sorted(
            {
                row.get("image")
                for row in cnnp_rows
                if row.get("image") not in STANDARD_IMAGES
            }
        )
    )

    lines = [
        "TABLE A — 8-bit PSNR at equal payload",
        "PSNR is dB; payloads are bits. Per-image PSNR uses results_std.json, "
        "results_extra.json and rev_std.json only.",
        "Per-image source coverage: " + ", ".join(image_names),
        "The per-image set is the images with recorded CNNP PSNR rows; recovery "
        "status is reported only where exact flags exist.",
        "ENC row label: ENC (complexity-sorted), repository implementation, "
        "not the original ICNNP code.",
        "OCNNP is a separate predictor label; CNNP+LSBC(mean) and "
        "CNNP+LSBC-spread are different ordering labels, not reversible "
        "spread4 and not an OCNNP+LSBC method.",
        "held_a.json and held_b.json cand_* are omitted because those fields "
        "have no method label and cannot be assigned safely.",
        "",
        "CNNP standard-image cross-check against the README:",
        *check_lines,
        "",
        "Per-image values (missing cells are not found in files):",
        "image | payload_bits | CNNP_dB | reversible_spread4_dB | "
        "spread4_minus_CNNP_dB | CNNP_exact_flags | spread4_exact_flags",
    ]

    for payload in PAYLOADS:
        for image in image_names:
            cnnp = cnnp_by_key.get((image, payload))
            spread = spread_by_key.get((image, payload))
            cnnp_psnr = _number(cnnp.get("psnr")) if cnnp else None
            spread_psnr = _number(spread.get("psnr")) if spread else None
            delta = (
                spread_psnr - cnnp_psnr
                if spread_psnr is not None and cnnp_psnr is not None
                else None
            )
            cnnp_exact = exact_by_key.get((image, payload, "CNNP"))
            spread_exact = exact_by_key.get((image, payload, spread_method))
            lines.append(
                f"{image} | {payload} | {_fmt_db(cnnp_psnr)} | "
                f"{_fmt_db(spread_psnr)} | {_fmt_db(delta)} | "
                f"{_fmt_exact(cnnp_exact)} | {_fmt_exact(spread_exact)}"
            )

    lines.extend(["", "Means and recorded fit/recovery counts:"])
    for payload in PAYLOADS:
        cnnp_values = [
            _number(row.get("psnr"))
            for row in cnnp_rows
            if _integer(row.get("bits")) == payload
        ]
        cnnp_values = [value for value in cnnp_values if value is not None]
        spread_values = [
            _number(row.get("psnr"))
            for row in spread_rows
            if _integer(row.get("bits")) == payload
        ]
        spread_values = [value for value in spread_values if value is not None]
        common_cnnp_values = [
            _number(cnnp_by_key[(image, payload)].get("psnr"))
            for image in STANDARD_IMAGES
            if (image, payload) in cnnp_by_key
        ]
        common_cnnp_values = [value for value in common_cnnp_values if value is not None]
        cnnp_mean = statistics.mean(cnnp_values) if cnnp_values else None
        spread_mean = statistics.mean(spread_values) if spread_values else None
        standard_mean = (
            statistics.mean(common_cnnp_values) if common_cnnp_values else None
        )
        spread_delta = (
            spread_mean - standard_mean
            if spread_mean is not None and standard_mean is not None
            else None
        )

        standard_cnnp_exact = [
            exact_by_key.get((image, payload, "CNNP"))
            for image in STANDARD_IMAGES
        ]
        standard_cnnp_exact = [row for row in standard_cnnp_exact if row is not None]
        standard_spread_exact = [
            exact_by_key.get((image, payload, spread_method))
            for image in STANDARD_IMAGES
        ]
        standard_spread_exact = [row for row in standard_spread_exact if row is not None]
        cnnp_exact_count = sum(
            _boolean(row.get("image_exact")) is True
            and _boolean(row.get("message_exact")) is True
            for row in standard_cnnp_exact
        )
        spread_exact_count = sum(
            _boolean(row.get("image_exact")) is True
            and _boolean(row.get("message_exact")) is True
            for row in standard_spread_exact
        )

        lines.append(
            f"{payload:,} bits — CNNP mean over {len(cnnp_values)} recorded "
            f"PSNR rows: {_fmt_db(cnnp_mean)} dB; fit count across those rows: "
            f"{NOT_FOUND}; exact flags: {cnnp_exact_count}/{len(standard_cnnp_exact)} "
            f"standard images explicitly recorded in rev_std.json, remaining "
            f"image statuses: {NOT_FOUND}."
        )
        lines.append(
            f"{payload:,} bits — reversible spread4 mean over "
            f"{len(spread_values)} recorded images: {_fmt_db(spread_mean)} dB; "
            f"fit/exact image/message recovery: "
            f"{len(standard_spread_exact)}/{spread_exact_count}/"
            f"{spread_exact_count}; delta vs CNNP on the same standard images: "
            f"{_fmt_db(spread_delta)} dB."
        )
        readme = README_MEANS[payload]
        readme_delta_lines = []
        for method in ("ENC", "ENC+GT", "ENC+AT"):
            diff = readme[method] - readme["CNNP"]
            readme_delta_lines.append(
                f"{method}={readme[method]:.2f} dB "
                f"({diff:+.2f} dB vs CNNP)"
            )
        lines.append(
            f"{payload:,} bits — README four-standard-image means (not "
            f"per-image results): CNNP={readme['CNNP']:.2f} dB; "
            + "; ".join(readme_delta_lines)
            + f"; fit/exact counts: {NOT_FOUND} in the permitted mean table."
        )

    lines.extend(
        [
            "",
            "Counts are not inferred from a PSNR row. results_std.json and "
            "results_extra.json contain no fit or exact-recovery fields; "
            "rev_std.json supplies exact flags for the four standard images.",
            "The README reports aggregate recovery prose, but only its listed "
            "four-image method means are used here as requested.",
            "",
        ]
    )
    return "\n".join(lines)


def _table_b_entries(root: Path) -> list[dict]:
    entries = []

    batch_path = root / "reports" / "hdr" / "compare_batch2_combined.csv"
    for row in _read_csv_rows(batch_path):
        entries.append({
            **row,
            "source": "compare_batch2_combined.csv",
            "predictor": "four",
            "predictor_source": "batch commands did not set --predictor",
            "side_information_bits": row.get("side_information_bits", ""),
        })

    fixed_path = (
        root
        / "reports"
        / "hdr"
        / "compare_methods_enc_gt_fixed"
        / "compare_methods.csv"
    )
    for row in _read_csv_rows(fixed_path):
        entries.append({
            **row,
            "source": "compare_methods_enc_gt_fixed/compare_methods.csv",
            "predictor": "four",
            "predictor_source": "explicitly assigned per approved instruction",
            "two_pass": "False",
            "side_information_bits": "0",
        })

    stage5_predictors = {
        "cnn": "cnn",
        "cnn_peck": "cnn",
        "four": "four",
        "four_peck": "four",
    }
    for folder, predictor in stage5_predictors.items():
        path = root / "reports" / "ps5" / "stage5_trial" / folder / "compare_methods.csv"
        for row in _read_csv_rows(path):
            entries.append({
                **row,
                "source": f"stage5_trial/{folder}/compare_methods.csv",
                "predictor": predictor,
                "predictor_source": f"stage5_trial folder name: {folder}",
                "side_information_bits": row.get("side_information_bits", ""),
            })
    return entries


def build_table_b(entries: list[dict]) -> str:
    lines = [
        "TABLE B — HDR side information",
        "header_size and location_map_size are bit positions in the embedded "
        "header; payload_size and side_information_bits are bits.",
        "Total side information is header_size. CNN predictor calibration "
        "bits are already inside header_size; the separate column is labelled "
        "'of which predictor calibration, already inside header_size'.",
        "Fixed fields = header_size - location_map_size. Percentages use "
        "header_size / payload_size and name the payload in each cell.",
        "Predictor labels: compare_batch2_combined rows are four because the "
        "batch commands did not set --predictor; enc_gt_fixed rows are four "
        "and single-pass per the approved instruction; stage5_trial labels "
        "come from the parent folder.",
        "No location-map all-zero property is inferred; the source files have "
        "no all-zero indicator.",
        "",
        "source | image | channel | method | predictor | two_pass | "
        "payload_size_bits | header_size_bits | location_map_size_bits | "
        "fixed_fields_bits | side_information_bits (of which predictor "
        "calibration, already inside header_size) | total_side_information_bits "
        "| percent_of_payload",
    ]
    for row in entries:
        payload = _integer(row.get("payload_size"))
        header_size = _integer(row.get("header_size"))
        location_map_size = _integer(row.get("location_map_size"))
        side_bits = _integer(row.get("side_information_bits"))
        fixed_fields = (
            header_size - location_map_size
            if header_size is not None and location_map_size is not None
            else None
        )
        percent = (
            f"{header_size / payload * 100:.2f}% of {payload:,} bits"
            if header_size is not None and payload not in (None, 0)
            else NOT_FOUND
        )
        two_pass = _boolean(row.get("two_pass"))
        lines.append(
            " | ".join(
                (
                    str(row.get("source", NOT_FOUND)),
                    str(row.get("image", NOT_FOUND)),
                    str(row.get("channel", NOT_FOUND)),
                    str(row.get("method", NOT_FOUND)),
                    str(row.get("predictor", NOT_FOUND)),
                    str(two_pass).lower() if two_pass is not None else NOT_FOUND,
                    str(payload) if payload is not None else NOT_FOUND,
                    str(header_size) if header_size is not None else NOT_FOUND,
                    (
                        str(location_map_size)
                        if location_map_size is not None
                        else NOT_FOUND
                    ),
                    str(fixed_fields) if fixed_fields is not None else NOT_FOUND,
                    str(side_bits) if side_bits is not None else NOT_FOUND,
                    str(header_size) if header_size is not None else NOT_FOUND,
                    percent,
                )
            )
        )
    lines.extend(
        [
            "",
            "Counted: embedded header bit positions (including the encoded "
            "location map and any fixed header fields) as total side "
            "information. The predictor-calibration count is shown separately "
            "as a subset already inside that header. Not counted: payload "
            "bits, carrier pixels outside the header, or runtime/metadata.",
            "",
        ]
    )
    return "\n".join(lines)


def build_report(
    results_std: list[dict],
    results_extra: list[dict],
    rev_std: list[dict],
    hdr_entries: list[dict],
) -> str:
    return "\n".join(
        (
            build_table_a(results_std, results_extra, rev_std),
            build_table_b(hdr_entries),
        )
    )


def main() -> int:
    results_std = _read_json_rows(RESULTS_DIR / "results_std.json")
    results_extra = _read_json_rows(RESULTS_DIR / "results_extra.json")
    rev_std = _read_json_rows(RESULTS_DIR / "rev_std.json")
    check_lines, errors = standard_cnnp_crosscheck(results_std)
    print("CNNP standard-image cross-check:")
    for line in check_lines:
        print(line)
    if errors:
        for error in errors:
            print(f"ERROR: {error}")
        return 1

    report = build_report(
        results_std,
        results_extra,
        rev_std,
        _table_b_entries(ROOT),
    )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nWrote {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
