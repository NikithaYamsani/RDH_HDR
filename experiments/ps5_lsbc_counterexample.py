from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

import diag  # noqa: E402
import run_exp as X  # noqa: E402

R = X.R
IMAGE_DIR = ROOT / "standard_test_images"
REPORT_PATH = ROOT / "reports" / "ps5" / "lsbc_counterexample.txt"
IMAGE_NAMES = ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")
BITS_PER_PASS = 10_000
NEIGHBORS = (
    ("left", 0, -1),
    ("lower-left", 1, -1),
    ("below", 1, 0),
    ("lower-right", 1, 1),
    ("right", 0, 1),
)


def spread4(image: np.ndarray, row: int, col: int) -> float:
    return float(
        np.std(
            [
                image[row, col - 1],
                image[row - 1, col],
                image[row, col + 1],
                image[row + 1, col],
            ]
        )
    )


def bits_to_int(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def embedded_header_size(
    marked: np.ndarray,
    encoder_order: list[tuple[int, int]],
) -> int:
    height, width = marked.shape
    mn = int(np.ceil(np.log2(height * width)))
    reverse_order_lsbs = [
        int(marked[row, col]) & 1
        for row, col in reversed(encoder_order)
    ]
    map_bit_length = bits_to_int(reverse_order_lsbs[:mn])
    return map_bit_length + 6 * mn


def compare_orders(
    encoder_order: list[tuple[int, int]],
    decoder_order: list[tuple[int, int]],
    prefix_size: int,
) -> dict[str, int | None]:
    differing_positions = 0
    first_divergence = None
    for index, (encoder_coordinate, decoder_coordinate) in enumerate(
        zip(encoder_order, decoder_order)
    ):
        if encoder_coordinate != decoder_coordinate:
            differing_positions += 1
            if first_divergence is None:
                first_divergence = index

    differing_positions += abs(len(encoder_order) - len(decoder_order))
    prefix_size = min(prefix_size, len(encoder_order), len(decoder_order))
    encoder_prefix = set(encoder_order[:prefix_size])
    decoder_prefix = set(decoder_order[:prefix_size])
    return {
        "differing_positions": differing_positions,
        "first_divergence": first_divergence,
        "prefix_size": prefix_size,
        "encoder_only_prefix_coordinates": len(encoder_prefix - decoder_prefix),
    }


def neighbor_details(
    encoder_input: np.ndarray,
    decoder_input: np.ndarray,
    target: tuple[int, int] | None,
) -> list[str]:
    if target is None:
        return ["First-divergence neighbours: not applicable (orders match)"]

    row, col = target
    lines = [
        f"LSBC-window neighbours around encoder coordinate ({row}, {col}):"
    ]
    for name, row_offset, col_offset in NEIGHBORS:
        neighbor_row = row + row_offset
        neighbor_col = col + col_offset
        before = encoder_input[neighbor_row, neighbor_col]
        after = decoder_input[neighbor_row, neighbor_col]
        lines.append(
            f"  {name} ({neighbor_row}, {neighbor_col}): "
            f"encoder-input={before:g}, decoder-input={after:g}, "
            f"changed={bool(before != after)}"
        )
    return lines


def compare_pass(
    encoder_input: np.ndarray,
    decoder_input: np.ndarray,
    marked_output: np.ndarray,
    pass_number: int,
    encoder_order: list[tuple[int, int]],
    complexity_fn,
    ordering_name: str,
) -> tuple[list[str], dict[str, int | None]]:
    decoder_order = diag.order(decoder_input, pass_number, complexity_fn)
    header_size = embedded_header_size(marked_output, encoder_order)
    requested_prefix_size = BITS_PER_PASS + header_size
    result = compare_orders(
        encoder_order,
        decoder_order,
        requested_prefix_size,
    )
    first_divergence = result["first_divergence"]
    encoder_coordinate = (
        encoder_order[first_divergence]
        if first_divergence is not None
        and first_divergence < len(encoder_order)
        else None
    )
    decoder_coordinate = (
        decoder_order[first_divergence]
        if first_divergence is not None
        and first_divergence < len(decoder_order)
        else None
    )
    lines = [
        f"  Pass {pass_number} ({ordering_name})",
        f"    Order length: {len(encoder_order)}",
        f"    Embedded header size: {header_size}",
        f"    Prefix N requested: {requested_prefix_size}",
        f"    Encoder-prefix coordinates absent from decoder prefix: "
        f"{result['encoder_only_prefix_coordinates']}",
        f"    Full-order positions differing: {result['differing_positions']}",
        f"    First divergent index (zero-based): "
        f"{first_divergence if first_divergence is not None else 'none'}",
        f"    Encoder coordinate: {encoder_coordinate}",
        f"    Decoder coordinate: {decoder_coordinate}",
    ]
    lines.extend(
        "    " + item
        for item in neighbor_details(
            encoder_input,
            decoder_input,
            encoder_coordinate,
        )
    )
    return lines, result


def run_ordering(
    cover: np.ndarray,
    prediction0: np.ndarray,
    messages: tuple[np.ndarray, np.ndarray],
    ordering_name: str,
    complexity_fn,
    lsbc_mode: str,
    spread4_override: bool,
) -> tuple[list[str], tuple[int, int] | None]:
    previous_spread = R.calculate_lsbc_spread
    if spread4_override:
        R.calculate_lsbc_spread = spread4
    try:
        encoder_input0 = cover.copy()
        encoder_order0 = diag.order(encoder_input0, 0, complexity_fn)
        marked0 = R.cnn_histogram_shifting(
            encoder_input0,
            prediction0,
            messages[0],
            0,
            use_lsbc=True,
            lsbc_mode=lsbc_mode,
        )

        encoder_input1 = np.asarray(marked0, dtype=np.float64)
        encoder_order1 = diag.order(encoder_input1, 1, complexity_fn)
        prediction1 = X.predict(encoder_input1, 1, False)
        marked1 = R.cnn_histogram_shifting(
            encoder_input1,
            prediction1,
            messages[1],
            1,
            use_lsbc=True,
            lsbc_mode=lsbc_mode,
        )

        pass0_lines, pass0_result = compare_pass(
            encoder_input0,
            np.asarray(marked0, dtype=np.float64),
            marked0,
            0,
            encoder_order0,
            complexity_fn,
            ordering_name,
        )
        pass1_lines, pass1_result = compare_pass(
            encoder_input1,
            np.asarray(marked1, dtype=np.float64),
            marked1,
            1,
            encoder_order1,
            complexity_fn,
            ordering_name,
        )
        return (
            pass0_lines + pass1_lines,
            (
                int(pass0_result["encoder_only_prefix_coordinates"]),
                int(pass1_result["encoder_only_prefix_coordinates"]),
            ),
        )
    finally:
        R.calculate_lsbc_spread = previous_spread


def load_cover(image_path: Path) -> np.ndarray:
    source = cv2.imread(str(image_path))
    if source is None:
        raise RuntimeError(f"Unable to read image: {image_path}")
    return cv2.cvtColor(
        cv2.resize(source, (512, 512), interpolation=cv2.INTER_CUBIC),
        cv2.COLOR_BGR2GRAY,
    ).astype(np.float64)


def main() -> None:
    cases = (
        ("LSBC mean", R.calculate_lsbc, "mean", False),
        ("LSBC spread", R.calculate_lsbc_spread, "spread", False),
        ("spread4", spread4, "spread", True),
    )
    report_lines = [
        "PS-5 LSBC ordering counterexample",
        "Four standard test images, each resized to 512x512 grayscale float64.",
        f"Two sequential embedding passes, {BITS_PER_PASS} payload bits per pass "
        f"({2 * BITS_PER_PASS} total).",
        "Message seed: NumPy RandomState(1234 + 10000), shared across images "
        "and orderings.",
        "Encoder ordering follows code/rdh_fixed.py::_hs_core: column-major "
        "coordinates and stable ascending argsort, computed from each pass input.",
        "Decoder ordering follows code/decode.py::decode_pass via "
        "code/diag.py::order, computed from the marked image at extraction time.",
        "Prefix metric is |encoder_order[:N] - decoder_order[:N]| as sets, "
        "where N = 10,000 + stored header size.",
        "",
        "LSBC window parity relative to target (i, j):",
        "  left (i, j-1): opposite parity",
        "  lower-left (i+1, j-1): same parity",
        "  below (i+1, j): opposite parity",
        "  lower-right (i+1, j+1): same parity",
        "  right (i, j+1): opposite parity",
        "For spread4, left, up, right, and down are all opposite parity.",
        "",
        "Summary (encoder-prefix coordinates absent from decoder prefix; "
        "each value is pass 0 / pass 1):",
    ]
    summaries = []
    message = np.random.RandomState(1234 + BITS_PER_PASS).randint(
        0,
        2,
        size=2 * BITS_PER_PASS,
    )
    messages = (
        message[:BITS_PER_PASS],
        message[BITS_PER_PASS:],
    )
    spread4_failed = False

    for image_name in IMAGE_NAMES:
        cover = load_cover(IMAGE_DIR / image_name)
        prediction0 = X.predict(cover, 0, False)
        for ordering_name, complexity_fn, lsbc_mode, override in cases:
            detail_lines, prefix_counts = run_ordering(
                cover,
                prediction0,
                messages,
                ordering_name,
                complexity_fn,
                lsbc_mode,
                override,
            )
            report_lines.extend(
                [
                    f"### {image_name} - {ordering_name}",
                    *detail_lines,
                    "",
                ]
            )
            summaries.append(
                f"{image_name} | {ordering_name} | "
                f"pass0={prefix_counts[0]} | pass1={prefix_counts[1]}"
            )
            if ordering_name == "spread4" and prefix_counts != (0, 0):
                spread4_failed = True

    summary_heading = (
        "Summary (encoder-prefix coordinates absent from decoder prefix; "
        "each value is pass 0 / pass 1):"
    )
    summary_index = report_lines.index(summary_heading) + 1
    report_lines[summary_index:summary_index] = summaries
    report_text = "\n".join(report_lines).rstrip() + "\n"
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")
    print(report_text, end="")
    if spread4_failed:
        raise AssertionError(
            "Reversible spread4 should have zero prefix-set differences "
            "on both passes"
        )


if __name__ == "__main__":
    main()
