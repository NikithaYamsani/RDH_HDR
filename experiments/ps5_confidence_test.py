"""Does CNN/four-neighbour disagreement pick easier pixels than ENC? No embedding.

Usage (from the repo root):
  python -m experiments.ps5_confidence_test LuxoDoubleChecker.exr R
"""
import sys
from pathlib import Path

import numpy as np
import OpenEXR

from src.hdr.hdr_roundtrip import half_to_mapped_uint16
from src.hdr.integer_predictor import (
    embeddable_coordinates, enc_complexity, predict_four_orthogonal)
from src.hdr.predictor import predict_uint16

ROOT = Path(__file__).resolve().parents[1]


def order(score):
    return np.lexsort((np.arange(score.size), score))


def rank(score):
    ranks = np.empty(score.size, dtype=np.int64)
    ranks[order(score)] = np.arange(score.size)
    return ranks


def main(image, channel, parity=0):
    exr = OpenEXR.File(str(ROOT / "datasets" / "hdr" / image), separate_channels=True)
    carrier = half_to_mapped_uint16(exr.channels(0)[channel].pixels)

    coords = embeddable_coordinates(carrier.shape, parity)
    rows, cols = coords.T
    four = predict_four_orthogonal(carrier)

    # The CNN pass takes minutes, so keep its output between runs.
    cache = (ROOT / "reports" / "ps5" / "cache"
             / f"{Path(image).stem}_{channel}_p{parity}_cnn.npz")
    if cache.exists():
        saved = np.load(cache)
        cnn, bias = saved["cnn"], int(saved["bias"])
    else:
        cnn, bias = predict_uint16(carrier, predictor="cnn", parity=parity)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cache, cnn=cnn, bias=bias)

    actual = carrier[rows, cols].astype(np.int64)
    f = four[rows, cols].astype(np.int64)
    c = cnn[rows, cols].astype(np.int64)

    four_error = np.abs(actual - f)
    cnn_error = np.abs(actual - c)
    gap = np.abs(c - f)
    enc = enc_complexity(carrier, coords)

    print(f"{image} {channel}  bias={bias}  pixels={four_error.size}")
    # Should be close to 0. If it is near the bias (about 90), the CNN here is
    # not bias-corrected and the gap includes the offset.
    print(f"mean signed (cnn - actual) = {np.mean(c - actual):.2f}")
    print(f"mean signed (four - actual) = {np.mean(f - actual):.2f}")

    rng = np.random.default_rng(1234)
    orders = {
        "enc": order(enc),
        "cnn_gap": order(gap),
        "cnn_gap_desc": order(-gap),
        "enc+gap": order(rank(enc) + rank(gap)),
        "random": rng.permutation(four_error.size),
        "best_possible": order(four_error),  # oracle, not decodable: ceiling only
    }
    print("first_n,order,four_mae,four_le1,cnn_mae,cnn_le1")
    for n in (10_000, 100_000, 500_000):
        for name, idx in orders.items():
            e, g = four_error[idx[:n]], cnn_error[idx[:n]]
            print(f"{n},{name},{e.mean():.3f},{(e <= 1).mean():.4f},"
                  f"{g.mean():.3f},{(g <= 1).mean():.4f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])