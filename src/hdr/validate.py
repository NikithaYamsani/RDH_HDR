from __future__ import annotations

import numpy as np

from .bitcast import float_to_bits, bits_to_float
from .ordered_map import map_bits, inverse_map_bits
from .decompose import decompose, reconstruct


def _report(original: np.ndarray, recovered: np.ndarray, dtype: np.dtype, display_limit: int = 20) -> dict:
    original = original.astype(dtype)
    recovered = recovered.astype(dtype)
    if dtype == np.dtype(np.float16):
        a = original.view(np.uint16)
        b = recovered.view(np.uint16)
        width = "04X"
    else:
        a = original.view(np.uint32)
        b = recovered.view(np.uint32)
        width = "08X"
    matches = int(np.sum(a == b))
    mismatch_indices = np.flatnonzero(a != b)
    mismatches = [{"original": format(int(a[i]), width), "recovered": format(int(b[i]), width)}
                  for i in mismatch_indices[:display_limit]]
    total = int(a.size)
    return {
        "total_samples": total,
        "exact_matches": matches,
        "failure_count": total - matches,
        "recovery_percentage": (100.0 * matches / total) if total else 100.0,
        "lossless": matches == total,
        "mismatches": mismatches,
        "mismatches_full_count": int(mismatch_indices.size),
    }


def validate_bitcast(dtype: str, samples: np.ndarray) -> dict:
    dtype = np.dtype(dtype)
    bits = float_to_bits(samples, str(dtype))
    recovered = bits_to_float(bits, str(dtype))
    return _report(samples, recovered, dtype)


def validate_ordered_map(dtype: str, samples: np.ndarray) -> dict:
    dtype = np.dtype(dtype)
    original_bits = float_to_bits(samples, str(dtype))
    mapped = map_bits(original_bits, str(dtype))
    recovered_bits = inverse_map_bits(mapped, str(dtype))
    recovered = bits_to_float(recovered_bits, str(dtype))
    return _report(samples, recovered, dtype)


def validate_decomposition(dtype: str, samples: np.ndarray) -> dict:
    dtype = np.dtype(dtype)
    original_bits = float_to_bits(samples, str(dtype))
    fields = decompose(original_bits, str(dtype))
    recovered_bits = reconstruct(fields["sign"], fields["exponent"], fields["mantissa"], str(dtype))
    recovered = bits_to_float(recovered_bits, str(dtype))
    return _report(samples, recovered, dtype)
