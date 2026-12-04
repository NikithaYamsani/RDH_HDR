import numpy as np
import pytest

from src.hdr.validate import validate_bitcast, validate_ordered_map, validate_decomposition


def test_half_exhaustive_all_methods():
    bits = np.arange(65536, dtype=np.uint16)
    values = bits.view(np.float16)
    for validator in (validate_bitcast, validate_ordered_map, validate_decomposition):
        report = validator("float16", values)
        assert report["total_samples"] == 65536
        assert report["exact_matches"] == 65536
        assert report["failure_count"] == 0
        assert report["recovery_percentage"] == 100.0
        assert report["lossless"]


def test_float_representative_all_methods_and_special_values():
    patterns = set()
    for sign in (0, 1):
        base = sign << 31
        patterns.update(base | x for x in (
            0x00000000, 0x00000001, 0x007FFFFF, 0x00800000, 0x00800001,
            0x3F800000, 0x7F7FFFFF, 0x7F800000, 0x7FC00000,
            0x7FA12345, 0x7F800001,
        ))
    rng = np.random.default_rng(1234)
    patterns.update(int(x) for x in rng.integers(0, 1 << 32, size=1000, dtype=np.uint32))
    values = np.asarray(sorted(patterns), dtype=np.uint32).view(np.float32)
    for validator in (validate_bitcast, validate_ordered_map, validate_decomposition):
        report = validator("float32", values)
        assert report["failure_count"] == 0
        assert report["recovery_percentage"] == 100.0
        assert report["lossless"]
