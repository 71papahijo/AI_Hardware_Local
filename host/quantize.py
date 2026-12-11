"""Symmetric per-matrix INT8 quantization for SmallVTA."""

import math


def quantize(matrix):
    """Return (integer matrix, scale), where real ≈ integer × scale."""
    if not matrix or not matrix[0] or any(len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("expected a nonempty rectangular matrix")
    if any(not math.isfinite(value) for row in matrix for value in row):
        raise ValueError("matrix values must be finite")
    peak = max(abs(value) for row in matrix for value in row)
    scale = (peak / 127 or math.ulp(0.0)) if peak else 1.0
    return [[max(-127, min(127, round(value / scale))) for value in row]
            for row in matrix], scale


def dequantize(matrix, scale_a, scale_b):
    """Convert INT32 dot products back to the input matrices' real units."""
    return [[(value * scale_a) * scale_b for value in row] for row in matrix]
