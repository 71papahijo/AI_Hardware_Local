"""Compare end-to-end SmallVTA SPI latency with a Python reference."""

import argparse
import random
from statistics import median
from time import perf_counter

if __package__:
    from .driver import SmallVTA
else:
    from driver import SmallVTA


def reference(a, b):
    return [[sum(x * y for x, y in zip(row, column)) for column in zip(*b)] for row in a]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for dimension in ("m", "n", "k"):
        parser.add_argument(f"--{dimension}", type=int, choices=range(1, 9), default=8)
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--bus", type=int, default=0)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--speed-hz", type=int, default=1_000_000)
    parser.add_argument("--cpu-only", action="store_true")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")

    rng = random.Random(19)
    a = [[rng.randint(-128, 127) for _ in range(args.k)] for _ in range(args.m)]
    b = [[rng.randint(-128, 127) for _ in range(args.n)] for _ in range(args.k)]
    cpu_times = []
    for _ in range(args.runs):
        start = perf_counter()
        expected = reference(a, b)
        cpu_times.append(perf_counter() - start)
    print(f"{args.m}x{args.k} @ {args.k}x{args.n}, {args.runs} runs")
    print(f"Python reference median: {median(cpu_times) * 1e3:.3f} ms")
    if args.cpu_only:
        return

    fpga_times = []
    with SmallVTA(args.bus, args.device, args.speed_hz) as fpga:
        for _ in range(args.runs):
            start = perf_counter()
            result = fpga.matmul(a, b)
            fpga_times.append(perf_counter() - start)
            if result != expected:
                raise SystemExit(f"FPGA mismatch: expected {expected}, got {result}")
    print(f"FPGA median including SPI: {median(fpga_times) * 1e3:.3f} ms")
    print("Each FPGA result matched the reference.")


if __name__ == "__main__":
    main()
