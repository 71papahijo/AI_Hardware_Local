"""Measure one V4 burst at several sizes. Put all four scripts next to v4.py."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from v4 import V4


def timed(device, fn):
    frames, wire = device.calls, device.bytes
    start = perf_counter_ns()
    result = fn()
    elapsed = (perf_counter_ns() - start) / 1000
    return result, elapsed, device.calls - frames, device.bytes - wire


def save_table(path, rows):
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(samples):
    return dict(median_us=float(median(samples)),
                p95_us=float(np.percentile(samples, 95)))


def cli(description, run):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--hz", type=int, default=2_000_000,
                        help="requested SPI clock (default: 2000000)")
    parser.add_argument("--runs", type=int, default=15,
                        help="verified samples per case, after one warm-up")
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="parent of a fresh results directory")
    args = parser.parse_args()
    if min(args.hz, args.runs) < 1:
        parser.error("--hz and --runs must be positive")
    directory = args.out / datetime.now().strftime("penalty_%Y%m%d_%H%M%S_%f")
    device = V4(args.hz)
    try:
        directory.mkdir(parents=True)
        print("Results directory:", directory, flush=True)
        run(device, args.hz, args.runs, directory)
    finally:
        device.bus.close()


def execute_frames(device, frames):
    return [device.xfer(*frame) for frame in frames]


def transfer_case(d, hz, runs, direction, slots, group):
    """Same payload in each direction. Each frame starts on a tile boundary."""
    d.configure()
    tiles = np.random.default_rng(19).integers(-120, 121, (slots, 8, 8), dtype=np.int8)
    d.load("B", np.eye(8, dtype=np.int8))
    d.write(15, slots - 1)
    d.write(16, 0)
    d.stream("A", tiles)
    d.run(5)
    payload = tiles.tobytes()
    chunks = [payload[i:i + 64 * group] for i in range(0, len(payload), 64 * group)]
    read = direction == "FPGA_to_CPU"
    frames = [(35 if read else 32, i * group, 0, *(bytes(len(chunk)) if read else chunk))
              for i, chunk in enumerate(chunks)]
    samples = []
    for i in range(runs + 1):
        if not read:
            d.stream("A", np.bitwise_not(tiles))
        result, us, count, wire = timed(d, lambda: execute_frames(d, frames))
        if read:
            returned = b"".join(bytes(part) for part in result)
        else:
            d.run(5)  # Identity GEMM exposes all uploaded A slots through C.
            returned = bytes(d.xfer(35, 0, 0, *bytes(len(payload))))
        if returned != payload or wire != len(payload) + 3 * len(frames) or count != len(frames):
            raise RuntimeError(f"Incorrect {direction} burst: {slots} tiles, {group} per frame")
        if i:
            samples.append(us)
    return dict(direction=direction, requested_hz=hz, runs=runs,
                payload_bytes=len(payload), frames=count, wire_bytes=wire,
                **summary(samples))


def sweep(d, hz, runs, out, shapes, filename):
    rows = []
    for slots, group in shapes:
        for direction in ("CPU_to_FPGA", "FPGA_to_CPU"):
            row = transfer_case(d, hz, runs, direction, slots, group)
            rows.append(row)
            print(f"{direction:12s} {row['payload_bytes']:3d} payload B  "
                  f"{row['frames']} frame(s)  {row['median_us']:.2f} us", flush=True)
    save_table(out / filename, rows)
    return rows


def run(d, hz, runs, out):
    return sweep(d, hz, runs, out, [(n, n) for n in (1, 2, 4, 8)],
                 "01_transfer_size.csv")


if __name__ == "__main__":
    cli(__doc__, run)
