"""Compare sequential and batched SmallVTA GEMMs with shared resident weights."""
import argparse
import csv
from datetime import datetime
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np

from v4 import V4


def measure(d, rng, b, size, runs):
    cpu_times, seq_times, batch_times = [], [], []
    sf, bf, sb, bb = [], [], [], []
    correct = 0
    for _ in range(runs):
        xs = rng.integers(-32, 33, (size, 8, 8), dtype=np.int32)
        t = perf_counter_ns()
        expected = np.clip((xs.reshape(-1, 8) @ b) >> 6, -128, 127)
        cpu_times.append((perf_counter_ns() - t) / 1000)

        frames, wire = d.calls, d.bytes
        t = perf_counter_ns()
        outputs = []
        for x in xs:
            d.load('A', x)
            d.run()
            outputs.append(d.read(kind='q'))
        sequential = np.vstack(outputs)
        seq_times.append((perf_counter_ns() - t) / 1000)
        sf.append(d.calls - frames)
        sb.append(d.bytes - wire)

        frames, wire = d.calls, d.bytes
        t = perf_counter_ns()
        batched = d.batch(xs, 1, 'q')
        batch_times.append((perf_counter_ns() - t) / 1000)
        bf.append(d.calls - frames)
        bb.append(d.bytes - wire)

        if (np.array_equal(expected, sequential)
                and np.array_equal(expected, batched)
                and d.cycles() == 80 * size):
            correct += 1

    cpu, seq, bat = map(median, (cpu_times, seq_times, batch_times))
    speedup = seq / bat
    reduction = (1 - bat / seq) * 100
    # Eight lanes at 25 MHz. Each full 8x8 tile takes 80 clocks and 512 MACs.
    core = 80 * size / 25
    mops = size * 1024 / bat
    print(f'Batch {size:2d} | Seq {seq:8.2f} us | Batch {bat:8.2f} us | '
          f'{speedup:.3f}x | Saved {reduction:6.2f}% | Correct {correct}/{runs}',
          flush=True)
    return [size, runs, cpu, seq, bat, speedup, reduction, median(sf), median(bf),
            median(sb), median(bb), core, mops, correct]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hz', type=int, default=3750000)
    parser.add_argument('--runs', type=int, default=100)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.hz < 1:
        parser.error('Runs and frequency must be positive')
    path = args.output or Path('batch_scaling.csv')
    if not args.output and path.exists():
        path = Path(datetime.now().strftime('batch_scaling_%Y%m%d_%H%M%S_%f.csv'))

    d = V4(args.hz)
    try:
        d.configure(6)
        rng = np.random.default_rng(19)
        b = rng.integers(-32, 33, (8, 8), dtype=np.int32)
        d.load('B', b)
        with path.open('x', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['batch_size', 'runs', 'cpu_us', 'sequential_us',
                             'batch_us', 'speedup_vs_sequential', 'latency_reduction_percent',
                             'sequential_frames', 'batch_frames', 'sequential_bytes',
                             'batch_bytes', 'core_us', 'batch_mops', 'correct'])
            for size in range(1, 17):
                writer.writerow(measure(d, rng, b, size, args.runs))
                file.flush()
    finally:
        d.bus.close()
    print('Saved', path)


if __name__ == '__main__':
    main()
