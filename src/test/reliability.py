"""Check SmallVTA v4 correctness over a sweep of requested SPI frequencies."""
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from benchmark import repeat_cpu
from cnn import cpu_cnn, fpga_cnn, sample
from v4 import V4

FREQUENCIES = (2000000, 3000000, 3500000, 3600000, 3700000, 3750000,
               3800000, 3850000, 3900000, 3950000, 4000000, 4250000,
               4500000, 5000000)
COUNTS = (1, 10, 25, 100, 1000, 10000)
TESTS = ['CNN', 'GEMM', 'BATCH16'] + [f'REPEAT_{n}' for n in COUNTS]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=10)
    parser.add_argument('--hz', type=int, nargs='+', default=FREQUENCIES)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.runs < 1 or min(args.hz) < 1:
        parser.error('Runs and frequencies must be positive')
    path = args.output or Path('reliability.csv')
    if not args.output and path.exists():
        path = Path(datetime.now().strftime('reliability_%Y%m%d_%H%M%S_%f.csv'))

    data = sample()
    expected_cnn = cpu_cnn(data)
    rng = np.random.default_rng(19)
    a = rng.integers(-64, 65, (8, 8), dtype=np.int32)
    b = np.roll(np.eye(8, dtype=np.int32), 3, axis=1) * 64
    xs = rng.integers(-63, 64, (16, 8, 8), dtype=np.int32)
    refs = {n: repeat_cpu(a, b, n, 6) for n in COUNTS}

    def check(d, name):
        if name == 'CNN':
            got = fpga_cnn(d, data)
            return len(got) == len(expected_cnn) and all(
                np.array_equal(x, y) for x, y in zip(got, expected_cnn))
        d.configure(6)
        if name == 'GEMM':
            d.load('A', a)
            d.load('B', b)
            d.run()
            return np.array_equal(d.read(), a @ b) and d.cycles() == 80
        if name == 'BATCH16':
            d.load('B', b)
            got = d.batch(xs, 1, 'q')
            expected = np.clip((xs.reshape(-1, 8) @ b) >> 6, -128, 127)
            return np.array_equal(got, expected) and d.cycles() == 1280
        n = int(name.split('_')[1])
        got = d.repeat(a, b, n)
        return np.array_equal(got, refs[n]) and d.cycles() == 80 + 146 * (n - 1)

    with path.open('x', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['frequency_hz', 'test', 'runs', 'passed', 'wrong',
                         'errors', 'skipped', 'pass_percent'])
        for hz in args.hz:
            print(f'\nRequested SPI {hz / 1e6:.3f} MHz', flush=True)
            # Counts are pass, wrong result or cycles, exception, skipped.
            stats = {name: [0, 0, 0, 0] for name in ['SIGNATURE'] + TESTS}
            for run in range(args.runs):
                try:
                    d = V4(hz)
                except (OSError, RuntimeError) as exc:
                    stats['SIGNATURE'][2] += 1
                    for name in TESTS:
                        stats[name][3] += 1
                    print(f'Run {run+1} initialization failed: {exc}')
                    continue
                stats['SIGNATURE'][0] += 1
                try:
                    for name in TESTS:
                        try:
                            stats[name][0 if check(d, name) else 1] += 1
                        except Exception as exc:
                            stats[name][2] += 1
                            print(f'Run {run+1} {name}: {type(exc).__name__} {exc}')
                finally:
                    d.bus.close()
            print('TEST             PASS WRONG ERROR SKIP  RATE')
            for name, values in stats.items():
                passed, wrong, errors, skipped = values
                rate = 100 * passed / args.runs
                print(f'{name:16s} {passed:4d} {wrong:5d} {errors:5d} '
                      f'{skipped:4d} {rate:6.1f}%')
                writer.writerow([hz, name, args.runs, *values, rate])
            file.flush()
    print('Saved', path)


if __name__ == '__main__':
    main()
