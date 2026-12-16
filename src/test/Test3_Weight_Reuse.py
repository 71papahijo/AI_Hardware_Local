"""Measure the time saved per GEMM when the same 64 B B tile is resident."""
from statistics import median

import numpy as np
from Test1_SPI_Transfer_Size import cli, save_table, summary, timed


def run(d, hz, runs, out):
    d.configure()
    rng = np.random.default_rng(303)
    b = rng.integers(-8, 9, (8, 8), dtype=np.int8)
    samples = {"reload_B": [], "resident_B": []}
    traffic = {key: [] for key in samples}
    for i in range(runs + 1):
        a = rng.integers(-32, 33, (8, 8), dtype=np.int8)
        ref = a.astype(np.int32) @ b.astype(np.int32)
        order = list(samples) if i % 2 else list(reversed(samples))
        for label in order:
            d.load("B", b if label == "resident_B" else np.bitwise_not(b))

            def gemm():
                d.load("A", a)
                if label == "reload_B":
                    d.load("B", b)
                d.run()
                return d.read()

            got, us, frames, wire = timed(d, gemm)
            np.testing.assert_array_equal(got, ref)
            if i:
                samples[label].append(us)
                traffic[label].append((frames, wire))
    saved = median(x - y for x, y in zip(samples["reload_B"], samples["resident_B"]))
    rows = []
    for label in samples:
        frames, wire = zip(*traffic[label])
        rows.append(dict(case=label, requested_hz=hz, runs=runs, frames=median(frames),
                         wire_bytes=median(wire), **summary(samples[label]),
                         paired_reload_minus_resident_us=saved))
    save_table(out / "03_weight_reuse.csv", rows)
    print(f"Resident B saves {saved:.2f} us per avoided 64 B reload (paired median).")
    return saved


if __name__ == "__main__":
    cli(__doc__, run)
