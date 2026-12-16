"""Run the full suite and estimate SmallTVM placement costs in microseconds."""
import json
from statistics import median

import numpy as np
import Test1_SPI_Transfer_Size as sizes
import Test2_SPI_Frame_Overhead as frames
import Test3_Weight_Reuse as weights
from Test1_SPI_Transfer_Size import cli, save_table, summary, timed


def fit_direction(rows):
    """Nonnegative least squares with two coefficients, no SciPy dependency."""
    x = np.array([[r["wire_bytes"], r["frames"]] for r in rows], dtype=float)
    y = np.array([r["median_us"] for r in rows])
    unconstrained = np.linalg.lstsq(x, y, rcond=None)[0]
    candidates = [[0.0, 0.0]]
    for i in range(2):
        coeff = [0.0, 0.0]
        coeff[i] = max(0.0, (x[:, i] @ y) / (x[:, i] @ x[:, i]))
        candidates.append(coeff)
    if min(unconstrained) >= 0:
        candidates.append(unconstrained)
    best = min(candidates, key=lambda c: np.linalg.norm(x @ c - y))
    return dict(us_per_wire_byte=float(best[0]), us_per_frame=float(best[1]),
                calibration_rmse_us=float(np.sqrt(np.mean((x @ best - y) ** 2))))


def leg(model, wire_bytes):
    return model["us_per_wire_byte"] * wire_bytes + model["us_per_frame"]


def placement_trials(d, hz, runs, out):
    d.configure(shift=2, relu=True)
    rng = np.random.default_rng(404)
    b = rng.integers(-8, 9, (8, 8), dtype=np.int8)
    b32 = b.astype(np.int32)
    names = ("host_cpu", "host_fpga", "cpu_activation_only", "fpga_local", "cpu_detour")
    samples = {name: [] for name in names}
    traffic = {name: [] for name in names}

    def activation(raw):
        return np.clip(raw >> 2, 0, 127).astype(np.int8)

    for i in range(runs + 1):
        a = rng.integers(-32, 33, (8, 8), dtype=np.int8)
        raw = a.astype(np.int32) @ b32
        q = activation(raw)
        expected = q.astype(np.int32) @ b32

        def host_cpu():
            # Inputs start as INT8 on the Pi for both host paths.
            w = b.astype(np.int32)
            mid = activation(a.astype(np.int32) @ w)
            return mid.astype(np.int32) @ w

        def local():
            d.write(6, 1)  # Quantize resident C into A, including ReLU.
            d.wait()

        def detour():
            d.load("A", activation(d.read(kind="raw")))

        operations = {"host_cpu": host_cpu, "host_fpga": lambda: d.repeat(a, b, 2),
                      "cpu_activation_only": lambda: activation(raw),
                      "fpga_local": local, "cpu_detour": detour}
        for name in (names if i % 2 else reversed(names)):
            boundary = name in ("fpga_local", "cpu_detour")
            if boundary:
                # Both paths start with the same complete raw C, with B resident.
                d.load("A", a)
                d.load("B", b)
                d.run()
            got, us, count, wire = timed(d, operations[name])
            if boundary:
                # The consumer must see the same A. Verification is outside timing.
                d.run()
                got = d.read()
            np.testing.assert_array_equal(got, q if name == "cpu_activation_only" else expected)
            if i:
                samples[name].append(us)
                traffic[name].append((count, wire))

    rows = []
    for name in names:
        count, wire = zip(*traffic[name])
        rows.append(dict(case=name, requested_hz=hz, runs=runs, frames=median(count),
                         wire_bytes=median(wire), **summary(samples[name])))
    save_table(out / "04_placement.csv", rows)
    return samples


def run(d, hz, runs, out):
    calibration = sizes.run(d, hz, runs, out) + frames.run(d, hz, runs, out)
    fit = {k: fit_direction([r for r in calibration if r["direction"] == k])
           for k in ("CPU_to_FPGA", "FPGA_to_CPU")}
    saved = weights.run(d, hz, runs, out)
    trials = placement_trials(d, hz, runs, out)
    midpoint = {key: median(times) for key, times in trials.items()}

    # Raw INT32 read and INT8 upload each carry a three-byte burst header.
    raw_read = leg(fit["FPGA_to_CPU"], 259)
    int8_load = leg(fit["CPU_to_FPGA"], 67)
    movement = raw_read + int8_load
    predicted_detour = movement + midpoint["cpu_activation_only"]
    extra = median(a - b for a, b in zip(trials["cpu_detour"], trials["fpga_local"]))
    # Apply the requested 10% switching margin to equal-endpoint schedules.
    host_pick = "FPGA" if midpoint["host_fpga"] < 0.90 * midpoint["host_cpu"] else "CPU"
    resident_pick = "CPU detour" if midpoint["cpu_detour"] < 0.90 * midpoint["fpga_local"] else "FPGA local"
    report = dict(requested_hz=hz, samples_per_case=runs, switch_margin=0.10,
                  transfer_model="us_per_wire_byte * wire_bytes + us_per_frame * frames",
                  direction_fit=fit, raw_read_estimate_us=raw_read,
                  int8_reload_estimate_us=int8_load, spi_round_trip_estimate_us=movement,
                  cpu_activation_plus_spi_estimate_us=predicted_detour,
                  detour_measured_minus_estimate_us=midpoint["cpu_detour"] - predicted_detour,
                  resident_B_avoided_reload_measured_us=saved,
                  paired_detour_minus_local_us=extra, measured_median_us=midpoint,
                  host_start_host_end_choice=host_pick, fpga_C_to_fpga_A_choice=resident_pick)
    (out / "penalty_model.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Fitted SPI legs: read raw C {raw_read:.2f} us + upload A {int8_load:.2f} us"
          f" = {movement:.2f} us for 326 wire bytes in 2 frames.")
    print(f"CPU activation + SPI estimate {predicted_detour:.2f} us; measured detour "
          f"{midpoint['cpu_detour']:.2f} us (includes Python tile handling).")
    print(f"FPGA C -> FPGA A: local {midpoint['fpga_local']:.2f} us; "
          f"paired extra time via Pi {extra:+.2f} us; choose {resident_pick}.")
    print(f"Two GEMMs, host inputs and host raw output: CPU {midpoint['host_cpu']:.2f} us, "
          f"FPGA repeat {midpoint['host_fpga']:.2f} us; choose {host_pick}.")
    print("Saved penalty_model.json in", out)


if __name__ == "__main__":
    cli(__doc__, run)
