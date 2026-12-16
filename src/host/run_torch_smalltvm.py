"""Run beside branch 4's smalltvm.py. The Pi requires NumPy and the V4 driver."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from smalltvm import Model, execute, plan
from smalltvm_cost import Profile


def cpu_medians(model):
    a = model.x
    times = []
    for i in range(len(model.repeats)):
        model.cpu_stage(a, i)
        stage_samples = []
        for _ in range(5):
            start = perf_counter_ns()
            raw = model.cpu_stage(a, i)
            stage_samples.append((perf_counter_ns() - start) / 1000)
        times.append(median(stage_samples))
        a = model.quantize(raw)
    return times


def run(args):
    with np.load(args.model, allow_pickle=False) as f:
        model = Model(f["input"], f["weights"], f["repeats"],
                      shift=int(f["shift"].item()), relu=bool(f["relu"].item()))
        expected = f["expected"]
        print(f"Model exported by PyTorch {f['torch_version'].item()}; repeats {model.repeats}")
    if expected.shape != (8, 8) or expected.dtype != np.int32:
        raise ValueError("Expected a signed INT32 8x8 PyTorch reference")
    profile = Profile.load(args.profile) if args.profile else Profile()
    policies = ["CPU", "FPGA", "auto"] if args.policy == "compare" else [args.policy]
    costs = cpu_medians(model)
    routes = {p: plan(model, profile, p, costs) for p in policies}
    for policy, route in routes.items():
        print(f"\nPolicy {policy}")
        for i, step in enumerate(route):
            weight_action = ""
            if step.device == "FPGA":
                weight_action = ", load B" if step.reload_b else ", reuse B"
            print(f"  Stage {i+1}: {model.repeats[i]} GEMMs on {step.device}, "
                  f"{step.input_action}{weight_action}")
    board = None
    samples = {p: [] for p in policies}
    try:
        if any(s.device == "FPGA" for route in routes.values() for s in route):
            from v4 import V4
            board = V4(profile.hz)
        # Round zero warms each policy. Rotate order in the subsequent rounds.
        for i in range(args.runs + 1):
            offset = i % len(policies)
            for policy in policies[offset:] + policies[:offset]:
                start = perf_counter_ns()
                result = execute(model, routes[policy], board)
                us = (perf_counter_ns() - start) / 1000
                if result.dtype != expected.dtype:
                    raise ValueError(f"{policy} returned {result.dtype}; expected INT32")
                np.testing.assert_array_equal(result, expected, err_msg=policy)
                if i:
                    samples[policy].append(us)
    finally:
        if board is not None:
            board.bus.close()
    print("\nInference medians (configuration and host output included)")
    for policy in policies:
        print(f"{policy:5} {median(samples[policy]):8.1f} us  "
              f"64/64 match PyTorch on all {args.runs} timed runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", type=Path, default=Path("torch_tile_model.npz"))
    parser.add_argument("--policy", choices=["auto", "CPU", "FPGA", "compare"], default="auto")
    parser.add_argument("--profile", type=Path, help="optional Test4 penalty_model.json")
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    run(args)
