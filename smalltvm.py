"""Plan and execute a linear model of signed 8x8 V4 tile GEMMs.

Model NPZ keys: input (8,8), weights (stages,8,8), repeats (stages,).
Between all GEMMs apply clip(raw >> shift, 0 if relu else -128, 127).
Return the final signed INT32 result to the host. Slot 0 is exclusively owned
for the duration of execute(). Each call starts with CPU input and cold B.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from smalltvm_cost import Profile


def int8_tiles(data, name):
    x = np.asarray(data)
    if x.dtype.kind not in "iu" or x.size == 0 or x.min() < -128 or x.max() > 127:
        raise ValueError(f"{name} must contain integers in [-128,127]")
    return x.astype(np.int8, copy=True)


class Model:
    def __init__(self, x, weights, repeats, shift=2, relu=True):
        self.x = int8_tiles(x, "input")
        self.weights = int8_tiles(weights, "weights")
        n = len(self.weights)
        r = np.asarray(repeats)
        if self.x.shape != (8,8) or self.weights.shape != (n,8,8):
            raise ValueError("Expected one 8x8 input and N full 8x8 weights")
        if r.shape != (n,) or r.dtype.kind not in "iu" or min(r)<1 or max(r)>65535:
            raise ValueError("Expected a repeat count in 1..65535 per stage")
        if not isinstance(shift, (int, np.integer)) or not 0 <= shift <= 15:
            raise ValueError("shift must be an integer in 0..15")
        self.repeats = tuple(map(int, r))
        self.shift, self.relu = shift, bool(relu)

    def quantize(self, raw):
        return np.clip(raw >> self.shift, 0 if self.relu else -128, 127).astype(np.int8)

    def cpu_stage(self, a, index):
        w = self.weights[index].astype(np.int32)
        raw = a.astype(np.int32) @ w
        for _ in range(1, self.repeats[index]):
            raw = self.quantize(raw).astype(np.int32) @ w
        return raw

    def reference(self):
        a = self.x
        for i in range(len(self.repeats)):
            raw = self.cpu_stage(a, i)
            if i+1 < len(self.repeats):
                a = self.quantize(raw)
        return raw


@dataclass(frozen=True)
class Step:
    device: str
    input_action: str
    reload_b: bool
    estimated_us: float


def options(model, profile, i, state, cpu_times):
    previous, bank = state
    weight = model.weights[i].tobytes()
    n = model.repeats[i]
    final = i == len(model.repeats)-1
    if previous == "FPGA":
        cpu_action, cpu_input = "read_q", profile.read_q
        hw_action, hw_input = "copy_C_to_A", profile.local_copy
    elif i == 0:
        cpu_action, cpu_input = "use_input", 0
        hw_action, hw_input = "upload_A", profile.load_a
    else:
        cpu_action, cpu_input = "quantize", profile.activation
        hw_action, hw_input = "quantize_upload_A", profile.activation + profile.load_a
    yield ("CPU", bank), Step("CPU", cpu_action, False, cpu_input + cpu_times[i])
    cost = hw_input + profile.fpga(n) + (profile.load_b if bank != weight else 0)
    yield ("FPGA", weight), Step("FPGA", hw_action, bank != weight,
                                 cost + (profile.raw_read if final else 0))


def plan(model, profile, policy="auto", cpu_times=None):
    """Backward lookahead over reachable (result device, B slot contents) states.
    At each boundary switch only for a margin over the same-device continuation.
    """
    if policy not in ("auto", "CPU", "FPGA"):
        raise ValueError("policy must be auto, CPU or FPGA")
    if cpu_times is None:
        cpu_times = [profile.cpu(n) for n in model.repeats]
    if len(cpu_times) != len(model.repeats) or any(not np.isfinite(t) or t < 0 for t in cpu_times):
        raise ValueError("Expected one finite nonnegative CPU time per stage")
    start = ("CPU", None)
    states = [{start}]
    for i in range(len(model.repeats)):
        states.append({s for prev in states[-1] for s, step in options(model, profile, i, prev, cpu_times)
                       if policy == "auto" or step.device == policy})
    costs = dict.fromkeys(states[-1], 0.0)
    choices = [{} for _ in model.repeats]
    for i in reversed(range(len(model.repeats))):
        tails = {}
        for prev in states[i]:
            routes = {step.device: (step.estimated_us + costs[s], s, step)
                      for s, step in options(model, profile, i, prev, cpu_times)
                      if policy == "auto" or step.device == policy}
            if policy == "auto":
                stay = routes[prev[0]]
                switch = routes["CPU" if prev[0]=="FPGA" else "FPGA"]
                choice = switch if switch[0] < stay[0]*(1-profile.margin) else stay
            else:
                choice = routes[policy]
            tails[prev] = choice[0]
            choices[i][prev] = choice[1:]
        costs = tails
    route, state = [], start
    for layer in choices:
        state, step = layer[state]
        route.append(step)
    return route


def execute(model, route, board=None):
    """Return a host INT32 tile. Configure hardware once per invocation."""
    if any(s.device == "FPGA" for s in route):
        if board is None:
            raise ValueError("Selected schedule requires a V4 device")
        board.configure(model.shift, model.relu)
    a, raw = model.x, None
    for i, step in enumerate(route):
        if step.input_action in ("quantize", "quantize_upload_A"):
            a = model.quantize(raw)
        elif step.input_action == "read_q":
            a = board.read(kind="q")
        if step.device == "CPU":
            raw = model.cpu_stage(a, i)
            continue
        if step.input_action == "copy_C_to_A":
            board.write(6, 1)
            board.wait()
        else:
            board.load("A", a)
        if step.reload_b:
            board.load("B", model.weights[i])
        count = model.repeats[i]
        board.write(13, count & 255)
        board.write(14, count >> 8)
        board.run(3, 80 + 146*(count-1))
    return board.read() if route[-1].device == "FPGA" else raw


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, help="NPZ tile model (default: deterministic demo)")
    p.add_argument("--profile", type=Path, help="Test4 penalty_model.json")
    p.add_argument("--shift", type=int, default=2)
    p.add_argument("--no-relu", action="store_true")
    p.add_argument("--device", choices=["auto","CPU","FPGA"], default="auto")
    p.add_argument("--run", action="store_true", help="execute and verify the printed plan")
    p.add_argument("--measure-cpu", action="store_true",
                   help="use local medians of five CPU runs per stage; run this on the Pi")
    args = p.parse_args()
    profile = Profile.load(args.profile) if args.profile else Profile()
    if args.model:
        with np.load(args.model, allow_pickle=False) as f:
            model = Model(f["input"], f["weights"], f["repeats"], args.shift, not args.no_relu)
    else:
        rng = np.random.default_rng(19)
        w = rng.integers(-4,5,(2,8,8),dtype=np.int8)
        model = Model(rng.integers(-32,33,(8,8),dtype=np.int8), w, [2,64],
                      args.shift, not args.no_relu)
    cpu_times = None
    if args.measure_cpu:
        cpu_times = []
        a = model.x
        for i in range(len(model.repeats)):
            model.cpu_stage(a, i)
            timings = []
            for _ in range(5):
                start = perf_counter_ns()
                raw = model.cpu_stage(a, i)
                timings.append((perf_counter_ns()-start)/1000)
            cpu_times.append(float(np.median(timings)))
            a = model.quantize(raw)
    route = plan(model, profile, args.device, cpu_times)
    for i, step in enumerate(route):
        bank = ("load B" if step.reload_b else "reuse B") if step.device=="FPGA" else ""
        print(f"Stage {i+1}: {model.repeats[i]} GEMM(s), {step.device}, "
              f"{step.input_action} {bank}  {step.estimated_us:.1f} us")
    print(f"Estimated total {sum(s.estimated_us for s in route):.1f} us "
          "(configured device, host output included)")
    if args.run:
        board = None
        try:
            if any(s.device == "FPGA" for s in route):
                from v4 import V4
                board = V4(profile.hz)
            start = perf_counter_ns()
            got = execute(model, route, board)
            elapsed = (perf_counter_ns()-start)/1000
            np.testing.assert_array_equal(got, model.reference())
            print(f"PASS: all 64 INT32 outputs match NumPy; execution {elapsed:.1f} us "
                  "(includes per-model configuration)")
        finally:
            if board is not None:
                board.bus.close()


if __name__ == "__main__":
    main()
