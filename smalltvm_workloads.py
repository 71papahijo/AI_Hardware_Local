"""Mathematical definitions and legal V4 schedules for the SmallTVM experiment."""
from dataclasses import dataclass
from itertools import product

import numpy as np
from smalltvm import Model, execute, options, plan


@dataclass(frozen=True)
class Workload:
    name: str
    kind: str
    counts: tuple = ()
    shared: bool = False

    @property
    def expression(self):
        return {
            "scalar": "signed scalar x * y -> int32",
            "add": "C[i,j] = A[i,j] + B[i,j]",
            "mul": "C[i,j] = A[i,j] * B[i,j]",
            "chain": "C[i,j] = sum_k A[i,k]*W[k,j]; A = clip(C >> 2,0,127) before next GEMM",
        }[self.kind]


def suite(counts):
    cases = [Workload("scalar_mul", "scalar"), Workload("tile_add", "add"),
             Workload("tile_mul", "mul")]
    for n in sorted(set([1, *counts])):
        cases.append(Workload("gemm" if n == 1 else f"repeat_{n}", "chain", (n,)))
    return cases + [Workload("short_long", "chain", (2, 64)),
                    Workload("long_short", "chain", (64, 2)),
                    Workload("shared_weights", "chain", (2, 64), True)]


def make_input(case, rng):
    if case.kind == "scalar":
        return tuple(rng.integers(-128, 128, size=2, dtype=np.int8))
    a, b = rng.integers(-128, 128, size=(2, 8, 8), dtype=np.int8)
    if case.kind != "chain":
        return a, b
    # Scaled permutations keep long chains informative after shift and ReLU.
    if case.counts == (1,) or rng.integers(2):
        w = rng.integers(-8, 9, (8, 8), dtype=np.int8)
    else:
        w = (4 * np.eye(8, dtype=np.int8))[rng.permutation(8)]
    second = w if case.shared else np.roll(w, 1, axis=1)
    weights = [w, second][:len(case.counts)]
    return Model(a, weights, case.counts, shift=2, relu=True)


def reference(case, data):
    """Independent wide-integer oracle. Quantize only between products."""
    if case.kind != "chain":
        a, b = (v.astype(np.int64) for v in data)
        return (a + b if case.kind == "add" else a * b).astype(np.int32)
    a = data.x.astype(np.int64)
    for w, n in zip(data.weights, case.counts):
        for _ in range(n):
            raw = np.einsum("ik,kj->ij", a, w, dtype=np.int64)
            a = np.clip(raw >> 2, 0, 127)
    return raw.astype(np.int32)


def cpu_elementwise(case, data):
    a, b = data
    op = np.add if case.kind == "add" else np.multiply
    return op(a, b, dtype=np.int32)


def fpga_scalar(d, data):
    d.configure(dims=(1, 1, 1))
    a, b = np.zeros((2, 8, 8), np.int8)
    a[0, 0], b[0, 0] = data
    d.load("A", a)
    d.load("B", b)
    d.run()
    return np.frombuffer(bytes(d.xfer(34, 0, 0, 0, 0, 0, 0)), dtype="<i4")[0]


def fpga_add(d, data):
    # K-reduction batch: A @ I + B @ I. Both partial products stay on chip.
    d.configure()
    identity = np.eye(8, dtype=np.int8)
    d.stream("B", [identity, identity])
    return d.batch(data, 2, "raw")


def fpga_elementwise_mul(d, data):
    # Each row requires a different diagonal weight matrix.
    a, b = data
    d.configure(dims=(1, 8, 8))
    tile = np.zeros((8, 8), dtype=np.int8)
    result = np.empty((8, 8), dtype=np.int32)
    for i in range(8):
        tile[0] = a[i]
        d.load("A", tile)
        d.load("B", np.diag(b[i]))
        d.run()
        result[i] = d.read(kind="row")[0]
    return result


def local_singles(d, model):
    d.configure(model.shift, model.relu)
    d.load("A", model.x)
    d.load("B", model.weights[0])
    d.run()
    for _ in range(1, model.repeats[0]):
        d.write(6, 1)
        d.wait()
        d.run()
    return d.read()


def fused_repeat(d, model):
    d.configure(model.shift, model.relu)
    return d.repeat(model.x, model.weights[0], sum(model.repeats))


def placements(model, profile, devices):
    """Use branch 4's own actions, weight-cache transitions and cost terms."""
    state = ("CPU", None)
    route = []
    cpu = [profile.cpu(n) for n in model.repeats]
    for i, device in enumerate(devices):
        state, step = next((s, op) for s, op in options(model, profile, i, state, cpu)
                           if op.device == device)
        route.append(step)
    return route


def compile_case(case, data, board, profile):
    """Return named execution callables, CPU baseline, v1 pick and its estimate.
    Plan construction is outside inference timing. Device setup and I/O are timed.
    """
    if case.kind != "chain":
        name, fn = {"scalar": ("fpga_1x1_gemm", fpga_scalar),
                    "mul": ("fpga_row_diagonals", fpga_elementwise_mul),
                    "add": ("fpga_identity_reduction", fpga_add)}[case.kind]
        return {"CPU": lambda: cpu_elementwise(case, data),
                name: lambda: fn(board, data)}, "CPU", None, None

    schedules = {}
    for places in product(("CPU", "FPGA"), repeat=len(case.counts)):
        route = placements(data, profile, places)
        schedules["/".join(places)] = lambda route=route: execute(data, route, board)
    if len(case.counts) == 1 and case.counts[0] <= 8:
        schedules["fpga_single_commands"] = lambda: local_singles(board, data)
    if case.shared and sum(case.counts) <= 65535:
        # Same weights, shift and activation; the repeat command performs the
        # same requantization at the removed stage boundary.
        schedules["fpga_fused_repeat"] = lambda: fused_repeat(board, data)

    baseline = "/".join(["CPU"] * len(case.counts))
    automatic = plan(data, profile, "auto")
    chosen = "/".join(s.device for s in automatic)
    return schedules, baseline, chosen, sum(s.estimated_us for s in automatic)
