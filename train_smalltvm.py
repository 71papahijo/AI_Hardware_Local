"""Measure, select and validate V4 schedules on a Raspberry Pi. Run in branch 4."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
from smalltvm_cost import Profile
if __package__:
    from .smalltvm_workloads import compile_case, make_input, reference, suite
else:
    from smalltvm_workloads import compile_case, make_input, reference, suite
from v4 import V4


def csv_writer(file, fields):
    writer = csv.DictWriter(file, fieldnames=fields.split())
    writer.writeheader()
    return writer


def measure(case, profile, d, phase, rounds, rng, ordering, writer, only=None):
    samples = {}
    # Round zero warms each schedule. Each subsequent round shares inputs
    # across schedules and shuffles their order before executing.
    for run in range(rounds + 1):
        data = make_input(case, rng)
        expected = reference(case, data)
        schedules, cpu, automatic, estimate = compile_case(case, data, d, profile)
        names = list(schedules) if only is None else [only]
        ordering.shuffle(names)
        for name in names:
            before_frames, before_bytes = d.calls, d.bytes
            fn = schedules[name]
            start = perf_counter_ns()
            actual = fn()
            elapsed = (perf_counter_ns() - start) / 1000
            if actual.dtype != np.int32 or not np.array_equal(actual, expected):
                raise RuntimeError(f"{case.name}/{name} failed in {phase} round {run}")
            if run:
                samples.setdefault(name, []).append(elapsed)
                writer.writerow(dict(workload=case.name, phase=phase, trial=run,
                                     schedule=name, time_us=elapsed,
                                     spi_frames=d.calls-before_frames,
                                     wire_bytes=d.bytes-before_bytes, correct=1))
    return samples, cpu, automatic, estimate


def record_schedules(writer, case, phase, samples):
    for name, times in samples.items():
        writer.writerow(dict(workload=case.name, phase=phase, schedule=name,
                             samples=len(times), median_us=median(times),
                             p95_us=float(np.percentile(times, 95))))


def run(args, cases, profile, saved, d, directory):
    rng = np.random.default_rng(args.seed)
    ordering = random.Random(args.seed)
    model = dict(format_version=1, requested_hz=profile.hz, margin=profile.margin,
                 counts=args.counts, train_seed=args.seed, choices={})
    with (directory/"trials.csv").open("x", newline="") as ft, \
            (directory/"schedules.csv").open("x", newline="") as fs, \
            (directory/"decisions.csv").open("x", newline="") as fd:
        trial = csv_writer(ft, "workload phase trial schedule time_us spi_frames wire_bytes correct")
        stats = csv_writer(fs, "workload phase schedule samples median_us p95_us")
        decisions = csv_writer(fd, "workload v1_pick v1_estimate_us v1_heldout_us incumbent "
                               "train_fastest chosen heldout_fastest chosen_us best_us "
                               "regret_percent speedup_vs_cpu")
        for case in cases:
            print(f"\n{case.name}: {case.expression}", flush=True)
            if saved:
                name = saved["choices"][case.name]
                evaluated, _, _, _ = measure(case, profile, d, "replay", args.test, rng,
                                              ordering, trial, only=name)
                record_schedules(stats, case, "replay", evaluated)
                print(f"  cached {name}, {median(evaluated[name]):.2f} us, "
                      f"{args.test}/{args.test} correct")
            else:
                train, cpu, v1, estimate = measure(case, profile, d, "train", args.train,
                                                  rng, ordering, trial)
                record_schedules(stats, case, "train", train)
                train_us = {s: median(t) for s, t in train.items()}
                incumbent = v1 or cpu
                fastest = min(train_us, key=train_us.get)
                chosen = incumbent
                if train_us[fastest] < train_us[incumbent]*(1-profile.margin):
                    chosen = fastest
                # Freeze the choice before the first held-out sample.
                model["choices"][case.name] = chosen
                test, _, _, _ = measure(case, profile, d, "heldout", args.test, rng,
                                        ordering, trial)
                record_schedules(stats, case, "heldout", test)
                test_us = {s: median(t) for s, t in test.items()}
                best = min(test_us, key=test_us.get)
                regret = 100 * (test_us[chosen]/test_us[best] - 1)
                speedup = test_us[cpu]/test_us[chosen]
                decisions.writerow(dict(workload=case.name, v1_pick=v1 or "",
                    v1_estimate_us=estimate, v1_heldout_us=test_us.get(v1),
                    incumbent=incumbent, train_fastest=fastest, chosen=chosen,
                    heldout_fastest=best, chosen_us=test_us[chosen], best_us=test_us[best],
                    regret_percent=regret, speedup_vs_cpu=speedup))
                print(f"  incumbent {incumbent} ({train_us[incumbent]:.1f} us), "
                      f"training winner {fastest} ({train_us[fastest]:.1f} us) -> {chosen}")
                print(f"  held-out {test_us[chosen]:.1f} us; fastest {best} "
                      f"({test_us[best]:.1f} us); {regret:.1f}% above fastest; "
                      f"{speedup:.2f}x vs CPU", flush=True)
            for stream in (ft, fs, fd):
                stream.flush()
    if not saved:
        (directory/"policy.json").write_text(json.dumps(model, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--counts", type=int, nargs="+",
                   help="repeat lengths, default 2 4 8 16 32 64 128")
    p.add_argument("--case", nargs="+", help="only these workloads, see --list")
    p.add_argument("--list", action="store_true", help="show formulas and candidates offline")
    p.add_argument("--train", type=int, default=7, help="training inputs per case")
    p.add_argument("--test", type=int, default=9, help="fresh inputs per case")
    p.add_argument("--seed", type=int)
    p.add_argument("--profile", type=Path, help="Test4 penalty_model.json; default 3.75 MHz profile")
    p.add_argument("--replay", type=Path, help="run only cached choices from policy.json")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()
    profile = Profile.load(args.profile) if args.profile else Profile()
    saved = json.loads(args.replay.read_text()) if args.replay else None
    if saved is not None and (saved.get("format_version") != 1 or
                              saved.get("requested_hz") != profile.hz):
        p.error("Policy version or SPI frequency mismatch. Use its calibration profile.")
    if args.counts is None:
        args.counts = saved["counts"] if saved else [2, 4, 8, 16, 32, 64, 128]
    if args.seed is None:
        args.seed = saved["train_seed"] + 1 if saved else 19
    if args.seed < 0 or min(args.train, args.test) < 1 or not all(1<=n<=65535 for n in args.counts):
        p.error("Use positive trial counts, a nonnegative seed, and repeats in 1..65535")
    cases = suite(args.counts)
    requested = args.case or (list(saved["choices"]) if saved else [c.name for c in cases])
    known = {c.name for c in cases}
    if set(requested)-known or (saved and set(requested)-set(saved["choices"])):
        p.error("Unknown workload or missing policy entry; see --list")
    cases = [c for c in cases if c.name in requested]
    if args.list:
        for case in cases:
            data = make_input(case, np.random.default_rng(0))
            schedules, _, v1, _ = compile_case(case, data, None, profile)
            print(f"{case.name}: {case.expression}\n  {', '.join(schedules)}; v1: {v1 or 'unsupported'}")
        return
    directory = args.out / datetime.now().strftime("smalltvm_%Y%m%d_%H%M%S_%f")
    board = V4(profile.hz)
    try:
        directory.mkdir(parents=True)
        print(f"V4 verified, requested {profile.hz} Hz. Results: {directory}", flush=True)
        config = dict(requested_hz=profile.hz, train=args.train, test=args.test, seed=args.seed,
                      workloads=[c.name for c in cases], profile=vars(profile),
                      replay=str(args.replay) if args.replay else None)
        (directory/"run.json").write_text(json.dumps(config, indent=2)+"\n")
        run(args, cases, profile, saved, board, directory)
    finally:
        board.bus.close()
    print("Saved", directory)


if __name__ == "__main__":
    main()
