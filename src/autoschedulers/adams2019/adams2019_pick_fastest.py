#!/usr/bin/env python3
"""Search a few Adams2019 schedules for one pipeline and keep the fastest.

The cost model's favorite schedule is often not the fastest one. This script
runs a few different searches, benchmarks every distinct schedule on this
machine, and writes the schedule with the lowest median runtime.

The generator must give estimates for all its inputs and outputs: they are the
sizes the schedules are benchmarked on. Run it on an otherwise idle machine.

With an installed Halide, from its share/tools directory:

    python adams2019_pick_fastest.py --generator my.generator --pipeline my_filter
        --plugin ../../lib/libautoschedule_adams2019.so
        --halide-include ../../include --rungen-main RunGenMain.cpp
        --work-dir candidates --output my_filter.schedule.h
        input.type=float32

To use the result, include the header in the generator and call
apply_schedule_my_filter(get_pipeline(), get_target()) after its algorithm.
"""

import argparse
import concurrent.futures
import os
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

from adams2019_autotune_loop import BENCH_TIME_RE, build_benchmarks, run

# A random_dropout of 100 makes the search deterministic; 1 makes it explore.
CANDIDATES = {
    "beam": {"beam_size": 32, "random_dropout": 100, "random_dropout_seed": 0},
    "greedy": {"beam_size": 1, "random_dropout": 100, "random_dropout_seed": 0},
    "random1": {"beam_size": 32, "random_dropout": 1, "random_dropout_seed": 3},
    "random2": {"beam_size": 32, "random_dropout": 1, "random_dropout_seed": 4},
}


def schedule_body(text):
    """A schedule without the comment that names the search that found it.

    >>> a = "// with autoscheduler_params=beam_size=1\\nf.vectorize(x, 8);\\n"
    >>> b = "// with autoscheduler_params=beam_size=32\\nf.vectorize(x, 8);\\n"
    >>> schedule_body(a) == schedule_body(b)
    True
    >>> schedule_body(a) == schedule_body(b.replace("8", "16"))
    False
    """
    return "".join(line for line in text.splitlines(True) if "autoscheduler_params=" not in line)


def search(args, name):
    """Generate one candidate's schedule and library. Returns whether it worked."""
    out = args.work_dir / name
    out.mkdir(parents=True)
    cmd = [str(args.generator), "-g", args.pipeline, "-f", args.pipeline, "-o", str(out),
           "-e", "static_library,registration,schedule",
           f"target={args.target}", "-p", str(args.plugin),
           "autoscheduler=Adams2019", f"autoscheduler.parallelism={args.parallelism}"]
    cmd += [f"autoscheduler.{k}={v}" for k, v in CANDIDATES[name].items()]
    cmd += args.generator_args
    with open(out / "compile_log.txt", "wb") as log:
        ok, secs = run(cmd, args.compile_timeout, stdout=log, stderr=subprocess.STDOUT)
    print(f"  {name}: {'found' if ok else 'failed or timed out'} in {secs:.0f}s"
          + ("" if ok else f", see {out / 'compile_log.txt'}"))
    return ok


def benchmark(args, name):
    """Seconds per run of one candidate, or None if it did not run."""
    exe = f"bench_{name}" + (".exe" if os.name == "nt" else "")
    # Multi-config CMake generators add a directory for the configuration.
    dirs = (args.work_dir / name, args.work_dir / name / "Release")
    exe = next((d / exe for d in dirs if (d / exe).exists()), None)
    if exe is None:
        return None
    log = args.work_dir / name / "bench.txt"
    env = dict(os.environ, HL_NUM_THREADS=str(args.parallelism))
    with open(log, "wb") as f:
        ok, _ = run([str(exe), "--estimate_all", "--benchmarks=all"],
                    args.benchmark_timeout, stdout=f, stderr=subprocess.STDOUT, env=env)
    m = BENCH_TIME_RE.search(log.read_text(errors="replace")) if ok else None
    return float(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", type=Path, required=True, help="generator executable")
    ap.add_argument("--pipeline", required=True, help="name of the generator to schedule")
    ap.add_argument("--plugin", type=Path, required=True, help="the Adams2019 plugin library")
    ap.add_argument("--halide-include", type=Path, required=True)
    ap.add_argument("--rungen-main", type=Path, required=True, help="tools/RunGenMain.cpp")
    ap.add_argument("--work-dir", type=Path, required=True,
                    help="where candidates are built; must not exist yet")
    ap.add_argument("--output", type=Path, required=True, help="where to write the schedule header")
    ap.add_argument("--target", default="host")
    ap.add_argument("--parallelism", type=int, default=os.cpu_count() or 8,
                    help="cores the pipeline is scheduled and benchmarked for")
    ap.add_argument("--passes", type=int, default=8, help="benchmark passes over the candidates")
    ap.add_argument("--jobs", type=int, default=2, help="concurrent searches and harness builds")
    ap.add_argument("--compile-timeout", type=float, default=1800.0)
    ap.add_argument("--benchmark-timeout", type=float, default=60.0)
    ap.add_argument("--cmake-generator", default="", help="passed to cmake -G")
    ap.add_argument("generator_args", nargs="*", help="generator params, as name=value")
    args = ap.parse_args()
    for name in ("generator", "plugin", "halide_include", "rungen_main", "work_dir", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.work_dir.mkdir(parents=True)

    print(f"searching {len(CANDIDATES)} schedules")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        found = [n for n, ok in zip(CANDIDATES, pool.map(lambda n: search(args, n), CANDIDATES)) if ok]

    header = f"{args.pipeline}.schedule.h"
    distinct = {}
    for name in found:
        body = schedule_body((args.work_dir / name / header).read_text())
        first = distinct.setdefault(body, name)
        if first != name:
            print(f"  {name} is the same schedule as {first}")
    names = list(distinct.values())
    build_benchmarks(args, args.work_dir, [(args.work_dir / n, args.pipeline) for n in names])

    # One candidate at a time. Interleaving the passes spreads slow drifts of
    # the machine over all candidates; pass 0 is a discarded warm-up.
    print(f"benchmarking {len(names)} distinct schedules, {args.passes} passes")
    times = {n: [] for n in names}
    for i in range(args.passes + 1):
        for name in list(times):
            t = benchmark(args, name)
            if t is None:
                print(f"  {name}: benchmark failed, dropped")
                del times[name]
            elif i > 0:
                times[name].append(t)
    if not times:
        print("no schedule could be benchmarked")
        return 1

    median = {n: statistics.median(t) for n, t in times.items()}
    for name in sorted(median, key=median.get):
        print(f"  {name:8} {median[name] * 1e3:10.3f} ms"
              f"  (passes {min(times[name]) * 1e3:.3f} to {max(times[name]) * 1e3:.3f})")
    best = min(median, key=median.get)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.work_dir / best / header, args.output)
    print(f"wrote the schedule of {best} to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
