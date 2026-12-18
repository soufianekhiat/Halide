#!/usr/bin/env python3
"""Autotune the Adams2019 cost model on this machine.

Each batch compiles a set of randomly-explored schedules for one pipeline,
benchmarks them one at a time, and retrains the weights on every sample
collected so far. Sample 0 of a batch is a plain beam search with no
randomness; the rest are random probes biased by the current cost model.

Runs on any platform with a C++ compiler CMake can find. The benchmark
harnesses of a batch are built as a single generated CMake project, which is
what keeps the compiler and linker flags off this script: Threads::Threads and
CMAKE_DL_LIBS stand in for -lpthread and -ldl.
"""

import argparse
import concurrent.futures
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Sample 0 of each batch is best-effort beam search; the others are random
# probes biased by the cost model, with a 1% chance of acting greedily.
BEAM_SAMPLE = {"beam_size": 32, "random_dropout": 100}
PROBE_SAMPLE = {"beam_size": 1, "random_dropout": 1}

BENCH_TIME_RE = re.compile(r"best case of\s+(\S+)\s+sec/iter")


def plugin_name(autosched_bin: Path) -> Path:
    """The autoscheduler plugin, under whatever name this platform gives it."""
    stems = {
        "Windows": ["autoschedule_adams2019.dll", "libautoschedule_adams2019.dll"],
        "Darwin": ["libautoschedule_adams2019.dylib"],
    }.get(platform.system(), ["libautoschedule_adams2019.so"])
    for stem in stems:
        for d in (autosched_bin, autosched_bin.parent):
            hit = next(d.rglob(stem), None) if d.is_dir() else None
            if hit:
                return hit
    raise SystemExit(f"could not find the Adams2019 plugin under {autosched_bin}")


def run(cmd, timeout, **kw):
    """Run a command, returning (ok, elapsed, timed_out).

    A timeout is a result, not a crash, but it is reported apart from a
    failure: a sample lost to the clock would otherwise look like a sample
    the schedule search rejected, and a batch thinned by the timeout trains
    on fewer points than it appears to.
    """
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, timeout=timeout, **kw)
        return p.returncode == 0, time.monotonic() - t0, False
    except subprocess.TimeoutExpired:
        return False, time.monotonic() - t0, True


def make_featurization(args, weights, sample_dir, seed, fname, extra_args):
    """Generate one schedule, its featurization and a static library for it."""
    sample_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("featurization", "sample"):
        (sample_dir / f"{fname}.{stale}").unlink(missing_ok=True)

    knobs = BEAM_SAMPLE if sample_dir.name == "0" else PROBE_SAMPLE
    cmd = [
        str(args.generator), "-g", args.pipeline, "-f", fname, "-o", str(sample_dir),
        "-e", "stmt,assembly,static_library,c_header,registration,schedule,featurization",
        f"target={args.target}",
        "-p", str(args.plugin),
        "autoscheduler=Adams2019",
        f"autoscheduler.parallelism={args.parallelism}",
        f"autoscheduler.beam_size={knobs['beam_size']}",
        f"autoscheduler.random_dropout={knobs['random_dropout']}",
        f"autoscheduler.random_dropout_seed={seed}",
        f"autoscheduler.weights_path={weights}",
    ]
    cmd += [a for a in extra_args if a]
    with open(sample_dir / "compile_log.txt", "wb") as log:
        ok, secs, timed_out = run(cmd, args.compile_timeout, stdout=log,
                                  stderr=subprocess.STDOUT)
    if timed_out:
        print(f"  codegen hit the {args.compile_timeout:g}s timeout for {sample_dir};"
              f" raise --compile-timeout to keep this sample")
    elif not ok:
        print(f"  codegen failed for {sample_dir}")
    return ok, secs, timed_out


def build_benchmarks(args, batch_dir, built):
    """Build every sample's benchmark harness in one CMake invocation."""
    targets = []
    for sample_dir, fname in built:
        lib = next(sample_dir.glob("*.lib"), None) or next(sample_dir.glob("*.a"), None)
        reg = next(sample_dir.glob("*.registration.cpp"), None)
        if lib and reg:
            targets.append((sample_dir.name, reg, lib, fname))
    if not targets:
        return [], 0.0

    lines = [
        "cmake_minimum_required(VERSION 3.28)",
        "project(autotune_bench CXX)",
        "set(CMAKE_CXX_STANDARD 17)",
        "find_package(Threads REQUIRED)",
    ]
    for name, reg, lib, _ in targets:
        tgt = f"bench_{name}"
        lines += [
            f'add_executable({tgt} "{args.rungen_main.as_posix()}" "{reg.as_posix()}")',
            f'target_include_directories({tgt} PRIVATE "{args.halide_include.as_posix()}")',
            f"target_compile_definitions({tgt} PRIVATE HALIDE_NO_PNG HALIDE_NO_JPEG)",
            f'target_link_libraries({tgt} PRIVATE "{lib.as_posix()}" '
            "Threads::Threads ${CMAKE_DL_LIBS})",
            f'set_target_properties({tgt} PROPERTIES RUNTIME_OUTPUT_DIRECTORY '
            f'"{(batch_dir / name).as_posix()}")',
        ]
    proj = batch_dir / "bench_build"
    proj.mkdir(parents=True, exist_ok=True)
    (proj / "CMakeLists.txt").write_text("\n".join(lines) + "\n")

    t0 = time.monotonic()
    cfg = ["cmake", "-S", str(proj), "-B", str(proj / "b")]
    if args.cmake_generator:
        cfg += ["-G", args.cmake_generator]
    p = subprocess.run(cfg, capture_output=True, text=True)
    if p.returncode != 0:
        print("  benchmark project failed to configure:")
        print("   ", (p.stderr or p.stdout).strip().replace("\n", "\n    ")[-600:])
        if "CMAKE_CXX_COMPILER not set" in (p.stderr or "") + (p.stdout or ""):
            print("    CMake found no C++ compiler. Run this script from an"
                  " environment where one is on PATH (on Windows, a Visual"
                  " Studio developer prompt), or pass --cmake-generator.")
        return [], time.monotonic() - t0
    build = ["cmake", "--build", str(proj / "b"), "--parallel", str(args.jobs),
             "--config", "Release"]
    p = subprocess.run(build, capture_output=True, text=True)
    if p.returncode != 0:
        print("  some benchmark harnesses failed to build:")
        print("   ", (p.stderr or p.stdout).strip()[-600:])
    return [(batch_dir / name, fname)
            for (name, _, _, fname) in targets], time.monotonic() - t0


def benchmark(args, sample_dir, fname, pipeline_id, schedule_id):
    """Time one sample and turn its featurization into a training sample."""
    exe = next((p for p in sample_dir.glob("bench*") if os.access(p, os.X_OK) and p.is_file()), None)
    if exe is None:
        return None
    env = dict(os.environ, HL_NUM_THREADS=str(args.parallelism))
    out = sample_dir / "bench.txt"
    with open(out, "wb") as f:
        ok, _, _ = run([str(exe), "--estimate_all", "--benchmarks=all"],
                       args.benchmark_timeout, stdout=f, stderr=subprocess.STDOUT, env=env)
    if not ok:
        print(f"  benchmarking failed or timed out for {sample_dir}")
        return None
    m = BENCH_TIME_RE.search(out.read_text(errors="replace"))
    if not m:
        print(f"  could not read a runtime out of {out}")
        return None

    feat = sample_dir.parent / sample_dir.name / f"{fname}.featurization"
    if not feat.exists():
        feat = next(sample_dir.parent.rglob(f"{fname}.featurization"), None)
    if feat is None:
        return None
    sample = feat.with_suffix(".sample")
    conv = [str(args.autosched_bin / "featurization_to_sample"),
            str(feat), m.group(1), str(pipeline_id), str(schedule_id), str(sample)]
    if subprocess.run(conv, capture_output=True).returncode != 0:
        print(f"  featurization_to_sample failed for {sample_dir}")
        return None

    runtime = float(m.group(1))
    # A sample is only comparable against others measured the same way, and
    # retraining globs every sample under one directory, so record what this
    # one was measured on beside it.
    (sample_dir / "sample.json").write_text(json.dumps({
        "machine": args.machine_tag,
        "pipeline": args.pipeline,
        "target": args.target,
        "parallelism": args.parallelism,
        "arg_set": pipeline_id,
        "seed": schedule_id,
        "runtime_sec_per_iter": runtime,
        "sample": str(sample),
    }, indent=2) + "\n")
    return runtime


def retrain(args, weights):
    """Retrain the weights on every sample collected so far."""
    samples = sorted(str(p) for p in args.samples.rglob("*.sample"))
    if not samples:
        return 0.0
    t0 = time.monotonic()
    cmd = [str(args.autosched_bin / "adams2019_retrain_cost_model"),
           f"--epochs={args.batch_size}", "--rates=0.0001",
           f"--num_cores={args.parallelism}",
           f"--initial_weights={weights}", f"--weights_out={weights}",
           f"--best_benchmark={args.samples / f'best.{args.pipeline}.benchmark.txt'}",
           f"--best_schedule={args.samples / f'best.{args.pipeline}.schedule.h'}"]
    p = subprocess.run(cmd, input="\n".join(samples).encode(), capture_output=True)
    if p.returncode != 0:
        print("  retraining failed:", p.stderr.decode(errors="replace")[-400:])
    return time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generator", type=Path, required=True)
    ap.add_argument("--pipeline", default="demo")
    ap.add_argument("--target", default="", help="defaults to the host target minus AVX-512")
    ap.add_argument("--weights", type=Path, required=True, help="starting weights")
    ap.add_argument("--autosched-bin", type=Path, required=True,
                    help="directory holding the autoscheduler tools")
    ap.add_argument("--halide-include", type=Path, required=True)
    ap.add_argument("--rungen-main", type=Path, required=True, help="tools/RunGenMain.cpp")
    ap.add_argument("--samples", type=Path, required=True, help="where samples accumulate")
    ap.add_argument("--generator-args", default="", help="extra generator args, space separated")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batches", type=int, default=1)
    ap.add_argument("--parallelism", type=int, default=os.cpu_count() or 8,
                    help="cores the pipeline is scheduled and benchmarked for")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8,
                    help="concurrent codegen and harness builds")
    ap.add_argument("--compile-timeout", type=float, default=600.0)
    ap.add_argument("--benchmark-timeout", type=float, default=60.0)
    ap.add_argument("--machine-tag", default=platform.node() or "unknown",
                    help="identifies the machine a sample was measured on; "
                         "defaults to the hostname")
    ap.add_argument("--cmake-generator", default="", help="passed to cmake -G")
    args = ap.parse_args()

    # Subprocesses inherit this process's directory, but a bare relative
    # program name is not resolved against it on every platform.
    for name in ("generator", "weights", "autosched_bin", "halide_include",
                 "rungen_main", "samples"):
        setattr(args, name, getattr(args, name).resolve())

    if not args.target:
        host = subprocess.run(
            [str(args.autosched_bin / "get_host_target"), "avx512", "avx512_knl",
             "avx512_skylake", "avx512_cannonlake"], capture_output=True, text=True)
        args.target = host.stdout.strip() or "host"
    args.plugin = plugin_name(args.autosched_bin)
    print(f"training target: {args.target}")
    print(f"plugin:          {args.plugin}")
    print(f"parallelism:     {args.parallelism} cores, {args.jobs} build jobs")

    args.samples.mkdir(parents=True, exist_ok=True)
    weights = args.samples / "updated.weights"
    if not weights.exists():
        shutil.copyfile(args.weights, weights)
        print(f"copied starting weights from {args.weights}")
    else:
        print(f"continuing from existing weights {weights}")

    # Don't clobber samples from an earlier run.
    first = max((int(p.name.split("_")[1]) for p in args.samples.glob("batch_*_*")
                 if p.is_dir()), default=0)
    arg_sets = args.generator_args.split(" ") if args.generator_args else [""]

    for batch_id in range(first + 1, first + 1 + args.batches):
        for set_idx, arg_set in enumerate(arg_sets):
            batch_dir = args.samples / f"batch_{batch_id}_{set_idx}"
            batch_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(weights, batch_dir / "used.weights")
            extra = arg_set.replace(";", " ").split()
            (batch_dir / "extra_generator_args.txt").write_text(arg_set + "\n")

            names = [(batch_dir / str(i),
                      f"{args.pipeline}_batch_{batch_id:04d}_sample_{i:04d}",
                      f"{batch_id:04d}{i:04d}")
                     for i in range(args.batch_size)]

            print(f"batch {batch_id}.{set_idx}: generating {args.batch_size} schedules")
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
                results = list(pool.map(
                    lambda n: make_featurization(args, weights, n[0], n[2], n[1], extra),
                    names))
            t_codegen = time.monotonic() - t0
            built = [(d, f) for (d, f, _), (ok, _, _) in zip(names, results) if ok]
            timed_out = sum(1 for (_, _, t) in results if t)
            lost = "" if not timed_out else f", {timed_out} lost to the timeout"
            print(f"  {len(built)}/{args.batch_size} generated in {t_codegen:.1f}s{lost}")

            benches, t_link = build_benchmarks(args, batch_dir, built)

            # Benchmarks run one at a time: a shared machine gives useless times.
            print(f"  benchmarking {len(benches)} samples serially")
            t0 = time.monotonic()
            measured = 0
            # Keyed by sample, not zipped: a sample that failed to generate or
            # to build is missing from benches, and pairing by position would
            # label every later sample with an earlier sample's seed.
            seeds = {sample_dir: seed for (sample_dir, _, seed) in names}
            for sample_dir, fname in benches:
                if benchmark(args, sample_dir, fname, set_idx,
                             seeds[sample_dir]) is not None:
                    measured += 1
            t_bench = time.monotonic() - t0

            t_train = retrain(args, weights)
            timings = {"batch": batch_id, "arg_set": set_idx,
                       "generated": len(built), "measured": measured,
                       "timed_out": timed_out,
                       "codegen_s": round(t_codegen, 2), "link_s": round(t_link, 2),
                       "benchmark_s": round(t_bench, 2), "train_s": round(t_train, 2)}
            (batch_dir / "timings.json").write_text(json.dumps(timings, indent=2))
            print("  " + json.dumps(timings))

    return 0


if __name__ == "__main__":
    sys.exit(main())
