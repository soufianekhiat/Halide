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

The two halves of a batch can also run apart, to spread a round of batches over
several programs and machines:

  --collect  generate and benchmark batches with the weights given by --weights,
             without retraining. Give each task its own --samples directory, and
             a distinct --first-batch when tasks share a program, because the
             batch number seeds the random probes.
  --train    retrain once on every sample found under --samples, which can hold
             the directories of any number of --collect tasks.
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
import zlib
from pathlib import Path

# Sample 0 of each batch is best-effort beam search; the others are random
# probes biased by the cost model, with a 1% chance of acting greedily.
BEAM_SAMPLE = {"beam_size": 32, "random_dropout": 100}
PROBE_SAMPLE = {"beam_size": 1, "random_dropout": 1}

# The trainer skips any pipeline with fewer distinct schedules than this.
MIN_SCHEDULES = 8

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


def training_group(args, arg_set):
    """The pipeline id to store in a sample.

    The trainer applies one set of pipeline features to all samples sharing an
    id, and compares their runtimes with each other. Samples must therefore
    share an id only if they come from the same program measured the same way.
    The id is a signed 32-bit integer in the sample file.
    """
    key = [args.pipeline, arg_set, args.machine_tag, args.target, args.parallelism]
    return zlib.crc32(json.dumps(key).encode()) & 0x7fffffff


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
    # The search can unroll a loop whose extent lowering cannot prove constant.
    # Run it as a serial loop then: the schedule is still worth measuring.
    env = dict(os.environ, HL_PERMIT_FAILED_UNROLL="1")
    with open(sample_dir / "compile_log.txt", "wb") as log:
        ok, secs, timed_out = run(cmd, args.compile_timeout, stdout=log,
                                  stderr=subprocess.STDOUT, env=env)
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


def benchmark(args, sample_dir, fname, arg_set, schedule_id):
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
    pipeline_id = training_group(args, arg_set)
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
        "arg_set": arg_set,
        "pipeline_id": pipeline_id,
        "seed": schedule_id,
        "runtime_sec_per_iter": runtime,
        "sample": str(sample),
    }, indent=2) + "\n")
    return runtime


def retrain(args, weights, best_of=None):
    """Retrain the weights on every sample collected so far.

    Returns (trained, elapsed). best_of names the pipeline whose fastest schedule is
    written out, which only makes sense if all the samples belong to it.
    """
    # The trainer takes one core count for all of its input.
    by_cores, schedules = {}, {}
    trained = False
    for p in sorted(args.samples.rglob("*.sample")):
        info = p.parent / "sample.json"
        info = json.loads(info.read_text()) if info.exists() else {}
        by_cores.setdefault(info.get("parallelism", args.parallelism), []).append(p)
        if "pipeline_id" in info:
            name = f"{info['pipeline']} on {info['machine']}"
            schedules.setdefault((info["pipeline_id"], name), []).append(p)
    for (_, name), group in sorted(schedules.items(), key=lambda g: g[0][1]):
        if len(group) < MIN_SCHEDULES:
            print(f"  {name}: only {len(group)} samples, the trainer ignores"
                  f" pipelines with fewer than {MIN_SCHEDULES}")

    t0 = time.monotonic()
    # shortcut: core counts train one after the other, so the last one weighs
    # most; interleave them if machines with different core counts disagree.
    for cores, samples in sorted(by_cores.items()):
        cmd = [str(args.autosched_bin / "adams2019_retrain_cost_model"),
               f"--epochs={args.batch_size}", "--rates=0.0001",
               f"--num_cores={cores}",
               f"--initial_weights={weights}", f"--weights_out={weights}"]
        # The trainer insists on both options, and takes an empty path as "none".
        best = args.samples / f"best.{best_of}" if best_of else None
        cmd += [f"--best_benchmark={f'{best}.benchmark.txt' if best else ''}",
                f"--best_schedule={f'{best}.schedule.h' if best else ''}"]
        p = subprocess.run(cmd, input="\n".join(map(str, samples)).encode(),
                           capture_output=True)
        log = p.stdout.decode(errors="replace")
        (args.samples / f"train_log.{cores}_cores.txt").write_text(log)
        if p.returncode != 0:
            print("  retraining failed:", p.stderr.decode(errors="replace")[-400:])
            return False, time.monotonic() - t0
        losses = [line.strip() for line in log.splitlines() if line.startswith("Loss:")]
        # The loss is an average over the pipelines used, so it is not a number
        # when every one of them was skipped.
        if not losses or "nan" in losses[-1].split()[1]:
            print(f"  nothing to learn from {len(samples)} samples for {cores} cores")
            continue
        trained = True
        print(f"  trained on {len(samples)} samples for {cores} cores;"
              f" last epoch {losses[-1]}")
    return trained, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--collect", action="store_true",
                      help="collect samples without retraining")
    mode.add_argument("--train", action="store_true",
                      help="only retrain, on the samples already under --samples")
    ap.add_argument("--generator", type=Path, help="required unless --train")
    ap.add_argument("--pipeline", default="demo")
    ap.add_argument("--target", default="", help="defaults to the host target minus AVX-512")
    ap.add_argument("--weights", type=Path, required=True, help="starting weights")
    ap.add_argument("--autosched-bin", type=Path, required=True,
                    help="directory holding the autoscheduler tools")
    ap.add_argument("--halide-include", type=Path, help="required unless --train")
    ap.add_argument("--rungen-main", type=Path,
                    help="tools/RunGenMain.cpp; required unless --train")
    ap.add_argument("--samples", type=Path, required=True, help="where samples accumulate")
    ap.add_argument("--generator-args", default="", help="extra generator args, space separated")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--batches", type=int, default=1)
    ap.add_argument("--first-batch", type=int, default=0,
                    help="number of the first batch; defaults to following the"
                         " ones already under --samples")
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
    needed = [] if args.train else ["generator", "halide_include", "rungen_main"]
    missing = [f"--{n.replace('_', '-')}" for n in needed if getattr(args, n) is None]
    if missing:
        ap.error(f"the following arguments are required: {', '.join(missing)}")

    # Subprocesses inherit this process's directory, but a bare relative
    # program name is not resolved against it on every platform.
    for name in ("generator", "weights", "autosched_bin", "halide_include",
                 "rungen_main", "samples"):
        if getattr(args, name) is not None:
            setattr(args, name, getattr(args, name).resolve())

    if args.train and not any(args.samples.rglob("*.sample")):
        raise SystemExit(f"no samples under {args.samples}")
    args.samples.mkdir(parents=True, exist_ok=True)
    weights = args.samples / "updated.weights"
    if args.collect:
        weights = args.weights
        print(f"collecting with weights {weights}")
    elif not weights.exists():
        shutil.copyfile(args.weights, weights)
        print(f"copied starting weights from {args.weights}")
    else:
        print(f"continuing from existing weights {weights}")
    if args.train:
        return 0 if retrain(args, weights)[0] else 1

    if not args.target:
        host = subprocess.run(
            [str(args.autosched_bin / "get_host_target"), "avx512", "avx512_knl",
             "avx512_skylake", "avx512_cannonlake"], capture_output=True, text=True)
        args.target = host.stdout.strip() or "host"
    args.plugin = plugin_name(args.autosched_bin)
    print(f"training target: {args.target}")
    print(f"plugin:          {args.plugin}")
    print(f"parallelism:     {args.parallelism} cores, {args.jobs} build jobs")

    # Don't clobber samples from an earlier run.
    last = max((int(p.name.split("_")[1]) for p in args.samples.glob("batch_*_*")
                if p.is_dir()), default=0)
    first = args.first_batch or last + 1
    if first <= last:
        ap.error(f"--first-batch {first}: {args.samples} already holds batch {last}")
    arg_sets = args.generator_args.split(" ") if args.generator_args else [""]

    for batch_id in range(first, first + args.batches):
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
                if benchmark(args, sample_dir, fname, arg_set,
                             seeds[sample_dir]) is not None:
                    measured += 1
            t_bench = time.monotonic() - t0

            t_train = 0.0 if args.collect else retrain(args, weights, args.pipeline)[1]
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
