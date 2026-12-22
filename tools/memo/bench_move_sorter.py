#!/usr/bin/env python3
"""Build and compare the move sorter configurations of source/movepick.cpp.

The same source is built several times; only the move sorter macros differ:

  scalar           -DUSE_SIMD_MOVE_SORTER=0   scalar insertion sort (the baseline)
  simd             -DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=1   SIMD rank sort, branchy collect loop, lists of <= 16 moves stay scalar
  simd_branchfree  -DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=0   the same with a branch-free collect loop
  simd_all         -DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=1 -DMOVE_SORTER_SCALAR_MAX=0   (not built by default)

MOVE_SORTER_BRANCHY is always given explicitly, because its default depends on the
target (0 with NEON, 1 otherwise).

The sorter never changes the order of the moves, so every build searches exactly
the same tree.  A one-thread fixed-depth `bench` therefore visits the same number
of nodes in every build (the script checks this) and the ratio of the search
times is the ratio of the speeds.  The builds are run alternately and compared
round by round, so slow drifts (temperature, CPU frequency) cancel.

Example for a Raspberry Pi 4 (from the repository root):
  python3 tools/memo/bench_move_sorter.py --build \
    --eval-dir /path/to/eval --fv-scale 28 \
    --target-cpu ARMV8 --compiler clang++-20 \
    --extra-cppflags "-mcpu=cortex-a72 -DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES" \
    --pin 3

Example for x86-64:
  python3 tools/memo/bench_move_sorter.py --build \
    --eval-dir /path/to/eval --target-cpu AVX2 --pin 2

Only the Python standard library is used (Python 3.8 or later, Linux).
Raw logs and results.json are kept under --output.
"""

import argparse
import json
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import time


VARIANTS = {
    "scalar": "-DUSE_SIMD_MOVE_SORTER=0",
    "simd": "-DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=1",
    "simd_branchfree": "-DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=0",
    "simd_all": "-DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=1 -DMOVE_SORTER_SCALAR_MAX=0",
    "simd_branchfree_all": "-DUSE_SIMD_MOVE_SORTER=1 -DMOVE_SORTER_BRANCHY=0 -DMOVE_SORTER_SCALAR_MAX=0",
}
DEFAULT_VARIANTS = "scalar,simd,simd_branchfree"
# Only this translation unit reads the move sorter macros.
SORTER_OBJECT = "movepick"
SUMMARY = {
    "time_ms": re.compile(r"Total time \(ms\)\s*:\s*(\d+)"),
    "nodes": re.compile(r"Nodes searched\s*:\s*(\d+)"),
    "nps": re.compile(r"Nodes/second\s*:\s*(\d+)"),
}


def parse_cpu_list(text):
    cpus = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return sorted(cpus)


def read_int(path):
    try:
        return int(Path(path).read_text().strip())
    except (OSError, ValueError):
        return None


def machine_state(cpu):
    """Temperature (deg C) and current frequency (MHz) if the kernel exposes them."""
    temp = read_int("/sys/class/thermal/thermal_zone0/temp")
    freq = read_int(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
    return (
        None if temp is None else round(temp / 1000, 1),
        None if freq is None else round(freq / 1000),
    )


def throttled():
    """Raspberry Pi firmware flags (under-voltage / frequency capping / throttling), if available."""
    exe = shutil.which("vcgencmd")
    if not exe:
        return None
    try:
        return subprocess.run([exe, "get_throttled"], capture_output=True, text=True, timeout=10).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build(args, root, output, name, flags, reuse_from):
    objdir = output / "obj" / name
    target = output / "bin" / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if objdir.exists():
        shutil.rmtree(objdir)
    if target.exists():
        target.unlink()
    if reuse_from is not None:
        # Every other object file is identical: copy them and recompile only the sorter's translation unit.
        shutil.copytree(reuse_from, objdir, copy_function=shutil.copy2)
        for suffix in (".o", ".d"):
            path = objdir / (SORTER_OBJECT + suffix)
            if path.exists():
                path.unlink()
    cppflags = " ".join(x for x in (args.extra_cppflags.strip(), flags) if x)
    command = [
        "make", "-C", str(root / "source"), f"-j{args.jobs}", "tournament",
        f"TARGET_CPU={args.target_cpu}", f"COMPILER={args.compiler}",
        f"YANEURAOU_EDITION={args.edition}", f"EXTRA_CPPFLAGS={cppflags}",
        f"OBJDIR={objdir}", f"TARGET={target}",
    ]
    if args.extra_ldflags.strip():
        command.append(f"EXTRA_LDFLAGS={args.extra_ldflags.strip()}")
    log = output / f"build_{name}.log"
    started = time.time()
    with open(log, "w") as fh:
        fh.write(" ".join(command) + "\n")
        fh.flush()
        rc = subprocess.run(command, stdout=fh, stderr=subprocess.STDOUT).returncode
    if rc != 0 or not target.exists():
        sys.exit(f"build of '{name}' failed (see {log})")
    print(f"built {name:20s} [{flags}] in {time.time() - started:.0f}s", flush=True)
    return objdir


def run_bench(binary, eval_dir, fv_scale, bench_args, cpus, timeout, log):
    lines = [f"setoption name EvalDir value {eval_dir}"]
    if fv_scale is not None:
        lines.append(f"setoption name FV_SCALE value {fv_scale}")
    lines += ["isready", f"bench {bench_args}", "quit"]

    def pin():
        if cpus:
            os.sched_setaffinity(0, cpus)

    proc = subprocess.run(
        [str(binary)], input="\n".join(lines) + "\n", capture_output=True, text=True,
        cwd=binary.parent, timeout=timeout, preexec_fn=pin,
    )
    text = proc.stdout + "\n" + proc.stderr
    log.write(f"### {binary.name}: bench {bench_args}\n{text}\n")
    log.flush()
    result = {}
    for key, pattern in SUMMARY.items():
        found = pattern.findall(text)
        if not found:
            sys.exit(f"'{binary.name}': no '{key}' in the bench output (see {log.name}). Is --eval-dir correct?")
        result[key] = int(found[-1])
    return result


def rotated(names, round_index):
    k = round_index % len(names)
    return names[k:] + names[:k]


def quartiles(values):
    s = sorted(values)
    return s[len(s) // 4], s[-(len(s) // 4) - 1]


def measure(args, binaries, eval_dir, bench_args, cpus, rounds, log, key, label):
    names = list(binaries)
    samples = {name: [] for name in names}
    state_cpu = cpus[0] if cpus else 0
    print(f"\n== {label}: bench {bench_args}, {rounds} rounds, CPUs {','.join(map(str, cpus)) if cpus else 'not pinned'}", flush=True)
    for r in range(rounds):
        parts = []
        for name in rotated(names, r):
            res = run_bench(binaries[name], eval_dir, args.fv_scale, bench_args, cpus, args.timeout, log)
            temp, freq = machine_state(state_cpu)
            res.update(round=r + 1, temp_c=temp, freq_mhz=freq)
            samples[name].append(res)
            parts.append(f"{name} {res[key]}")
            if args.cooldown > 0:
                time.sleep(args.cooldown)
        temp, freq = machine_state(state_cpu)
        extra = "".join([f"  temp {temp}C" if temp is not None else "", f"  freq {freq}MHz" if freq is not None else ""])
        unit = "ms" if key == "time_ms" else "nps"
        print(f"round {r + 1:2d} [{unit}]: " + " | ".join(parts) + extra, flush=True)
    return samples


def report(samples, baseline, key, flags):
    """Paired per-round comparison with the baseline. Returns the summary rows."""
    rows = []
    base = [s[key] for s in samples[baseline]]
    for name, runs in samples.items():
        values = [s[key] for s in runs]
        # speed ratio: time is inverted, nps is direct
        ratios = [(b / v if key == "time_ms" else v / b) for v, b in zip(values, base)]
        lo, hi = quartiles(ratios)
        row = {
            "variant": name, "flags": flags[name], "median": statistics.median(values),
            "speed_median_pct": 100 * (statistics.median(ratios) - 1),
            "speed_q1_pct": 100 * (lo - 1), "speed_q3_pct": 100 * (hi - 1),
            "speed_min_pct": 100 * (min(ratios) - 1), "speed_max_pct": 100 * (max(ratios) - 1),
            "rounds_faster": sum(1 for x in ratios if x > 1), "rounds": len(ratios),
        }
        rows.append(row)
        unit = "ms " if key == "time_ms" else "nps"
        print(
            f"  {name:20s} median {row['median']:10.0f} {unit}  speed vs {baseline}: {row['speed_median_pct']:+6.2f}%"
            f"  (quartiles {row['speed_q1_pct']:+.2f}% .. {row['speed_q3_pct']:+.2f}%, range {row['speed_min_pct']:+.2f}% .. {row['speed_max_pct']:+.2f}%,"
            f" faster in {row['rounds_faster']}/{row['rounds']} rounds)"
        )
    return rows


def main():
    machine = platform.machine().lower()
    default_cpu = "ARMV8" if machine in ("aarch64", "arm64") else "AVX2"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-dir", required=True, type=Path, help="directory of the evaluation function (EvalDir)")
    parser.add_argument("--fv-scale", type=int, help="FV_SCALE option of the evaluation function (engine default if omitted)")
    parser.add_argument("--target-cpu", default=default_cpu, help=f"TARGET_CPU of the Makefile (default: {default_cpu})")
    parser.add_argument("--compiler", default="clang++")
    parser.add_argument("--edition", default="YANEURAOU_ENGINE_SFNN1536", help="YANEURAOU_EDITION of the Makefile")
    parser.add_argument("--extra-cppflags", default="-DUSE_LAZY_EVALUATE -DUSE_FINNY_TABLES", help="common build flags of all variants")
    parser.add_argument("--extra-ldflags", default="")
    parser.add_argument("--variants", default=DEFAULT_VARIANTS, help=f"comma separated, the first one is the baseline; known: {', '.join(VARIANTS)}")
    parser.add_argument("--variant", action="append", default=[], metavar="NAME=FLAGS", help="define an additional variant (repeatable); add its name to --variants")
    parser.add_argument("--build", action="store_true", help="build the variants (otherwise the binaries under --output are reused)")
    parser.add_argument("--full-rebuild", action="store_true", help="compile every variant from scratch instead of reusing the object files of the first one")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--pin", default=str((os.cpu_count() or 1) - 1), help="CPU list for the one-thread runs, e.g. 3 (default: the last CPU; 'none' = not pinned)")
    parser.add_argument("--rounds", type=int, default=10, help="one-thread fixed-depth rounds")
    parser.add_argument("--depth", type=int, default=16)
    parser.add_argument("--hash", type=int, default=64, help="hash size (MB) of the one-thread runs")
    parser.add_argument("--mt-rounds", type=int, default=0, help="additional multi-thread rounds (nps of a fixed-time bench; not deterministic, noisier)")
    parser.add_argument("--mt-threads", type=int, default=4)
    parser.add_argument("--mt-hash", type=int, default=2048)
    parser.add_argument("--mt-movetime", type=int, default=5000, help="ms per position of the multi-thread runs")
    parser.add_argument("--mt-pin", default="none", help="CPU list for the multi-thread runs (default: not pinned)")
    parser.add_argument("--cooldown", type=float, default=0, help="seconds to sleep after every run")
    parser.add_argument("--timeout", type=float, default=3600, help="seconds per bench run")
    parser.add_argument("--output", type=Path, default=Path("build/move-sorter"))
    args = parser.parse_args()
    if min(args.rounds, args.depth, args.hash, args.jobs, args.mt_threads, args.mt_hash, args.mt_movetime) <= 0 or args.mt_rounds < 0:
        parser.error("rounds, depth, hash, jobs and the mt values must be positive")

    flags = dict(VARIANTS)
    for item in args.variant:
        name, sep, value = item.partition("=")
        if not sep or not name:
            parser.error("--variant needs NAME=FLAGS")
        flags[name] = value
    names = [x for x in args.variants.split(",") if x]
    unknown = [x for x in names if x not in flags]
    if unknown or len(names) < 2 or len(set(names)) != len(names):
        parser.error(f"--variants needs at least two distinct known names (unknown: {unknown})")
    cpus = [] if args.pin == "none" else parse_cpu_list(args.pin)
    mt_cpus = [] if args.mt_pin == "none" else parse_cpu_list(args.mt_pin)

    root = Path(__file__).resolve().parents[2]
    eval_dir = args.eval_dir.resolve()
    if not eval_dir.is_dir():
        parser.error(f"--eval-dir {eval_dir} is not a directory")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    os.chdir(root)

    binaries = {name: output / "bin" / name for name in names}
    if args.build:
        first = None
        for name in names:
            objdir = build(args, root, output, name, flags[name], None if args.full_rebuild else first)
            first = first or objdir
    missing = [str(p) for p in binaries.values() if not p.exists()]
    if missing:
        sys.exit(f"missing binaries (run with --build): {missing}")

    baseline = names[0]
    results = {"args": {k: str(v) for k, v in vars(args).items()}, "machine": platform.platform(), "flags": {n: flags[n] for n in names}}
    with open(output / "bench.log", "w") as log:
        # One untimed run: page cache, CPU frequency governor.
        run_bench(binaries[baseline], eval_dir, args.fv_scale, f"{args.hash} 1 {max(1, args.depth - 4)} default depth", cpus, args.timeout, log)

        samples = measure(args, binaries, eval_dir, f"{args.hash} 1 {args.depth} default depth", cpus, args.rounds, log, "time_ms", "one thread, fixed depth")
        node_counts = {name: sorted({s["nodes"] for s in runs}) for name, runs in samples.items()}
        if len({tuple(v) for v in node_counts.values()}) != 1 or len(node_counts[baseline]) != 1:
            print(f"\nERROR: the node counts differ: {node_counts}")
            print("The move sorter must not change the search. Do not use these timings.")
            results["one_thread"] = {"samples": samples, "node_counts": node_counts, "error": "node counts differ"}
            (output / "results.json").write_text(json.dumps(results, indent=1))
            sys.exit(1)
        print(f"\nnodes searched: {node_counts[baseline][0]} in every build (identical search)")
        print(f"one thread, depth {args.depth}: speed from the time of the same search")
        results["one_thread"] = {"samples": samples, "nodes": node_counts[baseline][0], "summary": report(samples, baseline, "time_ms", flags)}

        if args.mt_rounds:
            bench_args = f"{args.mt_hash} {args.mt_threads} {args.mt_movetime} default movetime"
            samples = measure(args, binaries, eval_dir, bench_args, mt_cpus, args.mt_rounds, log, "nps", f"{args.mt_threads} threads, fixed time")
            print(f"\n{args.mt_threads} threads, {args.mt_movetime} ms per position: nodes per second (different trees, noisier)")
            results["multi_thread"] = {"samples": samples, "summary": report(samples, baseline, "nps", flags)}

    flag = throttled()
    if flag is not None:
        print(f"\nvcgencmd get_throttled: {flag}  (anything other than 0x0 means the firmware limited the CPU at some point since boot)")
        results["throttled"] = flag
    (output / "results.json").write_text(json.dumps(results, indent=1))
    print(f"\nraw output: {output / 'bench.log'}   results: {output / 'results.json'}")


if __name__ == "__main__":
    main()
