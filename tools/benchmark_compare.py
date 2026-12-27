"""Alternate two astraf0_bench builds and print median latency changes as CSV."""
import argparse
import csv
from pathlib import Path
import statistics
import subprocess
import sys


def positive(value):
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return n


def measure(exe, model, frames, runs, threads):
    cmd = [exe, model, str(frames), str(runs), *map(str, threads)]
    output = subprocess.check_output(cmd, text=True)
    rows = list(csv.DictReader(output.splitlines()))
    actual = [(int(r["frames"]), int(r["runs"]), int(r["threads"])) for r in rows]
    if actual != [(frames, runs, t) for t in threads]:
        raise ValueError(f"unexpected benchmark output from {exe}")
    return [float(r["median_ms"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--models", nargs="+", type=Path,
                        default=[Path("models/astraf0.onnx"), Path("models/astraf0-q8.onnx")])
    parser.add_argument("--frames", nargs="+", type=positive, default=[100, 1600, 3205])
    parser.add_argument("--threads", nargs="+", type=positive, default=[1, 4, 12, 24])
    parser.add_argument("--runs", type=positive, default=15)
    parser.add_argument("--rounds", type=positive, default=3)
    args = parser.parse_args()
    builds = [args.baseline.resolve(), args.candidate.resolve()]
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["model", "frames", "threads", "runs", "rounds",
                     "baseline_ms", "candidate_ms", "latency_reduction_pct"])
    for model in args.models:
        for frames in args.frames:
            samples = [[], []]
            for i in range(args.rounds):
                for version in (i % 2, 1 - i % 2):
                    samples[version].append(measure(builds[version], model, frames,
                                                    args.runs, args.threads))
            for j, threads in enumerate(args.threads):
                old, new = (statistics.median(run[j] for run in group) for group in samples)
                writer.writerow([model.name, frames, threads, args.runs, args.rounds,
                                 f"{old:.4f}", f"{new:.4f}", f"{100 * (1 - new / old):.2f}"])
            sys.stdout.flush()


if __name__ == "__main__":
    main()
