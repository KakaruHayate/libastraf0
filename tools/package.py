"""Smoke-test an installed Release build, benchmark it and bundle a relocatable archive."""
import argparse
import csv
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile


def example(root):
    frame = [-10.] * 128
    for j, peak in enumerate([8, 18, 27, 37, 46, 53, 59, 65]):
        for i in (-1, 0, 1):
            frame[peak + i] = (-2. if i else 0.) - j * .25
    (root / "example.f32").write_bytes(struct.pack("<128f", *frame) * 97)


def run(root, tool, model, *args):
    exe = root / "bin" / ("astraf0_" + tool + (".exe" if os.name == "nt" else ""))
    path = root / "share" / "astraf0" / "models" / model
    return subprocess.check_output([exe, path, *map(str, args)], cwd=root, text=True)


def test_and_benchmark(root, threads, runs):
    example(root)
    rows = []
    for model in ("astraf0.onnx", "astraf0-q8.onnx"):
        out = run(root, "cli", model, "example.f32", 0.06, 2)
        samples = list(csv.DictReader(out.splitlines()))
        if len(samples) != 97 or abs(float(samples[48]["f0_hz"]) - 223.843) > 2.0:
            raise RuntimeError(f"{model} CLI failed smoke test")
        if model == "astraf0.onnx":
            (root / "example.csv").write_text(out, encoding="ascii")
        for n in (100, 1600, 3205):
            bench = run(root, "bench", model, n, runs, *threads)
            for row in csv.DictReader(bench.splitlines()):
                rows.append({"model": model, **row})
    with (root / "benchmark.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="CMake build directory")
    parser.add_argument("--threads", nargs="+", type=int)
    parser.add_argument("--runs", default=7, type=int)
    args = parser.parse_args()
    system = {"Darwin": "macos", "Linux": "linux", "Windows": "windows"}[platform.system()]
    arch = os.getenv("RUNNER_ARCH", platform.machine()).lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(arch, arch)
    name = f"libastraf0-{system}-{arch}"
    threads = args.threads or sorted({1, min(2, os.cpu_count() or 1), min(4, os.cpu_count() or 1)})
    build = args.build.resolve()
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        root = Path(tmp) / name
        subprocess.run(["cmake", "--install", build, "--config", "Release", "--prefix", root], check=True)
        shutil.copyfile(root / "share" / "astraf0" / "README.md", root / "README.md")
        rows = test_and_benchmark(root, threads, args.runs)
        fmt = "zip" if system == "windows" else "gztar"
        archive = shutil.make_archive(str(build / name), fmt, tmp, name)
    lines = [f"## {name}", "", f"{os.cpu_count()} logical CPUs, 3 warmups, median of {args.runs} runs.",
             "", "| Model | Backend | Frames | Threads | ms | Real time |", "|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| {model} | {backend} | {frames} | {threads} | {median_ms} | {realtime_x}x |".format(**r))
    report = "\n".join(lines) + "\n"
    print(report)
    print(archive)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(report)


if __name__ == "__main__":
    main()
