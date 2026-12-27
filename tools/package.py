"""Benchmark a static Release build and verify a single-file CLI archive."""
import argparse
import csv
import math
import os
from pathlib import Path
import platform
import struct
import subprocess
import tarfile
import tempfile
import zipfile


def example(root):
    frame = [-10.] * 128
    for j, peak in enumerate([8, 18, 27, 37, 46, 53, 59, 65]):
        for i in (-1, 0, 1):
            frame[peak + i] = (-2. if i else 0.) - j * .25
    (root / "example.f32").write_bytes(struct.pack("<128f", *frame) * 97)


def package_cli(exe, destination, clean):
    clean.mkdir()
    cli = clean / exe.name
    if os.name == "nt":
        archive = destination.with_suffix(".zip")
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(exe, exe.name)
        with zipfile.ZipFile(archive) as z:
            if z.namelist() != [exe.name]:
                raise RuntimeError("Expected only the CLI in the ZIP")
            z.extract(exe.name, clean)
    else:
        archive = destination.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(exe, arcname=exe.name, recursive=False)
        with tarfile.open(archive) as tar:
            if tar.getnames() != [exe.name] or not tar.getmember(exe.name).isfile():
                raise RuntimeError("Expected only the CLI in the tarball")
            tar.extract(exe.name, clean)
    if not os.access(cli, os.X_OK) or cli.read_bytes() != exe.read_bytes():
        raise RuntimeError("CLI did not survive packaging")
    return archive, cli


def test_and_benchmark(root, cli, prefix, threads, runs):
    example(root)
    bench = prefix / "bin" / ("astraf0_bench" + cli.suffix)
    models = prefix / "share" / "astraf0" / "models"
    rows = []
    for model in ("astraf0.onnx", "astraf0-q8.onnx"):
        # Keep the installed library, models and inputs outside the CLI directory.
        out = subprocess.check_output([cli, models / model, root / "example.f32", "0.06", "2"],
                                      cwd=cli.parent, text=True)
        samples = list(csv.DictReader(out.splitlines()))
        if len(samples) != 97 or not math.isclose(float(samples[48]["f0_hz"]), 223.843, abs_tol=2.0):
            raise RuntimeError(f"{model} CLI failed smoke test")
        for n in (100, 1600, 3205):
            output = subprocess.check_output([bench, models / model, str(n), str(runs), *map(str, threads)],
                                             cwd=root, text=True)
            for row in csv.DictReader(output.splitlines()):
                rows.append({"model": model, **row})
    return rows


def write_csv(csv_path, rows):
    with csv_path.open("w", newline="", encoding="ascii") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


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
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8")
    if not any(line in ("BUILD_SHARED_LIBS:BOOL=OFF", "BUILD_SHARED_LIBS:BOOL=FALSE",
                        "BUILD_SHARED_LIBS:BOOL=0") for line in cache.upper().splitlines()):
        parser.error("configure the release build with -DBUILD_SHARED_LIBS=OFF")
    suffix = ".exe" if system == "windows" else ""
    with tempfile.TemporaryDirectory(dir=build) as tmp:
        root = Path(tmp)
        prefix = root / "install"
        subprocess.run(["cmake", "--install", build, "--config", "Release", "--prefix", prefix], check=True)
        archive, cli = package_cli(prefix / "bin" / ("astraf0_cli" + suffix), root / name, root / "test")
        rows = test_and_benchmark(root, cli, prefix, threads, args.runs)
        write_csv(build / "benchmark.csv", rows)
        archive = archive.replace(build / archive.name)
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
