"""Compare waveform-to-pitch throughput with the pitch-benchmark v2.1 adapters."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
             "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
    os.environ[name] = "1"

import numpy as np
import psutil

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / ".reference"
HSPE_ROOT = REF / "HSPE-pareto"
RELEASE = HSPE_ROOT / "paper" / "release"
BUILD = ROOT / "build-waveform"
sys.path[:0] = [str(REF / "pitch-benchmark"), str(REF / "AstraF0"), str(HSPE_ROOT)]

from algorithms.base import ContinuousPitchAlgorithm

TRACKERS = ("AstraF0", "HSPE", "HSPE-Fast")
SAMPLE_RATE, SECONDS, ROUNDS, HOP = 16000, 10, 5, 256


def harmonic():
    # Same 440 Hz signal, harmonics, rounding and normalization as v2.1 speed.py.
    t = np.arange(SAMPLE_RATE * SECONDS) / SAMPLE_RATE
    x = sum((1 / k) * np.sin(2 * np.pi * 440 * k * t) for k in range(1, 4))
    x = x.astype(np.float32)
    return x / np.abs(x).max()


def library(folder, name):
    if sys.platform == "win32":
        path = folder / "Release" / (name + ".dll")
    else:
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        path = folder / ("lib" + name + suffix)
    return ct.CDLL(str(path))


class Native:
    def __init__(self, folder):
        self.mel_fn = library(BUILD, "bench_mel").bench_mel
        self.lib = lib = library(folder, "astraf0")
        fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        ptr = ct.c_void_p
        self.mel_fn.argtypes = [fp, ct.c_int, fp]
        lib.astraf0_load_memory.argtypes = [ptr, ct.c_size_t, ct.POINTER(ptr)]
        lib.astraf0_set_threads.argtypes = [ptr, ct.c_int]
        lib.astraf0_predict.argtypes = [ptr, fp, ct.c_size_t, ct.c_float, fp, fp]
        lib.astraf0_backend.restype = ct.c_char_p
        lib.astraf0_free.argtypes = [ptr]
        lib.astraf0_free.restype = None
        data = (ROOT / "models/astraf0.onnx").read_bytes()
        self.handle = ptr()
        if lib.astraf0_load_memory(data, len(data), ct.byref(self.handle)):
            raise RuntimeError("FP32 model load failed")
        if lib.astraf0_set_threads(self.handle, 1):
            self.close()
            raise RuntimeError("could not set a single inference thread")

    def mel(self, audio):
        features = np.empty((len(audio) // 160 + 1, 128), dtype=np.float32)
        if self.mel_fn(audio, len(audio), features):
            raise RuntimeError("Mel extraction failed")
        return features

    def __call__(self, audio):
        features = self.mel(audio)
        pitch = np.empty(len(features), dtype=np.float32)
        conf = np.empty_like(pitch)
        if self.lib.astraf0_predict(self.handle, features, len(features), 0., pitch, conf):
            raise RuntimeError("inference failed")
        return pitch, conf

    def close(self):
        self.lib.astraf0_free(self.handle)


def make_detector(name, folder):
    if folder is not None:
        det = Native(folder)
        return det, det.lib.astraf0_backend().decode()
    if name == "AstraF0":
        import astraf0
        import torch
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        model = astraf0.AstraF0().cpu().eval()

        @torch.inference_mode()
        def detect(audio):
            pitch, conf = model(torch.from_numpy(audio), threshold=0., period_weight=0.)
            return pitch.numpy(), conf.numpy()

        return detect, f"torch {torch.__version__} CPU"

    import onnxruntime as ort
    from hspe import HSPE
    variant = "fast" if name == "HSPE-Fast" else "offline"
    weights = RELEASE / f"hspe_{variant}.onnx"
    manifest = json.loads((RELEASE / "MANIFEST.json").read_text(encoding="utf-8"))
    expected = {m["onnx_file"]: m["onnx_sha256"] for m in manifest.values()
                if isinstance(m, dict) and "onnx_file" in m}
    if hashlib.sha256(weights.read_bytes()).hexdigest() != expected[weights.name]:
        raise ValueError(f"Unexpected weights for {name}")
    model = HSPE(weights, device="cpu", threads=1)
    if model.session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("expected CPU execution only")

    def detect(audio):
        result = model.detect(audio, sample_rate=SAMPLE_RATE, fmin=65., fmax=1200.)
        return result.pitch_hz, result.confidence

    return detect, f"onnxruntime {ort.__version__} CPU"


class Tracker(ContinuousPitchAlgorithm):
    def __init__(self, name, folder):
        super().__init__(sample_rate=SAMPLE_RATE, hop_size=HOP, fmin=65., fmax=1200.)
        self.detect, self.backend = make_detector(name, folder)

    def _extract_raw_pitch_and_periodicity(self, audio):
        pitch, conf = self.detect(audio)
        return np.arange(len(pitch)) * .01, pitch, conf


def time_round(name, core, duration, folder):
    proc = psutil.Process()
    proc.cpu_affinity([core])
    audio = harmonic()
    tracker = Tracker(name, folder)
    try:
        pitch, _ = tracker.extract_pitch(audio)[0]
        if len(pitch) != len(audio) // HOP or not 435 < np.median(pitch) < 445:
            raise RuntimeError(f"unexpected warmup output for {name}")
        if proc.cpu_affinity() != [core]:
            raise RuntimeError("CPU affinity changed")
        calls = 0
        start_wall, start_cpu = time.perf_counter(), time.process_time()
        while time.perf_counter() - start_wall < duration:
            tracker.extract_pitch(audio)
            calls += 1
        wall, cpu = time.perf_counter() - start_wall, time.process_time() - start_cpu
        return dict(backend=tracker.backend, calls=calls, cpu_ms=1000 * cpu / calls,
                    wall_ms=1000 * wall / calls)
    finally:
        if isinstance(tracker.detect, Native):
            tracker.detect.close()


def cpu_name():
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                            r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    return platform.processor()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BUILD / "speed.json")
    parser.add_argument("--core", type=int, default=max(psutil.Process().cpu_affinity()))
    parser.add_argument("--seconds", type=float, default=5., help="minimum wall time per batch")
    parser.add_argument("--native", nargs="+", type=Path, required=True,
                        help="one shared-library build directory per native backend")
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not np.isfinite(args.seconds) or args.seconds < 2 or args.core not in psutil.Process().cpu_affinity():
        parser.error("need an available logical CPU and at least 2 seconds per round")
    if args.child:
        folder = None if args.child in TRACKERS else args.native[int(args.child)]
        print(json.dumps(time_round(args.child, args.core, args.seconds, folder)))
        return

    rows = []
    names = [*TRACKERS, *map(str, range(len(args.native)))]
    rng = np.random.default_rng(0)
    for r in range(1, ROUNDS + 1):
        order = names.copy()
        rng.shuffle(order)
        for name in order:
            cmd = [sys.executable, __file__, "--child", name, "--core", str(args.core),
                   "--seconds", str(args.seconds), "--native", *args.native]
            rec = json.loads(subprocess.check_output(cmd, text=True))
            if name not in TRACKERS:
                name = "libastraf0 " + rec["backend"]
            if any(row["tracker"] == name and row["round"] == r for row in rows):
                raise RuntimeError(f"duplicate backend {name}, check native build flags")
            rows.append(dict(round=r, tracker=name, **rec))
            print(f"{r}/{ROUNDS} {name:<12} {rec['cpu_ms']:7.2f} ms   "
                  f"{SECONDS * 1000 / rec['cpu_ms']:6.1f}x   {rec['calls']} calls", flush=True)
    summary = {}
    for name in sorted({row["tracker"] for row in rows}):
        times = np.array([row["cpu_ms"] for row in rows if row["tracker"] == name])
        if len(times) != ROUNDS:
            raise RuntimeError(f"backend changed between rounds for {name}")
        factors = SECONDS * 1000 / times
        summary[name] = dict(cpu_ms=float(np.median(times)), xrt=float(np.median(factors)),
                             sd_xrt=float(np.std(factors, ddof=1)))
    report = dict(cpu=cpu_name(), platform=platform.platform(), python=platform.python_version(),
                  numpy=np.__version__, core=args.core, threads=1, seconds_per_batch=args.seconds,
                  audio_seconds=SECONDS, sample_rate=SAMPLE_RATE, hop_size=HOP, seed=0,
                  summary=summary, measurements=rows)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
