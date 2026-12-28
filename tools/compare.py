"""Check native Mel-to-F0 against upstream PyTorch and the simplified ONNX graph."""
import argparse
import copy
from contextlib import ExitStack
import ctypes as ct
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import onnx
import onnxruntime as ort
import torch


class Native:
    def __init__(self, library, model, threads):
        self.lib = ct.CDLL(str(library.resolve()))
        self.model = ct.c_void_p()
        ptr = ct.c_void_p
        fp = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        self.lib.astraf0_backend.restype = ct.c_char_p
        self.lib.astraf0_load_memory.argtypes = [ptr, ct.c_size_t, ct.POINTER(ptr)]
        self.lib.astraf0_set_threads.argtypes = [ptr, ct.c_int]
        self.lib.astraf0_predict.argtypes = [ptr, fp, ct.c_size_t, ct.c_float, fp, fp]
        self.lib.astraf0_logits.argtypes = [ptr, fp, ct.c_size_t, fp]
        self.lib.astraf0_free.argtypes = [ptr]
        self.lib.astraf0_free.restype = None
        data = model.read_bytes()
        graph = onnx.load_model_from_string(data)
        onnx.checker.check_model(graph, full_check=True)
        self.q8 = graph.graph.name == "AstraF0 Q8"
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        self.session = ort.InferenceSession(data, opts, providers=["CPUExecutionProvider"])
        self.check(self.lib.astraf0_load_memory(data, len(data), ct.byref(self.model)))
        try:
            self.check(self.lib.astraf0_set_threads(self.model, threads))
        except Exception:
            self.close()
            raise
        self.backend = self.lib.astraf0_backend().decode()
        print(f"{model.name}  {self.backend}  {len(data):,} bytes")

    @staticmethod
    def check(code):
        if code:
            raise RuntimeError(f"astraf0 status {code}")

    def predict(self, x, hz, confidence):
        self.check(self.lib.astraf0_predict(self.model, x, len(x), 0.06, hz, confidence))

    def logits(self, x):
        y = np.empty((len(x), 360), np.float32)
        self.check(self.lib.astraf0_logits(self.model, x, len(x), y))
        return y

    def close(self):
        self.lib.astraf0_free(self.model)


def fixture(model, frames):
    # Use only the upstream frontend to prepare a synthetic test input.
    t = torch.arange((frames - 1) * 160, dtype=torch.float64) / 16000
    pitch = 230 + 120 * torch.sin(2.4 * t) + 18 * torch.sin(22 * t)
    phase = pitch.cumsum(0) * (2 * np.pi / 16000)
    signal = sum(torch.sin(i * phase) / i for i in range(1, 9))
    noise = torch.randn(len(t), generator=torch.Generator().manual_seed(42))
    audio = torch.where(t % 5 < 4, 0.25 * signal, 0.) + 0.002 * noise
    return model.mel(audio.float()[None])[0].T.contiguous().numpy()


def reference(model, x):
    y = model.network(x)
    hz, conf = model._decode(y)
    return y, torch.where(conf > 0.06, hz, 0.), conf


def timings_ms(fn, runs, sync=None):
    for _ in range(3):
        fn()
    times = []
    for _ in range(runs):
        if sync:
            sync()
        start = time.perf_counter_ns()
        fn()
        if sync:
            sync()
        times.append((time.perf_counter_ns() - start) / 1e6)
    return times


def quantized_reference(model):
    # Independent PyTorch simulation of the exporter, without reading the ONNX.
    q = copy.deepcopy(model)
    for name, w in q.network.named_parameters():
        if ".ffn." in name and name.endswith(".weight"):
            scale = w.abs().amax(dim=1, keepdim=True) / 127
            scale[scale == 0] = 1
            w.copy_(torch.round(w / scale).clamp(-127, 127) * scale)
    return q


def check_outputs(raw, hz, conf, ref, ref_hz, ref_conf):
    np.testing.assert_allclose(raw, ref, atol=0.001, rtol=1e-5)
    np.testing.assert_allclose(conf, ref_conf, atol=0.0001)
    np.testing.assert_array_equal(hz > 0, ref_hz > 0)
    np.testing.assert_allclose(hz, ref_hz, rtol=2.8e-5, atol=0)


def compare(model, natives, x, runs, q_model, cuda_model, measurements):
    # Both paths take a single complete Mel matrix. Compare chunk boundaries
    # to an independent full PyTorch forward, including every raw pitch logit.
    tx = torch.from_numpy(x.T.copy())[None]
    ref, ref_hz, ref_conf = (y[0].numpy() for y in reference(model, tx))
    hz = np.empty(len(x), np.float32)
    conf = np.empty_like(hz)
    native = natives[0]
    native.predict(x, hz, conf)
    raw = native.logits(x)
    graph_raw, = native.session.run(["logits"], {"mel": x})
    np.testing.assert_allclose(graph_raw, raw, atol=0.001, rtol=1e-5)
    if not all(np.isfinite(y).all() for y in (raw, hz, conf)):
        raise AssertionError("nonfinite result")
    delta = np.abs(raw - ref)
    vuv = np.count_nonzero((hz > 0) != (ref_hz > 0))
    both = (hz > 0) & (ref_hz > 0)
    cents = np.abs(1200 * np.log2(hz[both].astype(np.float64) / ref_hz[both]))
    mae = np.abs(conf - ref_conf)
    med, p95 = np.percentile(cents, [50, 95]) if len(cents) else (0., 0.)
    print(f"  T={len(x):5}  ORT max={np.abs(graph_raw - raw).max():.5g}"
          f"  logit max={delta.max():.5g}  conf mean/max={mae.mean():.4g}/{mae.max():.4g}"
          f"  V/UV flips={vuv}  voiced={len(cents)}  cents p50/p95/max={med:.4g}/{p95:.4g}/{cents.max(initial=0):.4g}")
    if native.q8:
        ref, ref_hz, ref_conf = (y[0].numpy() for y in reference(q_model, tx))
    check_outputs(raw, hz, conf, ref, ref_hz, ref_conf)
    # Every extra build must pass the same numerical checks, including long inputs.
    for other in natives[1:]:
        other.predict(x, hz, conf)
        logits = other.logits(x)
        np.testing.assert_allclose(graph_raw, logits, atol=0.001, rtol=1e-5)
        check_outputs(logits, hz, conf, ref, ref_hz, ref_conf)
    if cuda_model is not None and not native.q8:
        # The benchmark starts with Mel and ends with decoded tracks on device.
        gpu_x = tx.cuda()
        gpu = [y[0].cpu().numpy() for y in reference(cuda_model, gpu_x)]
        check_outputs(*gpu, ref, ref_hz, ref_conf)
    if runs:
        def report(label, fn, sync=None):
            times = timings_ms(fn, runs, sync)
            ms = float(np.median(times))
            measurements.append(dict(backend=label, frames=len(x), median_ms=ms, times_ms=times))
            print(f"  {label:18} median {ms:.3f} ms  {10 * len(x) / ms:.1f}x real time")

        for impl in natives:
            label = impl.backend + (" Q8" if impl.q8 else " FP32")
            report(label, lambda impl=impl: impl.predict(x, hz, conf))
        if not native.q8:
            report("PyTorch CPU FP32", lambda: reference(model, tx))
            if cuda_model is not None:
                report("PyTorch CUDA FP32", lambda: reference(cuda_model, gpu_x), torch.cuda.synchronize)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("library", type=Path)
    parser.add_argument("--extra-libraries", type=Path, nargs="+", default=[],
                        help="check and time additional native builds on the same inputs")
    parser.add_argument("--json", type=Path, help="save individual timings and medians")
    parser.add_argument("--upstream", type=Path, default=Path(".reference/AstraF0"))
    parser.add_argument("--models", type=Path, nargs="+",
                        default=[Path("models/astraf0.onnx"), Path("models/astraf0-q8.onnx")])
    parser.add_argument("--threads", type=int, default=1, choices=range(1, 25),
                        help="threads for both native and PyTorch CPU inference")
    parser.add_argument("--cuda", action="store_true", help="also check and time upstream FP32 on CUDA")
    parser.add_argument("--mel", type=Path, help="also evaluate a raw [T,128] float32 file")
    parser.add_argument("--runs", type=int, default=7, help="timed repeats, 0 disables timing")
    args = parser.parse_args()
    if args.runs < 0:
        parser.error("--runs must be non-negative")
    if args.cuda and not torch.cuda.is_available():
        parser.error("--cuda requires a CUDA-enabled PyTorch installation and a GPU")
    sys.path.insert(0, str(args.upstream.resolve()))
    from astraf0 import AstraF0

    torch.set_num_threads(1)
    model = AstraF0().eval()
    q_model = quantized_reference(model)
    rng = np.random.default_rng(123)
    small = [rng.uniform(-11, 1, (n, 128)).astype(np.float32) for n in (1, 2, 3, 4, 5, 31, 120, 121)]
    small.append(np.full((80, 128), -10, np.float32))
    long = fixture(model, 3205)
    torch.set_num_threads(args.threads)
    print(f"torch {torch.__version__}, ORT {ort.__version__} (1 thread), "
          f"native and PyTorch CPU {args.threads} threads, {args.runs} repeats")
    cuda_model = None
    if args.cuda:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.conv.fp32_precision = "ieee"
        cuda_model = copy.deepcopy(model).cuda()
        print(f"CUDA {torch.version.cuda}, {torch.cuda.get_device_name()}, FP32, transfers excluded")
    measurements = []
    cases = [(x, 0) for x in small] + [(long[:1600], args.runs), (long, 0),
                                      (np.tile(long, (3, 1)), 0)]  # two chunk boundaries
    if args.mel:
        cases.append((np.fromfile(args.mel, "<f4").reshape(-1, 128), args.runs))
    for path in args.models:
        with ExitStack() as stack:
            natives = []
            for library in [args.library, *args.extra_libraries]:
                impl = Native(library, path, args.threads)
                stack.callback(impl.close)
                natives.append(impl)
            for x, runs in cases:
                compare(model, natives, x, runs, q_model, cuda_model, measurements)
    if args.json:
        report = dict(platform=platform.platform(), python=platform.python_version(),
                      torch=torch.__version__, onnxruntime=ort.__version__,
                      gpu=torch.cuda.get_device_name() if args.cuda else None,
                      threads=args.threads, warmups=3, runs=args.runs, measurements=measurements)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
