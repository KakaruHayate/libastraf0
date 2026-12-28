# libastraf0

[简体中文](README.zh-CN.md) · [Download CLI](https://github.com/KakaruHayate/libastraf0/releases/latest) · [Build](docs/build.md) · [Integrate](docs/integration.md) · [C API](include/astraf0.h)

libastraf0 is a C++17 CPU inference library for [AstraF0](https://github.com/KdaiP/AstraF0). It estimates fundamental frequency (F0) and confidence every 10 ms from a 128-band log-Mel spectrogram. Use the standalone CLI or link the library through its C API. Neither requires Python, PyTorch or ONNX Runtime.

## Quick start

1. Download the [release archive](https://github.com/KakaruHayate/libastraf0/releases/latest) for Linux, macOS or Windows on x64 or ARM64. Each archive contains only `astraf0_cli` or `astraf0_cli.exe`.
2. Download a model separately. Start with [FP32](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.2/models/astraf0.onnx) or use [Q8](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.2/models/astraf0-q8.onnx) for a smaller file. Q8 quantizes selected weights and may change pitch or voicing decisions. Both use FP32 inputs and outputs.
3. Place the model and `mel.f32` next to the executable. The input is a headerless, little-endian `float32[T,128]` array in frame-major order, 512 bytes per frame. For waveform input, [extract natural-log Mel features](docs/integration.md#input-and-output) first.

Linux and macOS

```sh
./astraf0_cli astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

Windows PowerShell

```powershell
.\astraf0_cli.exe astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

For Q8, substitute `astraf0-q8.onnx`. The optional arguments set the confidence threshold (default `0.06`) and thread count (1–24, default `1`). The CSV columns are `time_s,f0_hz,confidence`. Frames at or below the confidence threshold have an F0 of zero.

## CPU backends and performance

The same x64 binary selects **AVX2 + FMA → AVX → SSE2** according to CPU and OS support. ARM64 uses NEON. Call `astraf0_backend()` to see the selected path.

### Mel to decoded F0

Median FP32 latency in milliseconds on the same 1,600 Mel frames (about 16 seconds of audio). Single-thread throughput reached **8.31×** the v0.1.1 portable build with AVX and **3.14×** with SSE2.

| Implementation | 1 thread | 12 threads |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.54 | 6.16 |
| libastraf0 AVX | 85.87 | 9.10 |
| libastraf0 SSE2 | 227.39 | 22.67 |
| v0.1.1 portable | 713.61 | 68.54 |
| PyTorch CPU | 160.00 | 39.12 |
| PyTorch CUDA | 15.49 | 18.89 |

Xeon E5-2675 v3, RTX 2070 and PyTorch 2.12.1. Three warmups and 11 timed calls per configuration. Thread counts refer to the host. CUDA synchronized before and after each measurement. Timing excludes model loading, Mel extraction and host–device transfers.

### Single-core throughput compared with HSPE

Each implementation processed the same 10 seconds of synthetic 16 kHz audio, including feature extraction, inference, decoding and output grid alignment. CPU time is the median of five per-round means. A higher real-time factor means faster whole-clip processing.

| Implementation | CPU time (ms) | Real-time factor |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.29 | 187.6× |
| libastraf0 AVX | 74.61 | 134.0× |
| AstraF0 · PyTorch CPU | 112.91 | 88.6× |
| libastraf0 SSE2 | 152.64 | 65.5× |
| HSPE-Fast · ONNX Runtime | 176.47 | 56.7× |
| HSPE · ONNX Runtime | 563.92 | 17.7× |

Both tests ran on the same Xeon. Compiler options limited the native kernels while PyTorch and ONNX Runtime kept their default CPU optimizations. These measurements describe throughput on this host. They do not predict speed on older CPUs, first-frame streaming latency or pitch accuracy. [Reproduction steps, Q8 and individual measurements](docs/benchmarks/v0.1.2/README.md)

## License

The native code is licensed under [MPL-2.0](LICENSE). The models were converted from [AstraF0 weights](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) under the [MIT license](models/LICENSE).
