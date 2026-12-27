# libastraf0

[简体中文](README.zh-CN.md) · [Download CLI](https://github.com/KakaruHayate/libastraf0/releases/latest) · [Build](docs/build.md) · [Integrate](docs/integration.md) · [C API](include/astraf0.h)

libastraf0 is a C++17 CPU inference library for [AstraF0](https://github.com/KdaiP/AstraF0). It estimates fundamental frequency (F0) and confidence every 10 ms from a 128-band log-Mel spectrogram. Use the standalone CLI or link the library through its C API. Neither requires Python, PyTorch or ONNX Runtime.

## Quick start

1. Download the [release archive](https://github.com/KakaruHayate/libastraf0/releases/latest) for Linux, macOS or Windows on x64 or ARM64. Each archive contains only `astraf0_cli` or `astraf0_cli.exe`.
2. Download a model separately. Start with [FP32](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.1/models/astraf0.onnx) or use [Q8](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.1/models/astraf0-q8.onnx) for a smaller file. Q8 quantizes selected weights and may change pitch or voicing decisions. Both use FP32 inputs and outputs.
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

## Performance compared with PyTorch

Median latency in milliseconds for this source build and PyTorch on the same 1,600 Mel frames (about 16 seconds of synthetic audio), including F0 decoding. Lower is better.

| CPU threads | libastraf0 CPU | PyTorch CPU | PyTorch CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 51.36 | 158.30 | 15.87 |
| 12 | 7.74 | 41.16 | 17.04 |

Measured on a Xeon E5-2675 v3 and GeForce RTX 2070 with PyTorch 2.12.1. Each FP32 configuration used three warmups and 11 timed runs. Thread counts refer to the host. CUDA synchronized before and after each run. Timing excludes model loading, feature extraction and host–device transfers. [Reproduce the comparison](docs/build.md#pytorch-comparison)

In a separate [native benchmark](docs/build.md#compare-two-native-builds) with synthetic Mel input, the source build reduced median latency by 14.9–44.9% compared with v0.1.0 across 24 configurations. Both MSVC x64 Release builds ran FP32 and Q8 at 100, 1,600 and 3,205 frames with 1, 4, 12 and 24 threads. Each configuration used three alternating rounds of 15 timed calls per build.

## License

The native code is licensed under [MPL-2.0](LICENSE). The models were converted from [AstraF0 weights](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) under the [MIT license](models/LICENSE).
