# v0.1.2 benchmarks

[简体中文](README.zh-CN.md) · [1 thread](mel-1.json) · [12 threads](mel-12.json) · [Waveform measurements](waveform.json)

Windows 11, Intel Xeon E5-2675 v3, GeForce RTX 2070 and MSVC 19.50 x64 Release. All timings are from the same host. The native builds used default dispatch, AVX2 disabled, both AVX paths disabled, and v0.1.1 with AVX2 disabled. PyTorch and ONNX Runtime kept their own CPU dispatch. Results on older processors and ARM64 will vary.

## Mel to F0

Each call takes the same 1,600 synthetic Mel frames at batch size one. Values are median wall time in milliseconds over 11 calls after three warmups. Thread counts refer to the host. Native and PyTorch CPU/CUDA timings include the network, decoding and a 0.06 confidence threshold. CUDA used FP32 with TF32 disabled and synchronized on either side of every measurement. Loading, Mel extraction, device transfers and period refinement were excluded.

| Implementation | 1 thread | 12 threads |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA · FP32 | 53.54 | 6.16 |
| libastraf0 AVX · FP32 | 85.87 | 9.10 |
| libastraf0 SSE2 · FP32 | 227.39 | 22.67 |
| v0.1.1 portable · FP32 | 713.61 | 68.54 |
| PyTorch CPU · FP32 | 160.00 | 39.12 |
| PyTorch CUDA · FP32 | 15.49 | 18.89 |
| libastraf0 AVX2 + FMA · Q8 | 51.67 | 8.55 |
| libastraf0 AVX · Q8 | 87.37 | 10.84 |
| libastraf0 SSE2 · Q8 | 209.04 | 23.77 |
| v0.1.1 portable · Q8 | 744.27 | 84.00 |

Both models were checked against their respective references using upstream FP32, independently simulated quantization in PyTorch and ONNX Runtime. Inputs spanned 1 to 9,615 frames. Checks cover logits, voicing, F0 and confidence. The Q8 rows time native inference with partially quantized weights. PyTorch timings use FP32 only.

## Waveform to F0

| Implementation | CPU time (ms) | Wall time (ms) | Real-time factor |
| --- | ---: | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.29 | 53.65 | 187.6 ± 4.0× |
| libastraf0 AVX | 74.61 | 75.19 | 134.0 ± 1.2× |
| AstraF0 · PyTorch CPU | 112.91 | 114.26 | 88.6 ± 1.6× |
| libastraf0 SSE2 | 152.64 | 153.90 | 65.5 ± 1.3× |
| HSPE-Fast · ONNX Runtime | 176.47 | 177.66 | 56.7 ± 2.9× |
| HSPE · ONNX Runtime | 563.92 | 568.14 | 17.7 ± 0.3× |

Based on [pitch-benchmark v2.1](https://github.com/lars76/pitch-benchmark/blob/9d6bab29ce1102c519f991a71510c4746ffa0a71/speed.py). Each method processed ten seconds of mono 16 kHz harmonics at a 440 Hz fundamental. Five rounds ran in shuffled order with seed 0, one process at a time pinned to logical CPU 28. Each process warmed up once and measured at least six seconds. Times are medians of per-round means. The real-time factor divides ten seconds by process CPU time. ± denotes the sample standard deviation of the five factors.

Timing covers frontend processing, inference, decoding and alignment to a 16 ms grid. It excludes model loading and file I/O. All native FP32 paths used the same C++ Mel frontend compiled without AVX flags. Both AstraF0 implementations disabled period refinement. HSPE-Fast and offline HSPE ran the official whole-clip `detect` call with ONNX Runtime CPU. This test measures throughput only. It does not evaluate streaming latency or accuracy.

## Reproduce on Windows

Run PowerShell at the v0.1.2 source root with Visual Studio C++ tools, CMake and Git. Existing reference checkouts at the specified revisions can be reused.

```powershell
git clone --depth 1 --branch v0.1.1 https://github.com/KakaruHayate/libastraf0.git build-v012/base
git clone https://github.com/KdaiP/AstraF0.git .reference/AstraF0
git -C .reference/AstraF0 checkout --detach f1b4d62dc9e71cae825133b83aad1dfa58d81478

cmake -S . -B build-v012/default -A x64
cmake -S . -B build-v012/avx -A x64 -DASTRAF0_AVX2=OFF
cmake -S . -B build-v012/fallback -A x64 -DASTRAF0_AVX2=OFF -DASTRAF0_AVX=OFF
cmake -S build-v012/base -B build-v012/old -A x64 -DASTRAF0_AVX2=OFF
foreach ($name in 'default','avx','fallback','old') {
    cmake --build "build-v012/$name" --config Release --parallel 4
    ctest --test-dir "build-v012/$name" -C Release --output-on-failure
}
```

### Mel comparison

The measured environment had Python 3.10, NumPy 1.26.4, PyTorch 2.12.1+cu130, torchaudio 2.11.0+cpu, ONNX 1.22.0 and ONNX Runtime 1.23.0. Use a Python environment with these dependencies. Omit `--cuda` on a CPU-only host.

```powershell
$extra = 'build-v012/avx/Release/astraf0.dll',
         'build-v012/fallback/Release/astraf0.dll',
         'build-v012/old/Release/astraf0.dll'
foreach ($t in 1,12) {
    python tools/compare.py build-v012/default/Release/astraf0.dll --extra-libraries @extra --threads $t --runs 11 --cuda --json "build-v012/mel-$t.json"
}
```

### Waveform comparison

The commands below use uv to create a CPU environment with PyTorch and torchaudio 2.11.0+cpu and ONNX Runtime 1.32.0. Follow the [HSPE model terms](https://github.com/IAHispano/HSPE/tree/fe04e918ef2fd83ffd3d50a78a04b824082eb6dc#license--citation) for research and non-commercial evaluation. The script verifies model SHA-256 values against the upstream manifest. This benchmark alone fetches a pinned pocketfft header. For offline builds pass `-DPOCKETFFT_DIR=path` with the header directory. Pick an available logical CPU on your machine.

```powershell
git clone https://github.com/IAHispano/HSPE.git .reference/HSPE-pareto
git -C .reference/HSPE-pareto checkout --detach fe04e918ef2fd83ffd3d50a78a04b824082eb6dc
git clone https://github.com/lars76/pitch-benchmark.git .reference/pitch-benchmark
git -C .reference/pitch-benchmark checkout --detach 9d6bab29ce1102c519f991a71510c4746ffa0a71
foreach ($model in 'hspe_fast.onnx','hspe_offline.onnx') {
    curl.exe -fL "https://huggingface.co/IAHispano/HSPE/resolve/main/$model" -o ".reference/HSPE-pareto/paper/release/$model"
}

cmake -S tools/waveform -B build-waveform -A x64
cmake --build build-waveform --config Release
uv venv --python 3.12 build-waveform/venv
$python = 'build-waveform/venv/Scripts/python.exe'
uv pip install --python $python numpy==2.3.5 onnxruntime==1.32.0 psutil==7.2.2
uv pip install --python $python --index https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchaudio==2.11.0+cpu
& $python tools/waveform/speed.py --native build-v012/default build-v012/avx build-v012/fallback --core 28 --seconds 6 --out build-v012/waveform.json
```
