# Building libastraf0

[简体中文](build.zh-CN.md) · [Integration guide](integration.md)

The source tree includes both FP32 and Q8 models. Building the native library and CLI requires CMake 3.16+, a C++17 compiler and system threads. The default test suite also uses a C compiler. Python is optional and only needed for packaging, model export and reference checks.

## Get the source

Use GCC or Clang on Linux, the Xcode Command Line Tools on macOS, or Visual Studio with the C++ desktop workload on Windows. Run the commands below on the target architecture.

```sh
git clone --depth 1 https://github.com/KakaruHayate/libastraf0.git
cd libastraf0
```

## Build a standalone CLI

### Linux and macOS

```sh
cmake -S . -B build-cli -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build build-cli --config Release --parallel
ctest --test-dir build-cli -C Release --output-on-failure
cmake --install build-cli --config Release --component cli --prefix build-cli/dist
./build-cli/dist/bin/astraf0_cli models/astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

### Windows

Use PowerShell with the Visual Studio generator. For ARM64, install the MSVC ARM64 tools and replace `-A x64` with `-A ARM64`.

```powershell
cmake -S . -B build-cli -A x64 -DBUILD_SHARED_LIBS=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
cmake --build build-cli --config Release --parallel
ctest --test-dir build-cli -C Release --output-on-failure
cmake --install build-cli --config Release --component cli --prefix build-cli/dist
.\build-cli\dist\bin\astraf0_cli.exe models/astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

The `cli` component installs just the executable. These configurations link libastraf0 statically, along with the MSVC runtime on Windows. Linux and macOS use the system runtime libraries. The final command requires a [Mel input file](integration.md#input-and-output). Pass `models/astraf0-q8.onnx` to use Q8. With older versions of CTest that lack `--test-dir`, run `ctest -C Release --output-on-failure` inside the build directory.

## Install the library

Use a separate build directory for the development package. Set `BUILD_SHARED_LIBS` to `OFF` for a static library. Visual Studio also accepts `-A x64` or `-A ARM64`.

```sh
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-lib --config Release --parallel
ctest --test-dir build-lib -C Release --output-on-failure
cmake --install build-lib --config Release --prefix build-lib/install
```

The full installation includes the C header, library, CMake package configuration, enabled tools, and the models and license in `share/astraf0/models/`. Set `CMAKE_PREFIX_PATH` to the absolute installation prefix in the consuming project.

| Option | Default | Purpose |
| --- | --- | --- |
| `BUILD_SHARED_LIBS` | `ON` | Build a shared library |
| `ASTRAF0_CLI` | `ON` | Build `astraf0_cli` |
| `ASTRAF0_BENCHMARK` | `ON` | Build `astraf0_bench` |
| `BUILD_TESTING` | `ON` | Test both models through the C API |
| `ASTRAF0_AVX2` | `ON` | Include AVX2 + FMA kernels in supported x86-64 builds |
| `ASTRAF0_AVX` | `ON` | Include independent AVX kernels that require no FMA in supported x86-64 builds |

### CPU backend selection

The default x64 binary includes three paths. On the first inference or call to `astraf0_backend()`, the library checks CPU and OS support and selects `avx2+fma`, `avx` or `sse2`, in that order. ARM64 uses `neon`. Other targets retain `portable`. Models require little-endian IEEE 754 float32. Floating-point rounding can vary slightly between kernels.

Starting with v0.1.2, `-DASTRAF0_AVX2=OFF` still allows AVX on capable CPUs. Add `-DASTRAF0_AVX=OFF` to exclude both AVX paths. When distributing to older CPUs, avoid global flags such as `-march=native`, `-mavx` or `/arch:AVX2`. They can introduce unsupported instructions before runtime dispatch.

## Package and benchmark the CLI

Use the static build above with the CLI and benchmark enabled. The script requires Python 3.9+ and only uses the standard library. Use `python3` where appropriate.

```sh
python tools/package.py build-cli --threads 1 2 4 --runs 7
```

The script installs into a temporary directory, archives only the CLI, then extracts and tests it with both external models. It writes a ZIP on Windows or a compressed tar archive on Linux and macOS. The results stay in `build-cli/benchmark.csv` and appear in the [GitHub Actions summary](https://github.com/KakaruHayate/libastraf0/actions/workflows/build.yml).

To time a single model, run `build-cli/astraf0_bench models/astraf0.onnx 1600 11 1 4 12`. With Visual Studio, use `build-cli/Release/astraf0_bench.exe`. Arguments specify the model, frame count, repetitions and thread counts. The benchmark warms up three times per configuration, checks each prediction against single-thread output and reports median latency and audio duration divided by latency.

## Compare two native builds

Build the baseline and candidate in separate directories with the same compiler and settings. Run the following command from the repository root, substituting the paths to both benchmark executables. On Windows, use `build-baseline/Release/astraf0_bench.exe` and `build-cli/Release/astraf0_bench.exe`.

```sh
python tools/benchmark_compare.py build-baseline/astraf0_bench build-cli/astraf0_bench --frames 100 1600 3205 --threads 1 4 12 24 --runs 15 --rounds 3
```

The script tests both models with synthetic Mel input and alternates which build runs first. Each CSV row shows the median of the per-round medians for one model, frame count and thread count. A positive `latency_reduction_pct` means the candidate took less time. Adjust the thread list for your CPU. Add `9923` to the frame list to exercise two chunk boundaries.

## PyTorch comparison

The [v0.1.2 results and reproduction steps](benchmarks/v0.1.2/README.md) cover AVX, SSE2, the v0.1.1 portable build, PyTorch CPU and CUDA, and a separate single-core waveform test with HSPE and HSPE-Fast. Pass `--extra-libraries` to check and time several builds together, and `--json` to keep every timing.

Build a shared library and install NumPy, PyTorch, torchaudio, ONNX and ONNX Runtime. Use the upstream revision below. On Linux or macOS substitute `build-lib/libastraf0.so` or `build-lib/libastraf0.dylib` for the Windows DLL.

```sh
git clone https://github.com/KdaiP/AstraF0.git .reference/AstraF0
git -C .reference/AstraF0 checkout f1b4d62dc9e71cae825133b83aad1dfa58d81478
python tools/compare.py build-lib/Release/astraf0.dll --threads 1 --runs 11 --cuda
python tools/compare.py build-lib/Release/astraf0.dll --threads 12 --runs 11 --cuda
```

Omit `--cuda` for CPU-only checks. `--threads` sets both the native and PyTorch CPU thread counts. Use `--runs 0` to skip timing or `--mel mel.f32` to include your own input. The script checks logits against ONNX Runtime, validates native FP32 against the upstream network and verifies Q8 against independently quantized PyTorch weights. With CUDA enabled it also compares the upstream GPU and CPU outputs.

The benchmark uses the first 1,600 Mel frames from the same synthetic waveform, batch size one, three warmups and the median of the timed runs. It compares `astraf0_predict` with PyTorch `network`, `_decode` and a confidence threshold of `0.06`. Model loading, feature extraction, waveform-based period refinement and correctness checks are outside the timer. CUDA runs in FP32 with TF32 disabled, synchronizes before and after each timed call and keeps inputs and outputs on the GPU.

## Optional model export

Install `onnxsim` in addition to the dependencies above. The reference export used Python 3.10, NumPy 1.26.4, PyTorch 2.12.1, ONNX 1.22.0 and onnxsim 0.6.5. Export into a separate directory using the upstream checkout from the previous section.

```sh
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt build-lib/models/astraf0.onnx
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt build-lib/models/astraf0-q8.onnx --q8
```

The SHA-256 of `astraf0.pt` is `439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1`. The exporter embeds a format version and CRC32. Editing or reserializing the graph may make it incompatible with the native loader.
