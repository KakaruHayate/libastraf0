# 从源码构建

[English](build.md)

预编译包只提供命令行程序。需要在自己的项目中调用 C 接口时，可以[直接引入源码或安装库](integration.zh-CN.md)。仓库已包含 FP32 和 Q8 模型，常规构建无需 Python、PyTorch 或 ONNX Runtime。

## 准备工具

使用 CMake 3.16 或更高版本、支持 C++17 的编译器和系统线程库。默认测试还需要 C 编译器。Linux 可使用 GCC 或 Clang，macOS 使用 Xcode Command Line Tools，Windows 使用带 C++ 桌面开发工具的 Visual Studio。在目标架构的原生环境中执行下列命令。

```sh
git clone --depth 1 https://github.com/KakaruHayate/libastraf0.git
cd libastraf0
```

## 构建独立 CLI

### Linux 和 macOS

```sh
cmake -S . -B build-cli -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF
cmake --build build-cli --config Release --parallel
ctest --test-dir build-cli -C Release --output-on-failure
cmake --install build-cli --config Release --component cli --prefix build-cli/dist
./build-cli/dist/bin/astraf0_cli models/astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

### Windows

在 PowerShell 中使用 Visual Studio 生成器。ARM64 构建将 `-A x64` 替换为 `-A ARM64`，并安装匹配的 MSVC 工具集。

```powershell
cmake -S . -B build-cli -A x64 -DBUILD_SHARED_LIBS=OFF -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded
cmake --build build-cli --config Release --parallel
ctest --test-dir build-cli -C Release --output-on-failure
cmake --install build-cli --config Release --component cli --prefix build-cli/dist
.\build-cli\dist\bin\astraf0_cli.exe models/astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

`--component cli` 只安装可执行文件。上述命令静态链接 libastraf0，Windows 同时静态链接 MSVC 运行库。Linux 和 macOS 仍使用系统运行库。最后一条命令需要准备 [Mel 输入](integration.zh-CN.md#输入和输出)，使用 Q8 时将模型路径换成 `models/astraf0-q8.onnx`。对于不支持 `ctest --test-dir` 的旧版 CTest，可进入构建目录执行 `ctest -C Release --output-on-failure`。

## 构建并安装开发库

在仓库根目录使用单独的构建目录。默认构建共享库，静态库可将 `ON` 改为 `OFF`。Visual Studio 会使用默认目标架构，也可以显式指定 `-A x64` 或 `-A ARM64`。

```sh
cmake -S . -B build-lib -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON
cmake --build build-lib --config Release --parallel
ctest --test-dir build-lib -C Release --output-on-failure
cmake --install build-lib --config Release --prefix build-lib/install
```

完整安装包含 `include/astraf0.h`、库、CMake 包配置、已启用的工具，以及 `share/astraf0/models/` 下的模型和许可。将安装前缀的绝对路径传给消费项目的 `CMAKE_PREFIX_PATH`，即可使用 `find_package(astraf0 CONFIG REQUIRED)`。

| 配置项 | 独立构建默认值 | 作用 |
| --- | --- | --- |
| `BUILD_SHARED_LIBS` | `ON` | 关闭后静态链接 libastraf0 |
| `ASTRAF0_CLI` | `ON` | 构建 `astraf0_cli` |
| `ASTRAF0_BENCHMARK` | `ON` | 构建 `astraf0_bench` |
| `BUILD_TESTING` | `ON` | 构建 C 接口测试，验证两种模型 |
| `ASTRAF0_AVX2` | `ON` | 为支持的 x86-64 构建加入 AVX2 + FMA 内核 |
| `ASTRAF0_AVX` | `ON` | 为支持的 x86-64 构建加入独立的 AVX 内核，无需 FMA |

### CPU 后端选择

x64 默认将三种内核编入同一个程序。首次推理或调用 `astraf0_backend()` 时，库根据 CPU 和操作系统的支持情况依次选择 `avx2+fma`、`avx`、`sse2`。ARM64 使用 `neon`，其余目标保留 `portable`。模型要求小端 IEEE 754 float32。不同内核的浮点舍入可能略有差异。

从 v0.1.2 起，单独设置 `-DASTRAF0_AVX2=OFF` 仍允许在支持 AVX 的 CPU 上使用 AVX。要完全排除两个 AVX 内核，增加 `-DASTRAF0_AVX=OFF`。面向旧 CPU 分发时，避免给整个工程设置 `-march=native`、`-mavx` 或 `/arch:AVX2` 等全局选项，以免编译器在分派前生成目标设备不支持的指令。

## 复现发布包和原生基准

在上述静态构建目录上运行打包脚本，需要 Python 3.9+，并保留 CLI 和基准工具。Linux 和 macOS 可将 `python` 替换为 `python3`。

```sh
python tools/package.py build-cli --threads 1 2 4 --runs 7
```

脚本在临时目录执行安装，将 CLI 单独归档，再解压到空目录，用两份外部模型核对推理结果。生成的 `libastraf0-系统-架构.zip`（Windows）或 `.tar.gz`（Linux、macOS）仅含一个可执行文件。基准数据保存在构建目录的 `benchmark.csv`，GitHub Actions 还会将结果写入[运行摘要](https://github.com/KakaruHayate/libastraf0/actions/workflows/build.yml)。

可单独运行 `build-cli/astraf0_bench models/astraf0.onnx 1600 11 1 4 12`，Visual Studio 的程序位于 `build-cli/Release/astraf0_bench.exe`。参数依次为模型路径、帧数、重复次数及一个或多个线程数。程序使用合成 Mel，预热 3 次，报告中位延迟和实时倍数（音频时长除以耗时），并逐次核对多线程和单线程输出。

## 比较两个原生版本

使用相同的编译器和配置，将基线版和待测版分别构建到两个目录。在仓库根目录运行以下命令，并替换两个基准程序的路径。Windows 下可使用 `build-baseline/Release/astraf0_bench.exe` 和 `build-cli/Release/astraf0_bench.exe`。

```sh
python tools/benchmark_compare.py build-baseline/astraf0_bench build-cli/astraf0_bench --frames 100 1600 3205 --threads 1 4 12 24 --runs 15 --rounds 3
```

脚本使用合成 Mel 测试两个模型，每轮交替两个版本的运行顺序。CSV 每行对应一种模型、帧数和线程数组合，先对每轮计时取中位数，再取各轮的中位数。`latency_reduction_pct` 为正表示待测版耗时更低。可根据 CPU 调整线程数，在帧数列表中追加 `9923` 可覆盖两处分块接缝。

## 复现 PyTorch 对照

[v0.1.2 基准与复现步骤](benchmarks/v0.1.2/README.zh-CN.md)包含 AVX、SSE2、v0.1.1 通用版、PyTorch CPU/CUDA 对照，以及从波形开始的 HSPE 与 HSPE-Fast 单核测试。使用 `--extra-libraries` 可在一次运行中验证并测量多个库，`--json` 保存逐次耗时。

使用共享库构建。对照脚本依赖 NumPy、PyTorch、torchaudio、ONNX 和 ONNX Runtime。下列命令使用与仓库模型对应的上游提交。Windows 使用 `build-lib/Release/astraf0.dll`，Linux 和 macOS 分别替换为 `build-lib/libastraf0.so` 和 `build-lib/libastraf0.dylib`。

```sh
git clone https://github.com/KdaiP/AstraF0.git .reference/AstraF0
git -C .reference/AstraF0 checkout f1b4d62dc9e71cae825133b83aad1dfa58d81478
python tools/compare.py build-lib/Release/astraf0.dll --threads 1 --runs 11 --cuda
python tools/compare.py build-lib/Release/astraf0.dll --threads 12 --runs 11 --cuda
```

无 CUDA 时省略 `--cuda`。`--threads` 同时设置原生库线程数和 PyTorch CPU 算子线程数。`--runs 0` 只做数值校验，`--mel mel.f32` 可追加自己的输入。脚本对照 ONNX Runtime 的 logits，使用上游 FP32 和独立模拟的 Q8 权重检查原生结果。启用 CUDA 时也将上游 GPU 结果与 CPU 结果进行比较。

性能对照取同一段合成信号的前 1600 帧 Mel，批量大小为 1。每组预热 3 次，再取多次测量的中位数。原生侧调用 `astraf0_predict`，PyTorch 侧执行 `network`、`_decode` 和同样的 `0.06` 清浊阈值判断。计时排除加载、Mel 提取及音频周期修正。CUDA 使用 FP32，关闭 TF32，输入和输出均驻留显存，每次计时前后同步。跨设备传输和正确性检查均在计时之外。

## 可选的模型导出

导出需要额外安装 `onnxsim`。可复现环境为 Python 3.10、NumPy 1.26.4、PyTorch 2.12.1、ONNX 1.22.0、onnxsim 0.6.5。使用上一节检出的权重，先写入独立目录。

```sh
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt build-lib/models/astraf0.onnx
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt build-lib/models/astraf0-q8.onnx --q8
```

上游 `astraf0.pt` 的 SHA-256 为 `439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1`。导出器嵌入格式版本和 CRC32，重新保存或修改 ONNX 图可能导致原生加载器拒绝该文件。
