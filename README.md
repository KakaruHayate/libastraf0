# libastraf0

用 C++17 实现 [AstraF0](https://github.com/KdaiP/AstraF0) 的 CPU 推理，支持 1～24 线程，提供 C ABI。输入已计算好的 128 维对数 Mel，输出逐帧 F0（Hz）和置信度，也可直接读取 360 维 logits。运行时无需 Python、PyTorch、ONNX Runtime 或 BLAS。

[下载构建产物和查看实测结果](https://github.com/KakaruHayate/libastraf0/actions/workflows/build.yml) · [C 接口](include/astraf0.h) · [本机性能](#性能与对照测试)

## 模型

两份 ONNX 文件都能直接在 [Netron](https://netron.app/) 查看网络和权重。输入为 `mel: float32[T,128]`，输出为 `logits: float32[T,360]`，帧数 `T ≥ 1` 可变。F0 和置信度由原生库解码。建议先用 FP32 验证输入。

| 文件 | 大小 | onnxsim 化简前 → 后 | 权重 |
| --- | ---: | ---: | --- |
| [astraf0.onnx](models/astraf0.onnx) | 4,347,816 B | 192 → 178 个节点 | FP32 |
| [astraf0-q8.onnx](models/astraf0-q8.onnx) | 1,686,293 B | 213 → 199 个节点 | 21 个 FFN 矩阵按输出通道对称量化为 INT8，其余 FP32 |

Q8 的文件体积减少约 61%。ONNX 图中保留 21 个 `DequantizeLinear` 节点。原生库按 16 个输出通道展开一小块权重，激活和累加均使用 FP32。Q8 的主要收益是减小体积，速度取决于 CPU 和序列长度。

原生加载器仅支持本项目导出器生成的 ONNX。它校验版本、CRC32、权重名称、形状和类型，加载时重排权重，然后运行固定网络。第三方工具重新序列化或修改图可能破坏加载兼容性。常规 ONNX 推理引擎可直接执行这两份模型。

## 快速使用

进入 [GitHub Actions](https://github.com/KakaruHayate/libastraf0/actions/workflows/build.yml) 的成功运行，在 Artifacts 中按操作系统和 CPU 架构下载。Linux、macOS 使用 `.tar.gz`，Windows 使用 `.zip`。解压后进入包内的 `libastraf0-系统-架构` 目录。包内有 97 帧合成样例 `example.f32` 和 FP32 输出 `example.csv`。

Windows PowerShell

```powershell
.\bin\astraf0_cli.exe .\share\astraf0\models\astraf0.onnx example.f32 0.06 4 > pitch.csv
```

Linux 或 macOS

```sh
./bin/astraf0_cli share/astraf0/models/astraf0.onnx example.f32 0.06 4 > pitch.csv
```

最后两个参数是阈值和线程数，省略时分别为 0.06 和 1。输入文件为无头、小端、连续的 `float32[T,128]`，每帧 512 字节。第 `t` 帧第 `m` 个频带位于 `mel[t * 128 + m]`。CSV 列为 `time_s,f0_hz,confidence`，每帧 10 ms。置信度不超过阈值时 F0 为 0，置信度仍保留。

如果已有上游 `MelFrontend` 的输出张量 `mel`，其形状为 `[1,128,T]`。按以下方式转为 CLI 输入。

```python
mel[0].transpose(0, 1).detach().cpu().float().contiguous().numpy().astype("<f4").tofile("mel.f32")
```

### Mel 约定

- 与上游一致的特征来自 16 kHz 单声道，FFT 和 Hann 窗均为 1024 点，帧移 160 点，中心对齐、反射填充。
- 幅度谱使用 `sqrt(real² + imag² + 1e-6)`。Mel 滤组为 20–8000 Hz、128 个频带，频率标度和归一化均使用 Slaney。
- 输入值为 `ln(max(mel, 1e-5))`。dB、功率谱或不同频带配置会改变模型结果。
- 库从 Mel 开始，不含重采样、STFT、Mel 提取或依赖波形的周期修正。对照目标为上游 `network` 和 `_decode`，`period_weight=0`。输出长度等于输入帧数。

## 从源码构建

需要 CMake 3.16+ 和支持 C++17 的编译器。默认构建共享库、CLI、原生 benchmark 和 C 接口测试。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
cmake --install build --config Release --prefix build/install
```

旧版 CTest 可在 `build` 目录中执行 `ctest -C Release --output-on-failure`。Visual Studio 多配置构建的 CLI 位于 `build/Release`，单配置构建通常位于 `build`。

| 配置参数 | 作用 |
| --- | --- |
| `-DBUILD_SHARED_LIBS=OFF` | 构建静态库 |
| `-DASTRAF0_AVX2=OFF` | 只编译通用 C++ 路径 |
| `-DASTRAF0_CLI=OFF` | 跳过 CLI |
| `-DASTRAF0_BENCHMARK=OFF` | 跳过原生 benchmark |
| `-DBUILD_TESTING=OFF` | 跳过 C 测试程序 |
| `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` | MSVC Release 静态链接运行库，适合独立部署 |

x86-64 构建会在运行时检查 AVX2、FMA 及操作系统的向量寄存器支持，其他平台使用通用实现。模型文件要求小端 IEEE 754 float32。用 `astraf0_backend()` 查询实际路径。

## 接入 C 或 C++

```c
#include <astraf0.h>

astraf0_status estimate(const char *path, const float *mel, size_t frames,
                        float *hz, float *confidence) {
    astraf0_model *model = NULL;
    astraf0_status status = astraf0_load(path, &model);
    if (status == ASTRAF0_OK) status = astraf0_set_threads(model, 4);
    if (status == ASTRAF0_OK) {
        status = astraf0_predict(model, mel, frames, ASTRAF0_DEFAULT_THRESHOLD,
                                 hz, confidence);
    }
    astraf0_free(model);
    return status;
}
```

- `astraf0_set_threads` 设定每个句柄的总线程数（含调用线程），范围为 1～24，默认 1。工作线程按层并行处理不同帧，少于 48 帧的阶段直接由调用线程完成。改变配置时重建线程池，参数非法时保留原配置。
- 生产使用时可保留模型句柄并重复调用。每个句柄复用工作区，并发推理请使用独立句柄。单次调用处理一条非空序列，所有输入值必须有限。
- `hz` 和 `confidence` 各由调用者提供 `T` 个 float，后者可传 `NULL`。输入和输出缓冲区应互不重叠。阈值有效范围为 [0, 1]。
- `astraf0_load_memory` 会复制模型数据，加载后可立即释放原始字节。错误说明由 `astraf0_status_string` 返回。
- `astraf0_logits` 输出连续的 `float32[T, 360]`，可供自定义解码器使用。默认解码对峰值左右各 4 个频点按 sigmoid 概率加权，在音分域求均值后转成 Hz。
- 长序列内部每次处理 1600 个目标帧，两侧各取最多 296 帧上下文，保持四倍池化对齐。共享工作区最大约 7.03 MiB（不计线程栈），与总时长无关。直接把输入拆成独立短片段会丢失边界上下文。

通过 CMake 的 `add_subdirectory` 或安装后的 `find_package(astraf0 CONFIG REQUIRED)` 引入，链接 `astraf0::astraf0`。安装目录包含 `include/astraf0.h`、库文件和 `share/astraf0/models`。Windows 部署时将 `bin/astraf0.dll` 放在应用程序的可执行文件旁。

## 性能与对照测试

### 原生 benchmark

```sh
./bin/astraf0_bench share/astraf0/models/astraf0.onnx 1600 11 1 2 4 8 12 16 24
```

模型路径后依次为帧数、计时次数和一个或多个线程数，默认 1600 帧、7 次、单线程。每组先预热 3 次，取中位数。输入为确定性的合成 Mel，计时覆盖 Mel 校验、推理与解码，排除模型加载、线程池创建、文件读写和结果校验。每次计时后逐元素对照单线程输出。CSV 中的 `realtime_x` 等于 `帧数 × 10 ms / 耗时`。

本机 Intel Xeon E5-2675 v3，16 核 32 逻辑线程，Windows x64，MSVC 19.50 Release，AVX2/FMA。下表为 11 次计时的中位数，单位为毫秒。

| 线程 | 100 帧 FP32 | 100 帧 Q8 | 1600 帧 FP32 | 1600 帧 Q8 | 3205 帧 FP32 | 3205 帧 Q8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3.94 | 3.95 | 59.43 | 60.09 | 129.91 | 131.27 |
| 2 | 3.06 | 3.09 | 32.11 | 32.44 | 70.78 | 71.24 |
| 4 | 2.08 | 2.31 | 19.19 | 19.95 | 41.84 | 47.21 |
| 8 | 2.04 | 2.35 | 10.61 | 13.88 | 25.22 | 31.09 |
| 12 | 1.88 | 2.25 | 8.89 | 12.58 | 21.85 | 29.10 |
| 16 | 2.14 | 2.26 | 9.84 | 11.06 | 23.77 | 25.36 |
| 24 | 2.25 | 2.36 | 8.90 | 9.09 | 20.68 | 21.78 |

在这台主机上，1600 帧 FP32 用 12 线程达到约 1800 倍实时，24 线程耗时接近。更长的输入和 Q8 可以尝试 24 线程。短输入容易受线程调度开销影响，建议按目标设备和实际帧长测试。

[构建流程](.github/workflows/build.yml) 分别在 Linux、macOS、Windows 的 x64 和 ARM64 上执行 CTest、安装后 CLI 测试及两种精度的 benchmark。每个包内的 `benchmark.csv` 和对应任务摘要记录该台托管机器的结果。可用 `python tools/package.py build` 复现打包，默认测试 1、2 和最多 4 线程，按机器逻辑 CPU 数截断。可指定 `--threads 1 2 4 8 12 16 24 --runs 11`。

### 与上游对照

用上游前端从合成波形提取 1600 帧 Mel，单线程、预热 3 次、取 11 次中位数。PyTorch 2.12.1 CPU FP32 为 158.45 ms，原生 FP32 为 60.34 ms，原生 Q8 为 60.32 ms。计时均从 Mel 开始。

另用 3205 帧合成变频谐波、停顿和噪声测试两处分块接缝。参照为相同完整 Mel 上的一次上游 FP32 前向。音高误差仅统计两边都判为有声的 2617 帧。

| 模型 | 清浊判定差异 | 最大置信度绝对差 | 音高绝对误差 P95 | 最大音高绝对误差 |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 0 帧 | 0.00000138 以内 | 0.00118 音分 | 0.00231 音分 |
| Q8 | 0 帧 | 0.1156 | 0.539 音分 | 1.432 音分 |

这些数字只描述合成样本上的实现差异。随机 Mel 压力测试中，Q8 会改变部分清浊判定，偶尔也会切换到远处的峰。尚未在真实人声数据集上评估 Q8 的音高准确率。

### 复现权重和验证

导出环境为 Python 3.10、NumPy 1.26.4、PyTorch 2.12.1、ONNX 1.22.0、onnxsim 0.6.5（IR 8，opset 17）。对照测试还需要 torchaudio 和 ONNX Runtime（实测 1.23.0）。常规 CMake 构建和原生推理可直接使用仓库中的 ONNX 文件。

```sh
git clone https://github.com/KdaiP/AstraF0.git .reference/AstraF0
git -C .reference/AstraF0 checkout f1b4d62dc9e71cae825133b83aad1dfa58d81478
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt models/astraf0.onnx
python tools/export_model.py .reference/AstraF0/astraf0/astraf0.pt models/astraf0-q8.onnx --q8
python tools/compare.py build/Release/astraf0.dll --runs 11
python tools/compare.py build/Release/astraf0.dll --threads 24 --runs 0
```

根据平台调整共享库路径，也可追加 `--mel mel.f32` 测试自己的特征。脚本逐帧比较 ONNX Runtime 与原生 logits，显示两种模型相对于上游 FP32 的差异，并分别用原始权重和在 PyTorch 中独立量化的权重校验两条路径，覆盖 logits、F0、置信度及清浊判定。

原始 `astraf0.pt` SHA-256 为 `439ea8a8d2b98ae8b58ac2ea72cbe0ece6b260b7a388293943bd68bd4edbf3c1`。导出器校验张量名称、尺寸与有限值，加载器检查格式版本、长度和 CRC32。

## 许可

原生实现沿用仓库的 [MPL-2.0](LICENSE)。模型由 [AstraF0 上游权重](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) 转换，保留 [上游 MIT 许可](models/LICENSE)。
