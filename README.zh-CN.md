# libastraf0

[English](README.md)

libastraf0 是 [AstraF0](https://github.com/KdaiP/AstraF0) 的 C++17 CPU 推理库。它从 128 维对数 Mel 频谱估计逐帧基频（F0）和置信度，提供命令行工具和 C 接口。推理无需 Python、PyTorch 或 ONNX Runtime。

[下载 CLI](https://github.com/KakaruHayate/libastraf0/releases/latest) · [从源码构建](docs/build.zh-CN.md) · [集成到项目](docs/integration.zh-CN.md) · [C 接口](include/astraf0.h)

## 快速开始

1. 在 [Releases](https://github.com/KakaruHayate/libastraf0/releases/latest) 选择 Linux、macOS 或 Windows 对应的 x64 或 ARM64 包。解压后只有 `astraf0_cli` 或 `astraf0_cli.exe`。
2. 下载 [FP32 模型](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.2/models/astraf0.onnx) 或体积更小的 [Q8 模型](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.2/models/astraf0-q8.onnx)。两者都使用 FP32 输入和输出。Q8 对部分权重量化，可能改变音高和清浊判定。
3. 将模型和 `mel.f32` 放在 CLI 旁。输入为无文件头、按帧连续排列的小端 `float32[T,128]`，每帧 512 字节。已有音频时，先按[特征规格](docs/integration.zh-CN.md#输入和输出)提取自然对数 Mel。

Linux 和 macOS

```sh
./astraf0_cli astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

Windows PowerShell

```powershell
.\astraf0_cli.exe astraf0.onnx mel.f32 0.06 4 > pitch.csv
```

使用 Q8 时将文件名换为 `astraf0-q8.onnx`。最后两个参数分别为置信度阈值和线程数（1–24），省略时使用 `0.06` 和 `1`。输出 CSV 包含 `time_s,f0_hz,confidence` 三列，每帧间隔 10 ms。置信度不超过阈值时，F0 记为 0。

## CPU 后端与性能

x64 版根据 CPU 和操作系统支持情况自动选择 **AVX2 + FMA → AVX → SSE2**，无 AVX2 的设备可直接使用同一份程序。ARM64 使用 NEON。可通过 `astraf0_backend()` 查看实际后端。

### 从 Mel 到 F0，含解码

同一份 1600 帧 Mel（约 16 秒音频），FP32 中位耗时，单位为毫秒。与 v0.1.1 通用版相比，单线程 AVX 和 SSE2 的吞吐分别提升至 **8.31 倍**和 **3.14 倍**。

| 实现 | 1 线程 | 12 线程 |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.54 | 6.16 |
| libastraf0 AVX | 85.87 | 9.10 |
| libastraf0 SSE2 | 227.39 | 22.67 |
| v0.1.1 通用版 | 713.61 | 68.54 |
| PyTorch CPU | 160.00 | 39.12 |
| PyTorch CUDA | 15.49 | 18.89 |

Xeon E5-2675 v3、RTX 2070、PyTorch 2.12.1。预热 3 次，计时 11 次。线程数为主机端设置。CUDA 每次计时前后同步。耗时不含模型加载、Mel 提取和 CPU 与 GPU 间的数据传输。

### 与 HSPE 的单核速度对比

同一段 10 秒、16 kHz 合成波形，包含特征提取、推理、解码和输出时间网格对齐。每项独立运行 5 轮，表中为单次平均进程 CPU 时间的中位数。实时倍数越高，整段音频处理越快。

| 实现 | CPU 耗时 (ms) | 实时倍数 |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.29 | 187.6× |
| libastraf0 AVX | 74.61 | 134.0× |
| AstraF0 · PyTorch CPU | 112.91 | 88.6× |
| libastraf0 SSE2 | 152.64 | 65.5× |
| HSPE-Fast · ONNX Runtime | 176.47 | 56.7× |
| HSPE · ONNX Runtime | 563.92 | 17.7× |

两项测试均在同一台 Xeon 上运行。通过编译选项限制 libastraf0 的指令集，PyTorch 和 ONNX Runtime 使用各自默认的 CPU 优化。结果只反映本机吞吐，不能推断旧 CPU 实际速度、流式首帧延迟或音高精度。[复现步骤、Q8 与逐次数据](docs/benchmarks/v0.1.2/README.zh-CN.md)

## 许可

原生代码采用 [MPL-2.0](LICENSE)。模型由 [AstraF0 权重](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) 转换，采用 [MIT 许可](models/LICENSE)。
