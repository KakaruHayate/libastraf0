# libastraf0

[English](README.md)

libastraf0 是 [AstraF0](https://github.com/KdaiP/AstraF0) 的 C++17 CPU 推理库。它从 128 维对数 Mel 频谱估计逐帧基频（F0）和置信度，提供命令行工具和 C 接口。推理无需 Python、PyTorch 或 ONNX Runtime。

[下载 CLI](https://github.com/KakaruHayate/libastraf0/releases/latest) · [从源码构建](docs/build.zh-CN.md) · [集成到项目](docs/integration.zh-CN.md) · [C 接口](include/astraf0.h)

## 快速开始

1. 在 [Releases](https://github.com/KakaruHayate/libastraf0/releases/latest) 选择 Linux、macOS 或 Windows 对应的 x64 或 ARM64 包。解压后只有 `astraf0_cli` 或 `astraf0_cli.exe`。
2. 下载 [FP32 模型](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.1/models/astraf0.onnx) 或体积更小的 [Q8 模型](https://raw.githubusercontent.com/KakaruHayate/libastraf0/v0.1.1/models/astraf0-q8.onnx)。两者都使用 FP32 输入和输出。Q8 对部分权重量化，可能改变音高和清浊判定。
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

## 与 PyTorch 的性能对比

当前源码构建与 PyTorch 使用同一份 1600 帧 Mel（约 16 秒合成音频），从输入到完成 F0 解码的中位耗时如下，单位为毫秒，越低越好。

| CPU 线程数 | libastraf0 CPU | PyTorch CPU | PyTorch CUDA |
| ---: | ---: | ---: | ---: |
| 1 | 51.36 | 158.30 | 15.87 |
| 12 | 7.74 | 41.16 | 17.04 |

测试使用 Xeon E5-2675 v3、GeForce RTX 2070 和 PyTorch 2.12.1。各组均使用 FP32，预热 3 次、计时 11 次。线程数为主机端设置，CUDA 在每次计时前后同步。耗时不含模型加载、Mel 提取或主机与显存间的数据传输。[复现对照测试](docs/build.zh-CN.md#复现-pytorch-对照)

另用合成 Mel 进行[原生版本对照](docs/build.zh-CN.md#比较两个原生版本)，当前源码构建相对 v0.1.0 在 24 种配置下的中位耗时降低了 14.9%–44.9%。两版均使用 MSVC x64 Release，覆盖 FP32 和 Q8、100/1600/3205 帧以及 1/4/12/24 线程。每组交替运行 3 轮，每轮每个版本计时 15 次。

## 许可

原生代码采用 [MPL-2.0](LICENSE)。模型由 [AstraF0 权重](https://github.com/KdaiP/AstraF0/tree/f1b4d62dc9e71cae825133b83aad1dfa58d81478) 转换，采用 [MIT 许可](models/LICENSE)。
