# v0.1.2 性能测试

[English](README.md) · [1 线程原始数据](mel-1.json) · [12 线程原始数据](mel-12.json) · [波形原始数据](waveform.json)

Windows 11、Intel Xeon E5-2675 v3、GeForce RTX 2070、MSVC 19.50 x64 Release。所有后端都在同一台机器上测量。为复现无 AVX2 时的执行路径，分别编译了默认版、关闭 AVX2 的 AVX 版、关闭两种 AVX 的 SSE2 版，以及关闭 AVX2 的 v0.1.1 通用版。PyTorch 和 ONNX Runtime 保留默认 CPU 指令集分派。表中数据不能外推到旧处理器或 ARM64。

## 从 Mel 到 F0

每次处理同一份 1600 帧合成 Mel，批量为 1。表中为 3 次预热后 11 次调用的墙钟耗时中位数，单位为毫秒。线程数是主机设置。原生库、PyTorch CPU 和 PyTorch CUDA 均包含网络、解码及 0.06 置信度阈值判断。CUDA 使用 FP32，关闭 TF32，计时前后同步。模型加载、Mel 提取、跨设备传输和周期修正在计时之外。

| 实现 | 1 线程 | 12 线程 |
| --- | ---: | ---: |
| libastraf0 AVX2 + FMA · FP32 | 53.54 | 6.16 |
| libastraf0 AVX · FP32 | 85.87 | 9.10 |
| libastraf0 SSE2 · FP32 | 227.39 | 22.67 |
| v0.1.1 通用版 · FP32 | 713.61 | 68.54 |
| PyTorch CPU · FP32 | 160.00 | 39.12 |
| PyTorch CUDA · FP32 | 15.49 | 18.89 |
| libastraf0 AVX2 + FMA · Q8 | 51.67 | 8.55 |
| libastraf0 AVX · Q8 | 87.37 | 10.84 |
| libastraf0 SSE2 · Q8 | 209.04 | 23.77 |
| v0.1.1 通用版 · Q8 | 744.27 | 84.00 |

与上游 FP32、单独模拟量化的 PyTorch 和 ONNX Runtime 核对了两种模型，覆盖 1 至 9615 帧的输入。检查各帧 logits、清浊判断、F0 和置信度。Q8 行展示原生部分权重量化模型的速度。PyTorch 计时只使用 FP32。

## 从波形到 F0

| 实现 | CPU 耗时 (ms) | 墙钟耗时 (ms) | 实时倍数 |
| --- | ---: | ---: | ---: |
| libastraf0 AVX2 + FMA | 53.29 | 53.65 | 187.6 ± 4.0× |
| libastraf0 AVX | 74.61 | 75.19 | 134.0 ± 1.2× |
| AstraF0 · PyTorch CPU | 112.91 | 114.26 | 88.6 ± 1.6× |
| libastraf0 SSE2 | 152.64 | 153.90 | 65.5 ± 1.3× |
| HSPE-Fast · ONNX Runtime | 176.47 | 177.66 | 56.7 ± 2.9× |
| HSPE · ONNX Runtime | 563.92 | 568.14 | 17.7 ± 0.3× |

参考 [pitch-benchmark v2.1](https://github.com/lars76/pitch-benchmark/blob/9d6bab29ce1102c519f991a71510c4746ffa0a71/speed.py)。使用 10 秒、16 kHz 单声道谐波信号，基频为 440 Hz。各实现依次固定在逻辑 CPU 28 上，使用独立进程。按种子 0 随机排列每轮顺序。每项预热一次，连续计时至少 6 秒，共 5 轮。表中为各轮单次平均时间的中位数。实时倍数为 10 秒除以进程 CPU 时间，± 为五轮倍数的样本标准差。

计时包含前端、推理、解码和 16 ms 时间网格对齐，排除模型加载和文件读写。原生 FP32 使用同一份无 AVX 编译选项的 C++ Mel 前端，所有 AstraF0 实现关闭周期修正。HSPE-Fast 和离线 HSPE 均调用官方 `detect` 处理整段波形，使用 ONNX Runtime CPU。这里仅比较吞吐，未评估首帧延迟或准确率。

## 在 Windows 上复现

在 v0.1.2 源码根目录用 PowerShell 执行。需要 Visual Studio C++ 工具、CMake 和 Git。若已有参考仓库，先核对提交即可。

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

### Mel 对照

测试环境为 Python 3.10、NumPy 1.26.4、PyTorch 2.12.1+cu130、torchaudio 2.11.0+cpu、ONNX 1.22.0 和 ONNX Runtime 1.23.0。准备带上述依赖的 Python 环境。无 CUDA 时省略 `--cuda`。

```powershell
$extra = 'build-v012/avx/Release/astraf0.dll',
         'build-v012/fallback/Release/astraf0.dll',
         'build-v012/old/Release/astraf0.dll'
foreach ($t in 1,12) {
    python tools/compare.py build-v012/default/Release/astraf0.dll --extra-libraries @extra --threads $t --runs 11 --cuda --json "build-v012/mel-$t.json"
}
```

### 波形对照

下列命令使用 uv 创建独立的 CPU 环境。已测版本为 PyTorch 和 torchaudio 2.11.0+cpu、ONNX Runtime 1.32.0。请遵守 [HSPE 作者的模型使用说明](https://github.com/IAHispano/HSPE/tree/fe04e918ef2fd83ffd3d50a78a04b824082eb6dc#license--citation)，权重仅供研究和非商业评测。脚本按官方清单核对 SHA-256。基准单独下载固定版本的 pocketfft 头文件。离线构建可用 `-DPOCKETFFT_DIR=目录` 指定已下载的头文件目录。根据本机实际情况调整逻辑 CPU 编号。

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
