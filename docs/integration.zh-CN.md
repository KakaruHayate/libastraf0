# 集成 libastraf0

[English](integration.md)

libastraf0 提供 [C ABI](../include/astraf0.h)，可从 C、C++ 或支持外部函数调用的语言使用。应用需要链接原生库，并在运行时提供一份配套的 ONNX 模型。只需命令行工具时，请参阅 [CLI 用法](../README.zh-CN.md#快速开始)。

## 在 CMake 项目中链接

在 `pitch-app/` 目录中创建 `CMakeLists.txt` 和下文的 [main.c](#最小-c-程序)。两种接入方式共用同一个目标 `astraf0::astraf0`。启用 C++ 编译器可让 CMake 在静态链接时自动引入 C++ 运行库。

```cmake
cmake_minimum_required(VERSION 3.16)
project(pitch_app LANGUAGES C CXX)

if(ASTRAF0_SOURCE_DIR)
    set(BUILD_SHARED_LIBS OFF)
    set(ASTRAF0_CLI OFF)
    set(ASTRAF0_BENCHMARK OFF)
    add_subdirectory("${ASTRAF0_SOURCE_DIR}" libastraf0 EXCLUDE_FROM_ALL)
else()
    find_package(astraf0 CONFIG REQUIRED)
endif()

add_executable(pitch main.c)
target_link_libraries(pitch PRIVATE astraf0::astraf0)
```

### 直接使用源码

在 `pitch-app` 中运行以下命令。也可以将 `ASTRAF0_SOURCE_DIR` 指向已有的源码目录。示例在应用中静态链接 libastraf0，已有大型项目可将上面的变量设置放在专门的子目录，限制作用范围。

```sh
git clone --depth 1 https://github.com/KakaruHayate/libastraf0.git vendor/libastraf0
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASTRAF0_SOURCE_DIR=vendor/libastraf0
cmake --build build --config Release --parallel
```

模型可从 `vendor/libastraf0/models/` 复制到应用的资源目录。`EXCLUDE_FROM_ALL` 会让应用自行管理模型的安装。

### 使用已安装的库

先按照[构建指南](build.zh-CN.md)安装 libastraf0，然后在 `pitch-app` 中执行以下命令。将 `/path/to/prefix` 替换为安装前缀的绝对路径，例如 `C:/libs/astraf0`。更换链接方式时请使用新的构建目录。

```sh
cmake -S . -B build-installed -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/prefix
cmake --build build-installed --config Release --parallel
```

安装前缀下的 `share/astraf0/models/` 包含模型和许可。动态链接时，Windows 需要把 `bin/astraf0.dll` 部署到应用旁，Linux 和 macOS 需确保动态加载器能找到对应的 `libastraf0.so` 或 `libastraf0.dylib`。MSVC 静态库和应用应使用相同的运行库配置，例如两者都使用默认设置，或 Release 均指定 `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded`。

## 最小 C 程序

将下面的代码保存为 `main.c`。示例创建 97 帧合成 Mel 并输出中间帧的 F0 和置信度。实际项目可以直接传入自己的特征数组。

```c
#include <astraf0.h>
#include <stdio.h>

int main(int argc, char **argv) {
    enum { frames = 97 };
    static float mel[frames * ASTRAF0_MEL_BINS], hz[frames], confidence[frames];
    const int peaks[] = {8, 18, 27, 37, 46, 53, 59, 65};
    astraf0_model *model = NULL;
    if (argc != 2) {
        fprintf(stderr, "Usage: pitch model.onnx\n");
        return 2;
    }
    for (int t = 0; t < frames; ++t) {
        for (int m = 0; m < ASTRAF0_MEL_BINS; ++m)
            mel[t * ASTRAF0_MEL_BINS + m] = -10.f;
        for (int j = 0; j < 8; ++j)
            for (int k = -1; k <= 1; ++k)
                mel[t * ASTRAF0_MEL_BINS + peaks[j] + k] = (k ? -2.f : 0.f) - j * .25f;
    }

    astraf0_status status = astraf0_load(argv[1], &model);
    if (status == ASTRAF0_OK)
        status = astraf0_set_threads(model, 4);
    if (status == ASTRAF0_OK)
        status = astraf0_predict(model, mel, frames,
                                 ASTRAF0_DEFAULT_THRESHOLD, hz, confidence);
    if (status == ASTRAF0_OK)
        printf("%.3f Hz, confidence %.4f\n", hz[48], confidence[48]);
    else
        fprintf(stderr, "%s\n", astraf0_status_string(status));
    astraf0_free(model);
    return status == ASTRAF0_OK ? 0 : 1;
}
```

使用源码接入时，在应用目录执行 `./build/pitch vendor/libastraf0/models/astraf0.onnx`。Visual Studio 的可执行文件为 `.\build\Release\pitch.exe`。使用已安装的库时，替换为 `build-installed` 下的程序和安装前缀下的模型路径。FP32 的参考输出约为 `223.843 Hz, confidence 0.8606`。

## 输入和输出

`astraf0_predict` 接收一条完整序列。`frames` 为正数，`mel[t * 128 + m]` 是第 `t` 帧第 `m` 个频带的值。输入为有限、连续的 `float32` 自然对数 Mel。参考上游前端的计算参数如下。

| 步骤 | 参数 |
| --- | --- |
| 音频 | 16 kHz 单声道，帧移 160 个样本（10 ms） |
| STFT | 1024 点 FFT，1024 点周期 Hann 窗，中心对齐，反射填充 |
| 幅度谱 | `sqrt(real² + imag² + 1e-6)` |
| Mel 滤组 | 20–8000 Hz，128 个频带，Slaney 频率标度和归一化 |
| 取对数 | `ln(max(mel, 1e-5))` |

库的输入从 Mel 开始。重采样、特征提取和依赖波形的周期修正由上层处理。上游 `MelFrontend` 输出为 `[1,128,T]` 时，可用以下代码生成 [CLI](../examples/cli.cpp) 可读的文件。

```python
frames = mel[0].transpose(0, 1).detach().cpu().float().contiguous()
frames.numpy().astype("<f4").tofile("mel.f32")
```

调用者为 `hz` 和 `confidence` 各分配 `frames` 个 `float`，无需置信度时可将 `confidence` 设为 `NULL`。所有缓冲区必须互不重叠。阈值取值为 `[0, 1]`，默认 `0.06`。当置信度小于或等于阈值时，`hz` 为零，置信度保留原值。自定义解码可调用 `astraf0_logits`，其输出缓冲区需要 `frames × ASTRAF0_PITCH_BINS` 个 `float`，按帧存储 360 维 sigmoid 之前的值。

## 模型与线程生命周期

- `astraf0_load` 按文件路径读取模型。相对路径从进程工作目录解析，部署时建议从应用资源目录构造绝对路径。嵌入资源可传给 `astraf0_load_memory`，调用返回后即可释放原始字节。模型必须保持本项目导出时的序列化格式和校验值。
- 在初始化阶段加载模型并设置线程数，重复使用句柄可复用工作区和线程池。`astraf0_set_threads` 接受 1–24 个线程，包含调用线程，默认 1。设置失败时保留原配置。`astraf0_backend()` 返回当前 CPU 内核名称。
- 每个句柄一次只能进行一个操作。并发任务应各自创建句柄，并按总 CPU 预算配置线程数。
- 直接传入完整序列可避免手动分段造成的边界误差。当前源码每块最多处理 4800 帧，两侧各保留最多 296 帧上下文。工作区按输入长度和线程配置分配，后续调用会复用已分配的空间。新句柄处理 1600 帧时工作区最多约 4.23 MiB，长序列上限约 13.12 MiB，不含权重、线程栈和调用者提供的缓冲区。
- 每次调用后检查 `astraf0_status`。`ASTRAF0_IO_ERROR` 表示文件访问失败，`ASTRAF0_INVALID_MODEL` 表示模型损坏或不兼容，`ASTRAF0_INVALID_ARGUMENT` 时应检查指针、帧数、数值和参数范围。用 `astraf0_status_string` 获取错误说明。只在成功时读取输出，所有调用结束后执行 `astraf0_free`，传入 `NULL` 也安全。
