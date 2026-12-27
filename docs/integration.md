# Integrating libastraf0

[简体中文](integration.zh-CN.md) · [Build guide](build.md) · [CLI quick start](../README.md#quick-start)

Link libastraf0 and supply one compatible ONNX model at runtime. The [C ABI](../include/astraf0.h) works from C, C++ and languages with a foreign function interface.

## Link with CMake

Create `CMakeLists.txt` and [main.c](#minimal-c-program) in a `pitch-app/` directory. Both approaches below use `astraf0::astraf0`. Enable C++ in CMake so it can link the C++ runtime when consuming the static library from C.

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

### Build from source

Run these commands in `pitch-app/`, or point `ASTRAF0_SOURCE_DIR` to an existing checkout. This example links libastraf0 statically. In a larger project, use a dedicated subdirectory to scope the build options.

```sh
git clone --depth 1 https://github.com/KakaruHayate/libastraf0.git vendor/libastraf0
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DASTRAF0_SOURCE_DIR=vendor/libastraf0
cmake --build build --config Release --parallel
```

Copy a model from `vendor/libastraf0/models/` into the application’s resources. The application handles model installation when using `EXCLUDE_FROM_ALL`.

### Use an installed library

[Install libastraf0](build.md#install-the-library) first. In `pitch-app/`, replace `/path/to/prefix` with the absolute installation prefix, such as `C:/libs/astraf0`. Use a fresh build directory when switching between the two approaches.

```sh
cmake -S . -B build-installed -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/path/to/prefix
cmake --build build-installed --config Release --parallel
```

Find the models and their license in `share/astraf0/models/` under the prefix. For a shared build on Windows, place `bin/astraf0.dll` next to the application. On Linux and macOS, ensure the loader can find `libastraf0.so` or `libastraf0.dylib`. With MSVC, match the runtime settings of the static library and the application. Use defaults for both or set `-DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreaded` for both Release builds.

## Minimal C program

Save this as `main.c`. It creates 97 synthetic Mel frames and prints the pitch and confidence of the center frame. Replace the test pattern with your own features for production use.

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

For the source build run `./build/pitch vendor/libastraf0/models/astraf0.onnx` from the application directory. Visual Studio places the executable at `.\build\Release\pitch.exe`. For an installed library, use the executable under `build-installed` and the installed model path. The expected FP32 output is approximately `223.843 Hz, confidence 0.8606`.

## Input and output

Pass one nonempty sequence of finite, contiguous float32 values to `astraf0_predict`. Each value `mel[t * 128 + m]` is the natural-log Mel energy at frame `t` and band `m`. Use the upstream feature settings below.

| Step | Settings |
| --- | --- |
| Audio | 16 kHz mono, 160 samples per hop (10 ms) |
| STFT | 1,024-point FFT and periodic Hann window, centered frames, reflection padding |
| Magnitude | `sqrt(real² + imag² + 1e-6)` |
| Mel filters | 128 bands from 20 to 8,000 Hz, Slaney scale and normalization |
| Compression | `ln(max(mel, 1e-5))` |

Handle resampling, feature extraction and any waveform-based period refinement in the application. To convert an upstream `MelFrontend` tensor of shape `[1,128,T]` to a [CLI](../examples/cli.cpp) input file, use the following code.

```python
frames = mel[0].transpose(0, 1).detach().cpu().float().contiguous()
frames.numpy().astype("<f4").tofile("mel.f32")
```

Provide separate buffers of `frames` floats for `hz` and `confidence`. You can pass `NULL` for `confidence`. All buffers must be disjoint. Thresholds range from 0 to 1 and default to 0.06. At or below the threshold the returned frequency is zero and the original confidence is preserved. For a custom decoder, `astraf0_logits` writes `frames × ASTRAF0_PITCH_BINS` floats, one row of 360 pre-sigmoid values per frame.

## Model and thread lifetime

- `astraf0_load` resolves relative paths from the working directory. Prefer an absolute path to an application resource. For embedded models, call `astraf0_load_memory` and release the source bytes after the call returns. Preserve the original serialized ONNX file and checksum.
- Load once, set the thread count and reuse the handle to retain its workspace and workers. `astraf0_set_threads` accepts 1–24 threads including the caller and defaults to one. A failed change preserves the old setting. `astraf0_backend()` reports the selected CPU kernels.
- Use only one operation per handle at a time. Use separate handles for concurrent calls and divide the CPU budget among them.
- Pass the full sequence to preserve context. This source version processes up to 4,800 frames per block, with up to 296 extra frames on each side. The workspace grows with the input and thread configuration and stays allocated for reuse. A fresh handle needs at most 4.23 MiB for 1,600 frames and about 13.12 MiB for long sequences, excluding weights, thread stacks and caller buffers.
- Check `astraf0_status` after every call. `ASTRAF0_IO_ERROR` indicates a file access error, `ASTRAF0_INVALID_MODEL` a damaged or incompatible model, and `ASTRAF0_INVALID_ARGUMENT` an invalid pointer, length, value or setting. Use `astraf0_status_string` for a description. Read output only on success and call `astraf0_free` when finished. Freeing `NULL` is safe.
