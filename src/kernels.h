#pragma once

#include "astraf0.h"

#include <cstdint>
#include <vector>

namespace af0 {
constexpr int dim = 160;
constexpr int stem_width = 512;
constexpr int radius = 15;
constexpr int tile = 16;
constexpr int head_width = (ASTRAF0_PITCH_BINS + tile - 1) / tile * tile;

using Floats = std::vector<float>;

struct Norm {
    Floats gain, bias;
};

struct Dense {
    int inputs, outputs;
    Floats bias, weights, scales;
    std::vector<int8_t> quantized;
};

struct Conv {
    Floats weights, bias;
};

// All feature buffers use contiguous [time, channels] layout.
struct Kernels {
    const char *name;
    void (*dense)(const Dense &, const float *, float *, int frames, bool residual);
    // Read the full source (including neighbours), write [first,end) to out.
    void (*stem)(const Conv &, const float *, float *, int frames, int first, int end);
    void (*depthwise)(const Conv &, const float *, float *, int frames, int first, int end);
    void (*swiglu)(const float *, float *, int frames);
    void (*layer_norm)(const Norm &, float *, int frames);
    void (*rms_norm)(const Floats &, const float *, float *, int frames);
    int (*peak_bin)(const float *);
};

const Kernels &kernels();
#ifdef ASTRAF0_AVX
const Kernels &avx_kernels();
#endif
#ifdef ASTRAF0_AVX2
const Kernels &avx2_kernels();
#endif
} // namespace af0
