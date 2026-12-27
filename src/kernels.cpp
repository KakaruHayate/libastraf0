#include "kernels.h"

#include <algorithm>
#include <cmath>
#include <limits>

#if defined(ASTRAF0_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace af0 {
namespace {

void layer_norm(const Norm &norm, float *x, int n) {
    for (int t = 0; t < n; ++t, x += dim) {
        double sum = 0.;
        for (int i = 0; i < dim; ++i) sum += x[i];
        const float mean = float(sum / dim);
        double sq = 0.;
        for (int i = 0; i < dim; ++i) {
            const float v = x[i] - mean;
            sq += v * v;
        }
        const float scale = 1.f / std::sqrt(float(sq / dim) + 1e-5f);
        for (int i = 0; i < dim; ++i)
            x[i] = (x[i] - mean) * scale * norm.gain[i] + norm.bias[i];
    }
}

void rms_norm(const Floats &gain, const float *x, float *out, int n) {
    for (int t = 0; t < n; ++t, x += dim, out += dim) {
        double sq = 0.;
        for (int i = 0; i < dim; ++i) sq += x[i] * x[i];
        const float scale = 1.f / std::sqrt(float(sq / dim) + std::numeric_limits<float>::epsilon());
        for (int i = 0; i < dim; ++i)
            out[i] = x[i] * scale * gain[i];
    }
}

int peak_bin(const float *row) {
    return int(std::max_element(row, row + ASTRAF0_PITCH_BINS) - row);
}

inline float silu(float x) {
    return x / (1.f + std::exp(-x));
}

void stem(const Conv &conv, const float *mel, float *out, int n, int begin, int end) {
    for (int t = begin; t < end; ++t) {
        for (int f = 0; f < ASTRAF0_MEL_BINS; f += 2) {
            float acc[8];
            std::copy_n(conv.bias.data(), 8, acc);
            for (int u = std::max(-1, -t); u <= std::min(1, n - 1 - t); ++u) {
                for (int v = std::max(-2, -f); v <= std::min(2, 127 - f); ++v) {
                    const float x = mel[(t + u) * ASTRAF0_MEL_BINS + f + v];
                    const float *w = &conv.weights[((u + 1) * 5 + v + 2) * 8];
                    for (int c = 0; c < 8; ++c)
                        acc[c] += x * w[c];
                }
            }
            for (float a : acc)
                *out++ = silu(a);
        }
    }
}

void dense(const Dense &d, const float *x, float *out, int n, bool residual) {
    float panel[dim * tile];
    for (int j = 0; j < d.outputs; j += tile) {
        const float *w;
        if (d.quantized.empty()) {
            w = d.weights.data() + j * d.inputs;
        } else {
            const int8_t *q = d.quantized.data() + j * dim;
            for (int k = 0; k < dim * tile; k += tile)
                for (int i = 0; i < tile; ++i)
                    panel[k + i] = float(q[k + i]) * d.scales[j + i];
            w = panel;
        }
        for (int t = 0; t < n; ++t) {
            float acc[tile] = {};
            for (int k = 0; k < d.inputs; ++k) {
                const float a = x[t * d.inputs + k];
                for (int i = 0; i < tile; ++i)
                    acc[i] += a * w[k * tile + i];
            }
            for (int i = 0; i < tile; ++i) {
                float &y = out[t * d.outputs + j + i];
                y = (acc[i] + d.bias[j + i]) + (residual ? y : 0.f);
            }
        }
    }
}

void depthwise(const Conv &conv, const float *x, float *out, int n, int begin, int end) {
    for (int t = begin; t < end; ++t) {
        std::copy_n(conv.bias.data(), dim, out);
        for (int k = std::max(-radius, -t); k <= std::min(radius, n - 1 - t); ++k) {
            const float *w = &conv.weights[(k + radius) * dim];
            const float *row = x + (t + k) * dim;
            for (int i = 0; i < dim; ++i)
                out[i] += w[i] * row[i];
        }
        out += dim;
    }
}

void swiglu(const float *x, float *out, int n) {
    for (int t = 0; t < n; ++t, x += 2 * dim, out += dim)
        for (int i = 0; i < dim; ++i)
            out[i] = x[i] * silu(x[dim + i]);
}

#ifdef ASTRAF0_AVX2
bool has_avx2_fma() {
#ifdef _MSC_VER
    int info[4];
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuid(info, 1);
    // FMA, OSXSAVE, AVX and OS support for XMM/YMM state.
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

} // namespace

const Kernels &kernels() {
#ifdef ASTRAF0_AVX2
    static const bool use_avx2 = has_avx2_fma();
    if (use_avx2) return avx2_kernels();
#endif
    static const Kernels portable{"portable", dense, stem, depthwise, swiglu,
                                  layer_norm, rms_norm, peak_bin};
    return portable;
}
} // namespace af0
