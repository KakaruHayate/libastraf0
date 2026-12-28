#include "kernels.h"
#include "baseline.h"

#include <algorithm>
#include <cmath>
#include <limits>

#if (defined(ASTRAF0_AVX) || defined(ASTRAF0_AVX2)) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace af0 {
namespace {
using namespace baseline;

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
            Vec acc[8 / lanes];
            for (int c = 0; c < 8; c += lanes)
                acc[c / lanes] = load(conv.bias.data() + c);
            for (int u = std::max(-1, -t); u <= std::min(1, n - 1 - t); ++u) {
                for (int v = std::max(-2, -f); v <= std::min(2, 127 - f); ++v) {
                    const Vec x = broadcast(mel[(t + u) * ASTRAF0_MEL_BINS + f + v]);
                    const float *w = &conv.weights[((u + 1) * 5 + v + 2) * 8];
                    for (int c = 0; c < 8; c += lanes)
                        acc[c / lanes] = madd(acc[c / lanes], x, load(w + c));
                }
            }
            for (int c = 0; c < 8; c += lanes)
                store(out + c, acc[c / lanes]);
            for (int c = 0; c < 8; ++c) out[c] = silu(out[c]);
            out += 8;
        }
    }
}

// Keep four vectors per frame in registers. SSE2 has 16 registers, AArch64
// has 32. Sharing weights preserves the input reduction order for every row.
template<int Rows>
inline void multiply(const Dense &d, const float *w, const float *x, float *out,
                     int j, bool residual) {
    const int stride = d.inputs;
    for (int i = 0; i < tile; i += 4 * lanes) {
        Vec sum0[Rows] = {}, sum1[Rows] = {}, sum2[Rows] = {}, sum3[Rows] = {};
        for (int k = 0; k < stride; ++k) {
            const float *p = w + k * tile + i;
            const Vec w0 = load(p), w1 = load(p + lanes);
            const Vec w2 = load(p + 2 * lanes), w3 = load(p + 3 * lanes);
            for (int r = 0; r < Rows; ++r) {
                const Vec v = broadcast(x[r * stride + k]);
                sum0[r] = madd(sum0[r], v, w0);
                sum1[r] = madd(sum1[r], v, w1);
                sum2[r] = madd(sum2[r], v, w2);
                sum3[r] = madd(sum3[r], v, w3);
            }
        }
        for (int r = 0; r < Rows; ++r) {
            float *dst = out + r * d.outputs + j + i;
            const float *bias = d.bias.data() + j + i;
            auto write = [&](int offset, Vec sum) {
                Vec v = add(sum, load(bias + offset));
                if (residual) v = add(v, load(dst + offset));
                store(dst + offset, v);
            };
            write(0, sum0[r]);
            write(lanes, sum1[r]);
            write(2 * lanes, sum2[r]);
            write(3 * lanes, sum3[r]);
        }
    }
}

void dense(const Dense &d, const float *x, float *out, int n, bool residual) {
    static_assert(tile == 16);
    alignas(64) float panel[dim * tile];
    for (int j = 0; j < d.outputs; j += tile) {
        const float *w;
        if (d.quantized.empty()) {
            w = d.weights.data() + j * d.inputs;
        } else {
            const int8_t *q = d.quantized.data() + j * dim;
            for (int k = 0; k < dim * tile; k += tile)
                expand(panel + k, q + k, d.scales.data() + j);
            w = panel;
        }
        int t = 0;
        for (; t + block_rows <= n; t += block_rows)
            multiply<block_rows>(d, w, x + t * d.inputs, out + t * d.outputs, j, residual);
        for (; t < n; ++t)
            multiply<1>(d, w, x + t * d.inputs, out + t * d.outputs, j, residual);
    }
}

void depthwise(const Conv &conv, const float *x, float *out, int n, int begin, int end) {
    static_assert(dim % (8 * lanes) == 0);
    for (int t = begin; t < end; ++t, out += dim) {
        const int first = std::max(-radius, -t);
        const int last = std::min(radius, n - 1 - t);
        for (int i = 0; i < dim; i += 8 * lanes) {
            Vec acc[8];
            for (int j = 0; j < 8; ++j)
                acc[j] = load(conv.bias.data() + i + j * lanes);
            for (int k = first; k <= last; ++k) {
                const float *w = conv.weights.data() + (k + radius) * dim + i;
                const float *row = x + (t + k) * dim + i;
                for (int j = 0; j < 8; ++j)
                    acc[j] = madd(acc[j], load(row + j * lanes), load(w + j * lanes));
            }
            for (int j = 0; j < 8; ++j)
                store(out + i + j * lanes, acc[j]);
        }
    }
}

void swiglu(const float *x, float *out, int n) {
    for (int t = 0; t < n; ++t, x += 2 * dim, out += dim)
        for (int i = 0; i < dim; ++i)
            out[i] = x[i] * silu(x[dim + i]);
}

const Kernels &select_kernels() {
#if defined(ASTRAF0_AVX) || defined(ASTRAF0_AVX2)
#ifdef _MSC_VER
    int info[4];
#ifdef ASTRAF0_AVX2
    __cpuid(info, 0);
    const int max_leaf = info[0];
#endif
    __cpuid(info, 1);
    // XGETBV is only safe with OSXSAVE. Both AVX paths need XMM and YMM state.
    constexpr int required = (1 << 27) | (1 << 28);
    const bool avx = (info[2] & required) == required && (_xgetbv(0) & 6) == 6;
#ifdef ASTRAF0_AVX2
    if (avx && max_leaf >= 7 && (info[2] & (1 << 12))) {
        __cpuidex(info, 7, 0);
        if (info[1] & (1 << 5)) return avx2_kernels();
    }
#endif
#else
    const bool avx = __builtin_cpu_supports("avx");
#ifdef ASTRAF0_AVX2
    if (avx && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
        return avx2_kernels();
#endif
#endif
#ifdef ASTRAF0_AVX
    if (avx) return avx_kernels();
#endif
#endif
    static const Kernels fallback{baseline::name, dense, stem, depthwise, swiglu,
                                  layer_norm, rms_norm, peak_bin};
    return fallback;
}
} // namespace

const Kernels &kernels() {
    static const Kernels &impl = select_kernels();
    return impl;
}
} // namespace af0
