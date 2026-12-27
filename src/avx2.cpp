#include "kernels.h"

#include <algorithm>
#include <immintrin.h>

namespace af0 {
namespace {

// exp(-x) = 2^k exp(r), |r| <= ln(2)/2. The split ln(2) keeps the
// small remainder accurate. Saturate outside the useful range of SiLU.
inline __m256 silu(__m256 x) {
    const __m256 a = _mm256_max_ps(_mm256_set1_ps(-87.f),
        _mm256_min_ps(_mm256_set1_ps(87.f), _mm256_sub_ps(_mm256_setzero_ps(), x)));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(1.44269504089f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), a);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860682031e-6f), r);
    __m256 p = _mm256_set1_ps(1.f / 5040.f);
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f / 720.f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f / 120.f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f / 24.f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(1.f / 6.f));
    p = _mm256_fmadd_ps(r, p, _mm256_set1_ps(0.5f));
    const __m256 one = _mm256_set1_ps(1.f);
    p = _mm256_fmadd_ps(r, p, one);
    p = _mm256_fmadd_ps(r, p, one);
    const __m256 two_k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127)), 23));
    return _mm256_div_ps(x, _mm256_fmadd_ps(p, two_k, one));
}

void swiglu(const float *x, float *out, int n) {
    for (int t = 0; t < n; ++t, x += 2 * dim, out += dim) {
        for (int i = 0; i < dim; i += 8) {
            const __m256 gate = silu(_mm256_loadu_ps(x + dim + i));
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), gate));
        }
    }
}

void stem(const Conv &conv, const float *mel, float *out, int n, int begin, int end) {
    const __m256 bias = _mm256_loadu_ps(conv.bias.data());
    for (int t = begin; t < end; ++t) {
        for (int f = 0; f < ASTRAF0_MEL_BINS; f += 2, out += 8) {
            __m256 acc = bias;
            for (int u = std::max(-1, -t); u <= std::min(1, n - 1 - t); ++u) {
                const float *x = mel + (t + u) * ASTRAF0_MEL_BINS + f;
                const float *w = conv.weights.data() + (u + 1) * 40;
                for (int v = std::max(-2, -f); v <= std::min(2, 127 - f); ++v)
                    acc = _mm256_fmadd_ps(_mm256_broadcast_ss(x + v),
                                          _mm256_loadu_ps(w + (v + 2) * 8), acc);
            }
            _mm256_storeu_ps(out, silu(acc));
        }
    }
}

void depthwise(const Conv &conv, const float *x, float *out, int n, int begin, int end) {
    for (int t = begin; t < end; ++t, out += dim) {
        const int first = std::max(-radius, -t);
        const int last = std::min(radius, n - 1 - t);
        for (int i = 0; i < dim; i += 40) {
            __m256 acc[5];
            for (int j = 0; j < 5; ++j)
                acc[j] = _mm256_loadu_ps(conv.bias.data() + i + j * 8);
            for (int k = first; k <= last; ++k) {
                const float *w = &conv.weights[(k + radius) * dim + i];
                const float *row = x + (t + k) * dim + i;
                for (int j = 0; j < 5; ++j)
                    acc[j] = _mm256_fmadd_ps(_mm256_loadu_ps(w + j * 8),
                                             _mm256_loadu_ps(row + j * 8), acc[j]);
            }
            for (int j = 0; j < 5; ++j)
                _mm256_storeu_ps(out + i + j * 8, acc[j]);
        }
    }
}

inline __m256 load8(const float *p) {
    return _mm256_loadu_ps(p);
}

inline __m256 load8(const int8_t *p) {
    const __m128i bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p));
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
}

// Reuse each tile of weights across six frames.
template<int Rows>
inline void multiply(const Dense &d, const float *w, const float *x,
                     float *out, int j, bool residual) {
    __m256 lo[Rows] = {}, hi[Rows] = {};
    const int stride = d.inputs;
    for (int k = 0; k < stride; ++k, w += tile) {
        const __m256 a = load8(w);
        const __m256 b = load8(w + 8);
        for (int r = 0; r < Rows; ++r) {
            const __m256 v = _mm256_broadcast_ss(x + r * stride + k);
            lo[r] = _mm256_fmadd_ps(v, a, lo[r]);
            hi[r] = _mm256_fmadd_ps(v, b, hi[r]);
        }
    }
    const __m256 bias0 = load8(&d.bias[j]);
    const __m256 bias1 = load8(&d.bias[j + 8]);
    for (int r = 0; r < Rows; ++r) {
        float *dst = out + r * d.outputs;
        lo[r] = _mm256_add_ps(lo[r], bias0);
        hi[r] = _mm256_add_ps(hi[r], bias1);
        if (residual) {
            lo[r] = _mm256_add_ps(lo[r], load8(dst));
            hi[r] = _mm256_add_ps(hi[r], load8(dst + 8));
        }
        _mm256_storeu_ps(dst, lo[r]);
        _mm256_storeu_ps(dst + 8, hi[r]);
    }
}

void dense(const Dense &d, const float *x, float *out, int n, bool residual) {
    // Only FFN matrices (160 inputs) are quantized. Expand one 10 KiB
    // panel at a time and reuse it from L1 for up to 120 frames.
    float panel[dim * tile];
    for (int start = 0; start < n; start += 120) {
        const int end = std::min(start + 120, n);
        for (int j = 0; j < d.outputs; j += tile) {
            const float *w;
            if (d.quantized.empty()) {
                w = d.weights.data() + j * d.inputs;
            } else {
                const int8_t *q = d.quantized.data() + j * dim;
                const __m256 s0 = load8(&d.scales[j]);
                const __m256 s1 = load8(&d.scales[j + 8]);
                for (int k = 0; k < dim * tile; k += tile) {
                    _mm256_storeu_ps(panel + k, _mm256_mul_ps(s0, load8(q + k)));
                    _mm256_storeu_ps(panel + k + 8, _mm256_mul_ps(s1, load8(q + k + 8)));
                }
                w = panel;
            }
            int t = start;
            for (; t + 6 <= end; t += 6)
                multiply<6>(d, w, x + t * d.inputs, out + t * d.outputs + j, j, residual);
            for (; t < end; ++t)
                multiply<1>(d, w, x + t * d.inputs, out + t * d.outputs + j, j, residual);
        }
    }
}

} // namespace

const Kernels &avx2_kernels() {
    static const Kernels impl{"avx2+fma", dense, stem, depthwise, swiglu};
    return impl;
}
} // namespace af0
