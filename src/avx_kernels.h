#pragma once

// Compiled in separate translation units for AVX and AVX2 + FMA.
#include "kernels.h"

#include <algorithm>
#include <immintrin.h>
#include <cmath>
#include <limits>

namespace af0 {
namespace {

inline __m256 madd(__m256 x, __m256 y, __m256 z) {
#ifdef ASTRAF0_USE_FMA
    return _mm256_fmadd_ps(x, y, z);
#else
    return _mm256_add_ps(_mm256_mul_ps(x, y), z);
#endif
}

inline __m256 nmadd(__m256 x, __m256 y, __m256 z) {
#ifdef ASTRAF0_USE_FMA
    return _mm256_fnmadd_ps(x, y, z);
#else
    return _mm256_sub_ps(z, _mm256_mul_ps(x, y));
#endif
}

// exp(-x) = 2^k exp(r), |r| <= ln(2)/2. The split ln(2) keeps the
// small remainder accurate. Saturate outside the useful range of SiLU.
inline __m256 silu(__m256 x) {
    const __m256 a = _mm256_max_ps(_mm256_set1_ps(-87.f),
        _mm256_min_ps(_mm256_set1_ps(87.f), _mm256_sub_ps(_mm256_setzero_ps(), x)));
    const __m256 k = _mm256_round_ps(_mm256_mul_ps(a, _mm256_set1_ps(1.44269504089f)),
                                     _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = nmadd(k, _mm256_set1_ps(0.693145751953125f), a);
    r = nmadd(k, _mm256_set1_ps(1.42860682031e-6f), r);
    __m256 p = _mm256_set1_ps(1.f / 5040.f);
    p = madd(r, p, _mm256_set1_ps(1.f / 720.f));
    p = madd(r, p, _mm256_set1_ps(1.f / 120.f));
    p = madd(r, p, _mm256_set1_ps(1.f / 24.f));
    p = madd(r, p, _mm256_set1_ps(1.f / 6.f));
    p = madd(r, p, _mm256_set1_ps(0.5f));
    const __m256 one = _mm256_set1_ps(1.f);
    p = madd(r, p, one);
    p = madd(r, p, one);
#ifdef ASTRAF0_USE_FMA
    const __m256 two_k = _mm256_castsi256_ps(_mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127)), 23));
#else
    // AVX has 256-bit float arithmetic but only 128-bit integer shifts.
    const __m256i exponent = _mm256_cvttps_epi32(_mm256_add_ps(k, _mm256_set1_ps(127.f)));
    const __m128i lo = _mm_slli_epi32(_mm256_castsi256_si128(exponent), 23);
    const __m128i hi = _mm_slli_epi32(_mm256_extractf128_si256(exponent, 1), 23);
    const __m256 two_k = _mm256_castsi256_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
#endif
    return _mm256_div_ps(x, madd(p, two_k, one));
}

// Sum in double precision with independent accumulators. Keep the squares
// in float to match the portable normalization kernels.
template<bool Square, bool Center = false>
inline float average(const float *x, __m256 mean) {
    __m256d sum[4] = {};
    for (int i = 0; i < dim; i += 16) {
        for (int j = 0; j < 2; ++j) {
            __m256 v = _mm256_loadu_ps(x + i + 8 * j);
            if constexpr (Center) v = _mm256_sub_ps(v, mean);
            if constexpr (Square) v = _mm256_mul_ps(v, v);
            sum[2 * j] = _mm256_add_pd(sum[2 * j], _mm256_cvtps_pd(_mm256_castps256_ps128(v)));
            sum[2 * j + 1] = _mm256_add_pd(sum[2 * j + 1], _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1)));
        }
    }
    const __m256d s = _mm256_add_pd(_mm256_add_pd(sum[0], sum[1]), _mm256_add_pd(sum[2], sum[3]));
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    return float((_mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair))) / dim);
}

void layer_norm(const Norm &norm, float *x, int n) {
    for (int t = 0; t < n; ++t, x += dim) {
        const __m256 mean = _mm256_set1_ps(average<false>(x, _mm256_setzero_ps()));
        const __m256 scale = _mm256_set1_ps(1.f / std::sqrt(average<true, true>(x, mean) + 1e-5f));
        for (int i = 0; i < dim; i += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), mean), scale);
            const __m256 y = _mm256_mul_ps(v, _mm256_loadu_ps(norm.gain.data() + i));
            _mm256_storeu_ps(x + i, _mm256_add_ps(y, _mm256_loadu_ps(norm.bias.data() + i)));
        }
    }
}

void rms_norm(const Floats &gain, const float *x, float *out, int n) {
    for (int t = 0; t < n; ++t, x += dim, out += dim) {
        const float sq = average<true>(x, _mm256_setzero_ps());
        const __m256 scale = _mm256_set1_ps(1.f / std::sqrt(sq + std::numeric_limits<float>::epsilon()));
        for (int i = 0; i < dim; i += 8) {
            const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(x + i), scale);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(v, _mm256_loadu_ps(gain.data() + i)));
        }
    }
}

int peak_bin(const float *row) {
    // Reduce first, then find the first matching bin, including ties.
    static_assert(ASTRAF0_PITCH_BINS % 24 == 0);
    __m256 a = _mm256_loadu_ps(row), b = _mm256_loadu_ps(row + 8), c = _mm256_loadu_ps(row + 16);
    for (int i = 24; i < ASTRAF0_PITCH_BINS; i += 24) {
        a = _mm256_max_ps(a, _mm256_loadu_ps(row + i));
        b = _mm256_max_ps(b, _mm256_loadu_ps(row + i + 8));
        c = _mm256_max_ps(c, _mm256_loadu_ps(row + i + 16));
    }
    a = _mm256_max_ps(a, _mm256_max_ps(b, c));
    a = _mm256_max_ps(a, _mm256_permute2f128_ps(a, a, 1));
    a = _mm256_max_ps(a, _mm256_permute_ps(a, 0x4e));
    a = _mm256_max_ps(a, _mm256_permute_ps(a, 0xb1));
    for (int i = 0; i < ASTRAF0_PITCH_BINS; i += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(row + i), a, _CMP_EQ_OQ));
        if (mask) {
            int j = 0;
            while (!(mask & (1 << j))) ++j;
            return i + j;
        }
    }
    return 0;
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
        auto edge = [&](int f, float *dst) {
            __m256 acc = bias;
            for (int u = std::max(-1, -t); u <= std::min(1, n - 1 - t); ++u) {
                const float *x = mel + (t + u) * ASTRAF0_MEL_BINS + f;
                const float *w = conv.weights.data() + (u + 1) * 40;
                for (int v = std::max(-2, -f); v <= std::min(2, 127 - f); ++v)
                    acc = madd(_mm256_broadcast_ss(x + v),
                               _mm256_loadu_ps(w + (v + 2) * 8), acc);
            }
            _mm256_storeu_ps(dst, silu(acc));
        };
        edge(0, out);
        // The 62 interior positions need no frequency padding. Keep several
        // independent accumulation chains in flight and share each filter coefficient.
        for (int f = 2; f <= 120; f += 12) {
            __m256 acc[6] = {bias, bias, bias, bias, bias, bias};
            for (int u = std::max(-1, -t); u <= std::min(1, n - 1 - t); ++u) {
                const float *x = mel + (t + u) * ASTRAF0_MEL_BINS + f - 2;
                const float *w = conv.weights.data() + (u + 1) * 40;
                for (int v = 0; v < 5; ++v) {
                    const __m256 weight = _mm256_loadu_ps(w + v * 8);
                    for (int j = 0; j < 6; ++j)
                        acc[j] = madd(_mm256_broadcast_ss(x + 2 * j + v), weight, acc[j]);
                }
            }
            for (int j = 0; j < 6; ++j)
                _mm256_storeu_ps(out + f * 4 + j * 8, silu(acc[j]));
        }
        for (int f = 122; f < ASTRAF0_MEL_BINS; f += 2) edge(f, out + f * 4);
        out += stem_width;
    }
}

void depthwise(const Conv &conv, const float *x, float *out, int n, int begin, int end) {
    int t = begin;
    for (; t < end; ++t, out += dim) {
        if (t >= radius && t + 4 + radius < n && t + 4 < end) {
            // Five consecutive frames reuse the same two filter vectors.
            for (int i = 0; i < dim; i += 16) {
                __m256 lo[5], hi[5];
                for (int j = 0; j < 5; ++j) {
                    lo[j] = _mm256_loadu_ps(conv.bias.data() + i);
                    hi[j] = _mm256_loadu_ps(conv.bias.data() + i + 8);
                }
                for (int k = -radius; k <= radius; ++k) {
                    const float *w = conv.weights.data() + (k + radius) * dim + i;
                    const float *p = x + (t + k) * dim + i;
                    const __m256 a = _mm256_loadu_ps(w), b = _mm256_loadu_ps(w + 8);
                    for (int j = 0; j < 5; ++j) {
                        lo[j] = madd(_mm256_loadu_ps(p + j * dim), a, lo[j]);
                        hi[j] = madd(_mm256_loadu_ps(p + j * dim + 8), b, hi[j]);
                    }
                }
                for (int j = 0; j < 5; ++j) {
                    _mm256_storeu_ps(out + j * dim + i, lo[j]);
                    _mm256_storeu_ps(out + j * dim + i + 8, hi[j]);
                }
            }
            t += 4;
            out += 4 * dim;
            continue;
        }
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
                    acc[j] = madd(_mm256_loadu_ps(w + j * 8),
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
#ifdef ASTRAF0_USE_FMA
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
#else
    const __m128i words = _mm_unpacklo_epi8(bytes, bytes);
    const __m128i lo = _mm_srai_epi32(_mm_unpacklo_epi16(words, words), 24);
    const __m128i hi = _mm_srai_epi32(_mm_unpackhi_epi16(words, words), 24);
    return _mm256_cvtepi32_ps(_mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1));
#endif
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
            lo[r] = madd(v, a, lo[r]);
            hi[r] = madd(v, b, hi[r]);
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
    alignas(64) float panel[dim * tile];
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
            // Small sequences and the last strip rarely fill a six-row tile.
            if (t + 3 <= end) {
                multiply<3>(d, w, x + t * d.inputs, out + t * d.outputs + j, j, residual);
                t += 3;
            }
            if (t + 2 == end)
                multiply<2>(d, w, x + t * d.inputs, out + t * d.outputs + j, j, residual);
            else if (t < end)
                multiply<1>(d, w, x + t * d.inputs, out + t * d.outputs + j, j, residual);
        }
    }
}

} // namespace
} // namespace af0
