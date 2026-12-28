#pragma once

#include <cstdint>

// Only use instructions in the target's baseline ISA. In particular, x86-64
// builds of this file must work before any optional CPU feature is detected.
#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
#include <arm_neon.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

namespace af0::baseline {

#if (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
using Vec = float32x4_t;
constexpr const char *name = "neon";
constexpr int block_rows = 6;
inline Vec load(const float *p) { return vld1q_f32(p); }
inline void store(float *p, Vec x) { vst1q_f32(p, x); }
inline Vec broadcast(float x) { return vdupq_n_f32(x); }
inline Vec add(Vec a, Vec b) { return vaddq_f32(a, b); }
inline Vec madd(Vec acc, Vec x, Vec w) { return vfmaq_f32(acc, x, w); }

inline void expand(float *out, const int8_t *q, const float *scale) {
    const int8x16_t bytes = vld1q_s8(q);
    for (int j = 0; j < 2; ++j) {
        const int16x8_t words = vmovl_s8(j ? vget_high_s8(bytes) : vget_low_s8(bytes));
        const Vec lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(words)));
        const Vec hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(words)));
        store(out + 8 * j, vmulq_f32(lo, load(scale + 8 * j)));
        store(out + 8 * j + 4, vmulq_f32(hi, load(scale + 8 * j + 4)));
    }
}

#elif defined(__x86_64__) || defined(_M_X64)
using Vec = __m128;
constexpr const char *name = "sse2";
constexpr int block_rows = 2;
inline Vec load(const float *p) { return _mm_loadu_ps(p); }
inline void store(float *p, Vec x) { _mm_storeu_ps(p, x); }
inline Vec broadcast(float x) { return _mm_set1_ps(x); }
inline Vec add(Vec a, Vec b) { return _mm_add_ps(a, b); }
inline Vec madd(Vec acc, Vec x, Vec w) { return add(acc, _mm_mul_ps(x, w)); }

inline void expand(float *out, const int8_t *q, const float *scale) {
    // Duplicate each byte into the high byte of a dword, then sign-extend.
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i *>(q));
    for (int j = 0; j < 2; ++j) {
        const __m128i w = j ? _mm_unpackhi_epi8(bytes, bytes) : _mm_unpacklo_epi8(bytes, bytes);
        const Vec lo = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(w, w), 24));
        const Vec hi = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(w, w), 24));
        store(out + 8 * j, _mm_mul_ps(lo, load(scale + 8 * j)));
        store(out + 8 * j + 4, _mm_mul_ps(hi, load(scale + 8 * j + 4)));
    }
}

#else
using Vec = float;
constexpr const char *name = "portable";
constexpr int block_rows = 2;
inline Vec load(const float *p) { return *p; }
inline void store(float *p, Vec x) { *p = x; }
inline Vec broadcast(float x) { return x; }
inline Vec add(Vec a, Vec b) { return a + b; }
inline Vec madd(Vec acc, Vec x, Vec w) { return acc + x * w; }

inline void expand(float *out, const int8_t *q, const float *scale) {
    for (int j = 0; j < 16; ++j) out[j] = float(q[j]) * scale[j];
}
#endif

constexpr int lanes = sizeof(Vec) / sizeof(float);
} // namespace af0::baseline
