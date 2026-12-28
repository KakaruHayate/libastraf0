// SPDX-License-Identifier: MPL-2.0
// Benchmark frontend adapted from KakaruHayate/game.cpp, src/mel.cpp (df49c58).
// AstraF0 uses centered frames, a different hop and a stabilized magnitude.
#include "pocketfft_hdronly.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <vector>

namespace {
constexpr int fft = 1024, hop = 160, bins = fft / 2 + 1, mels = 128;
constexpr int block = 32;
using Complex = std::complex<float>;

// Each triangular filter only touches a contiguous range of FFT bins.
struct Filter {
    int first = 0;
    std::vector<float> weights;
};

struct Frontend {
    std::array<float, fft> window;
    std::array<Filter, mels> filters;

    Frontend() {
        constexpr float tau = 6.2831853071795864769f;
        for (int i = 0; i < fft; ++i)
            window[i] = 0.5f - 0.5f * std::cos(tau * i / fft);

        // Slaney scale and area normalization, 20 to 8000 Hz at 16 kHz.
        constexpr float linear = 200.f / 3.f;
        const float step = std::log(6.4f) / 27.f;
        const float lo = 20.f / linear, hi = 15.f + std::log(8.f) / step;
        std::array<float, mels + 2> hz;
        for (int i = 0; i < mels + 2; ++i) {
            float m = lo + (hi - lo) * i / (mels + 1);
            hz[i] = m < 15.f ? linear * m : 1000.f * std::exp(step * (m - 15.f));
        }
        for (int m = 0; m < mels; ++m) {
            float l = hz[m], c = hz[m + 1], r = hz[m + 2];
            auto &band = filters[m];
            for (int k = 0; k < bins; ++k) {
                float f = k * (16000.f / fft);
                if (f <= l || f >= r) continue;
                if (band.weights.empty()) band.first = k;
                float w = std::min((f - l) / (c - l), (r - f) / (r - c));
                band.weights.push_back(w * (2.f / (r - l)));
            }
        }
    }

    void run(const float *audio, int n, float *out) const {
        // torch.stft(center=True, pad_mode="reflect") excludes the edge sample.
        std::vector<float> padded(n + fft);
        std::copy_n(audio, n, padded.data() + fft / 2);
        for (int i = 0; i < fft / 2; ++i) {
            padded[i] = audio[fft / 2 - i];
            padded[fft / 2 + n + i] = audio[n - 2 - i];
        }

        const int frames = n / hop + 1;
        std::vector<float> input(block * fft);
        std::vector<Complex> spec(block * bins);
        const pocketfft::stride_t si{sizeof(float), fft * sizeof(float)};
        const pocketfft::stride_t so{sizeof(Complex), bins * sizeof(Complex)};
        for (int t = 0; t < frames; t += block) {
            const int count = std::min(frames - t, block);
            for (int j = 0; j < count; ++j)
                for (int k = 0; k < fft; ++k)
                    input[j * fft + k] = padded[(t + j) * hop + k] * window[k];
            pocketfft::r2c({fft, static_cast<size_t>(count)}, si, so, 0,
                           pocketfft::FORWARD, input.data(), spec.data(), 1.f, 1);
            for (int j = 0; j < count; ++j) {
                float mag[bins];
                for (int k = 0; k < bins; ++k) {
                    const auto z = spec[j * bins + k];
                    mag[k] = std::sqrt(z.real() * z.real() + z.imag() * z.imag() + 1e-6f);
                }
                for (const auto &band : filters) {
                    float sum = 0.f;
                    int index = band.first;
                    for (float w : band.weights) sum += w * mag[index++];
                    *out++ = std::log(std::max(1e-5f, sum));
                }
            }
        }
    }
};
} // namespace

// Private adapter for the benchmark. The caller supplies [n / 160 + 1, 128].
extern "C" int bench_mel(const float *audio, int n, float *out) noexcept {
    if (!audio || !out || n <= fft / 2 || n > 16000 * 16) return 1;
    try {
        static const Frontend frontend;
        frontend.run(audio, n, out);
        return 0;
    } catch (...) {
        return 2;
    }
}
