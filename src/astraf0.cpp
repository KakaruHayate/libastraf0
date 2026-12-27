#include "model.h"
#include "threads.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <memory>

namespace af0 {
namespace {

constexpr int chunk_frames = 1600;
constexpr int context = 296; // 4-frame aligned; covers 4 low-rate and 3 full-rate convolutions.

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

struct Range {
    int first, end;
    int size() const { return end - first; }
    Range grow(int r, int limit) const {
        return {std::max(0, first - r), std::min(limit, end + r)};
    }
};

// Work backwards from the requested frames. Each depthwise convolution
// consumes another 15 frames of context. Its pointwise FFN needs no padding.
template<size_t Layers>
void lynx_stack(Threads &threads, const Kernels &ops, const Block (&blocks)[Layers], float *x,
                float *scratch, int frames, Range target) {
    for (int layer = 0; layer < int(Layers); ++layer) {
        const auto &b = blocks[layer];
        const auto dst = target.grow((int(Layers) - 1 - layer) * radius, frames);
        const auto src = dst.grow(radius, frames);
        // Keep normalized frames read-only until every neighbour has been
        // consumed. Each worker owns disjoint rows of h, wide and x.
        threads.parallel(src.size(), [&](int a, int z) {
            rms_norm(b.gain, x + (src.first + a) * dim, scratch + a * dim, z - a);
        });
        threads.parallel(dst.size(), [&](int a, int z) {
            const int delta = dst.first - src.first;
            float *h = scratch + (src.size() + a) * dim;
            float *wide = scratch + (src.size() + dst.size() + 2 * a) * dim;
            ops.depthwise(b.conv, scratch, h, src.size(), delta + a, delta + z);
            for (int i = 0; i < 2; ++i) {
                ops.dense(b.ffn[i], h, wide, z - a, false);
                ops.swiglu(wide, h, z - a);
            }
            ops.dense(b.ffn[2], h, x + (dst.first + a) * dim, z - a, true);
        });
    }
}

void pool(const float *x, float *low, int n) {
    for (int t = 0; t < n; t += 4, low += dim) {
        const float *a = x + t * dim;
        const float *b = x + std::min(t + 1, n - 1) * dim;
        const float *c = x + std::min(t + 2, n - 1) * dim;
        const float *d = x + std::min(t + 3, n - 1) * dim;
        for (int i = 0; i < dim; ++i)
            low[i] = (a[i] + b[i] + c[i] + d[i]) * .25f;
    }
}

void upsample(const Conv &up, const float *low, float *x, Range dst) {
    x += dst.first * dim;
    for (int t = dst.first; t < dst.end; ++t, x += dim) {
        const float *w = up.weights.data() + (t % 4) * dim;
        const float *v = low + (t / 4) * dim;
        for (int i = 0; i < dim; ++i)
            x[i] += v[i] * w[i] + up.bias[i];
    }
}

// The projection, each Lynx block and the output layer share one workspace.
const float *forward(Threads &threads, const Network &net, Floats &work, const float *mel,
                     int n, int offset, int count) {
    const Kernels &ops = kernels();
    const int pooled = (n + 3) / 4;
    constexpr int width = std::max({stem_width, 4 * dim, head_width});
    const size_t needed = n * (width + dim) + pooled * dim;
    if (work.size() < needed) work = Floats(needed);
    float *scratch = work.data();
    float *x = scratch + n * width;
    float *low = x + n * dim;
    threads.parallel(n, [&](int a, int z) {
        float *features = scratch + a * stem_width;
        float *rows = x + a * dim;
        ops.stem(net.stem, mel, features, n, a, z);
        ops.dense(net.projection, features, rows, z - a, false);
        layer_norm(net.first, rows, z - a);
        pool(rows, low + (a / 4) * dim, z - a);
    });
    const Range target{offset, offset + count};
    const Range high = target.grow(3 * radius, n);
    const Range reduced{high.first / 4, (high.end + 3) / 4};
    lynx_stack(threads, ops, net.encoder, low, scratch, pooled, reduced);
    threads.parallel(high.size(), [&](int a, int z) {
        upsample(net.up, low, x, {high.first + a, high.first + z});
    });
    lynx_stack(threads, ops, net.full, x, scratch, n, target);
    threads.parallel(count, [&](int a, int z) {
        float *rows = x + (offset + a) * dim;
        layer_norm(net.last, rows, z - a);
        ops.dense(net.head, rows, scratch + a * head_width, z - a, false);
    });
    return scratch;
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

float decode(const float *row, float threshold, float &confidence) {
    // Sigmoid is monotone. Only the peak and its neighbours need exponentials.
    const int peak = int(std::max_element(row, row + ASTRAF0_PITCH_BINS) - row);
    confidence = sigmoid(row[peak]);
    if (confidence <= threshold) return 0.f;
    static const auto cents = [] {
        std::array<float, ASTRAF0_PITCH_BINS> bins{};
        const double lo = 1200 * std::log2(32.7 / 10.);
        const double hi = 1200 * std::log2(1975.5 / 10.);
        for (int i = 0; i < ASTRAF0_PITCH_BINS; ++i)
            bins[i] = float(lo + (hi - lo) * i / (ASTRAF0_PITCH_BINS - 1));
        return bins;
    }();
    float sum = 0.f, weights = 0.f;
    for (int i = std::max(0, peak - 4); i <= std::min(ASTRAF0_PITCH_BINS - 1, peak + 4); ++i) {
        const float w = i == peak ? confidence : sigmoid(row[i]);
        sum += cents[i] * w;
        weights += w;
    }
    return 10.f * std::exp2(sum / std::max(1e-8f, weights) / 1200.f);
}

} // namespace
} // namespace af0

struct astraf0_model {
    af0::Network net;
    af0::Floats work;
    std::unique_ptr<af0::Threads> threads = std::make_unique<af0::Threads>();
};

namespace {
astraf0_status run(astraf0_model *m, const float *mel, size_t frames, float threshold,
                   float *hz, float *confidence, float *logits) {
    using namespace af0;
    if (!m || !mel || (!hz && !logits) || !frames || frames > SIZE_MAX / sizeof(float) / ASTRAF0_PITCH_BINS
        || !(threshold >= 0.f && threshold <= 1.f)) return ASTRAF0_INVALID_ARGUMENT;
    for (size_t i = 0; i < frames * ASTRAF0_MEL_BINS; ++i)
        if (!std::isfinite(mel[i])) return ASTRAF0_INVALID_ARGUMENT;

    try {
        for (size_t start = 0; start < frames; start += chunk_frames) {
            const size_t end = std::min(frames, start + chunk_frames);
            const size_t left = start > context ? start - context : 0;
            const size_t right = std::min(frames, end + context);
            const float *row = forward(*m->threads, m->net, m->work, mel + left * ASTRAF0_MEL_BINS,
                                       int(right - left), int(start - left), int(end - start));
            for (size_t t = start; t < end; ++t, row += head_width) {
                if (logits) {
                    std::copy_n(row, ASTRAF0_PITCH_BINS, logits + t * ASTRAF0_PITCH_BINS);
                } else {
                    float score;
                    hz[t] = decode(row, threshold, score);
                    if (confidence) confidence[t] = score;
                }
            }
        }
        return ASTRAF0_OK;
    } catch (const std::bad_alloc &) {
        return ASTRAF0_OUT_OF_MEMORY;
    } catch (const std::system_error &) {
        return ASTRAF0_THREAD_ERROR;
    }
}
} // namespace

extern "C" {

astraf0_status astraf0_load_memory(const void *data, size_t bytes, astraf0_model **out) {
    if (!out) return ASTRAF0_INVALID_ARGUMENT;
    *out = nullptr;
    if (!data) return ASTRAF0_INVALID_ARGUMENT;
    try {
        auto m = std::make_unique<astraf0_model>();
        af0::load_onnx(m->net, static_cast<const unsigned char *>(data), bytes);
        *out = m.release();
        return ASTRAF0_OK;
    } catch (const af0::BadModel &) {
        return ASTRAF0_INVALID_MODEL;
    } catch (const std::bad_alloc &) {
        return ASTRAF0_OUT_OF_MEMORY;
    } catch (const std::system_error &) {
        return ASTRAF0_THREAD_ERROR;
    }
}

astraf0_status astraf0_load(const char *path, astraf0_model **out) {
    if (!out) return ASTRAF0_INVALID_ARGUMENT;
    *out = nullptr;
    if (!path) return ASTRAF0_INVALID_ARGUMENT;
    try {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) return ASTRAF0_IO_ERROR;
        const std::streamoff size = file.tellg();
        if (size <= 0 || size > std::streamoff(af0::max_model_bytes)) return ASTRAF0_INVALID_MODEL;
        std::vector<unsigned char> data(static_cast<size_t>(size));
        if (!file.seekg(0).read(reinterpret_cast<char *>(data.data()), size))
            return ASTRAF0_IO_ERROR;
        return astraf0_load_memory(data.data(), data.size(), out);
    } catch (const std::bad_alloc &) {
        return ASTRAF0_OUT_OF_MEMORY;
    } catch (...) {
        return ASTRAF0_IO_ERROR;
    }
}

astraf0_status astraf0_set_threads(astraf0_model *m, int count) {
    if (!m || count < 1 || count > ASTRAF0_MAX_THREADS) return ASTRAF0_INVALID_ARGUMENT;
    try {
        if (count != m->threads->size()) m->threads = std::make_unique<af0::Threads>(count);
        return ASTRAF0_OK;
    } catch (const std::bad_alloc &) {
        return ASTRAF0_OUT_OF_MEMORY;
    } catch (const std::system_error &) {
        return ASTRAF0_THREAD_ERROR;
    }
}

void astraf0_free(astraf0_model *m) { delete m; }

const char *astraf0_backend() { return af0::kernels().name; }

const char *astraf0_status_string(astraf0_status status) {
    switch (status) {
    case ASTRAF0_OK: return "success";
    case ASTRAF0_INVALID_ARGUMENT: return "invalid argument";
    case ASTRAF0_IO_ERROR: return "file I/O error";
    case ASTRAF0_INVALID_MODEL: return "invalid or incompatible model";
    case ASTRAF0_OUT_OF_MEMORY: return "out of memory";
    case ASTRAF0_THREAD_ERROR: return "thread initialization or synchronization failed";
    default: return "unknown error";
    }
}

astraf0_status astraf0_predict(astraf0_model *m, const float *mel, size_t frames,
                               float threshold, float *hz, float *confidence) {
    return run(m, mel, frames, threshold, hz, confidence, nullptr);
}

astraf0_status astraf0_logits(astraf0_model *m, const float *mel, size_t frames, float *logits) {
    return run(m, mel, frames, 0.f, nullptr, nullptr, logits);
}

} // extern "C"
