#include "model.h"
#include "threads.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>

namespace af0 {
namespace {

constexpr int chunk_frames = 4800;
constexpr int context = 296; // 4-frame aligned; covers 4 low-rate and 3 full-rate convolutions.
static_assert(chunk_frames % 4 == 0 && context % 4 == 0);

struct Range {
    int first, end;
    int size() const { return end - first; }
    Range grow(int r, int limit) const {
        return {std::max(0, first - r), std::min(limit, end + r)};
    }
};

// The caller prepares the first normalized input. Each strip produces the
// next layer's normalized rows before releasing its work, so a convolution
// only needs one synchronization point per layer. The two buffers alternate
// to keep neighbouring rows read-only until all workers have finished.
template<size_t Layers>
void lynx_stack(Threads &threads, const Kernels &ops, const Block (&blocks)[Layers], float *x,
                float *scratch, int frames, Range target) {
    float *input = scratch, *next = input + frames * dim;
    float *temp = next + frames * dim;
    for (int layer = 0; layer < int(Layers); ++layer) {
        const auto &b = blocks[layer];
        const auto dst = target.grow((int(Layers) - 1 - layer) * radius, frames);
        threads.parallel(dst.size(), [&](int a, int z, int s) {
            const int start = dst.first + a;
            float *h = temp + 3 * s * dim;
            float *wide = h + (z - a) * dim;
            float *rows = x + start * dim;
            ops.depthwise(b.conv, input, h, frames, start, dst.first + z);
            for (int i = 0; i < 2; ++i) {
                ops.dense(b.ffn[i], h, wide, z - a, false);
                ops.swiglu(wide, h, z - a);
            }
            ops.dense(b.ffn[2], h, rows, z - a, true);
            if (layer + 1 < int(Layers))
                ops.rms_norm(blocks[layer + 1].gain, rows, next + start * dim, z - a);
        });
        std::swap(input, next);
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

float *prepare_workspace(const Threads &threads, Floats &work, size_t frames) {
    // Size once for the largest possible block, including both context wings.
    const int n = int(std::min<size_t>(frames, chunk_frames + 2 * context));
    // Keep both normalized inputs for neighbouring convolutions, but only
    // one strip of hidden and double-width FFN rows per active worker.
    // The stem needs just one normalized buffer, the head needs none.
    static_assert(stem_width <= 4 * dim && head_width <= 3 * dim);
    const size_t needed = (3 * n + (n + 3) / 4 + 3 * threads.scratch_rows(n)) * dim;
    // All row widths are multiples of a cache line. Keep adjacent strips
    // from writing to the same line, even when they run on different cores.
    constexpr size_t alignment = 64;
    constexpr size_t padding = alignment / sizeof(float) - 1;
    if (work.size() < needed + padding) {
        Floats().swap(work);
        work.resize(needed + padding);
    }
    void *base = work.data();
    size_t bytes = work.size() * sizeof(float);
    return static_cast<float *>(std::align(alignment, needed * sizeof(float), base, bytes));
}

// The projection, each Lynx block and the output layer share one workspace.
template<class Emit>
void forward(Threads &threads, const Network &net, float *x, const float *mel,
             int n, int offset, int count, const Emit &emit) {
    const Kernels &ops = kernels();
    const int pooled = (n + 3) / 4;
    float *low = x + n * dim;
    float *scratch = low + pooled * dim;
    threads.parallel(n, [&](int a, int z, int s) {
        float *features = scratch + pooled * dim + s * stem_width;
        float *rows = x + a * dim;
        ops.stem(net.stem, mel, features, n, a, z);
        ops.dense(net.projection, features, rows, z - a, false);
        ops.layer_norm(net.first, rows, z - a);
        const int base = (a / 4) * dim;
        pool(rows, low + base, z - a);
        ops.rms_norm(net.encoder[0].gain, low + base, scratch + base, (z - a + 3) / 4);
    });
    const Range target{offset, offset + count};
    const Range high = target.grow(3 * radius, n);
    const Range reduced{high.first / 4, (high.end + 3) / 4};
    lynx_stack(threads, ops, net.encoder, low, scratch, pooled, reduced);
    threads.parallel(high.size(), [&](int a, int z, int) {
        const int base = (high.first + a) * dim;
        upsample(net.up, low, x, {high.first + a, high.first + z});
        ops.rms_norm(net.full[0].gain, x + base, scratch + base, z - a);
    });
    lynx_stack(threads, ops, net.full, x, scratch, n, target);
    threads.parallel(count, [&](int a, int z, int s) {
        float *rows = x + (offset + a) * dim;
        ops.layer_norm(net.last, rows, z - a);
        ops.dense(net.head, rows, scratch + s * head_width, z - a, false);
        emit(a, z, scratch + s * head_width, ops);
    });
}

float sigmoid(float x) {
    return 1.f / (1.f + std::exp(-x));
}

float decode(const Kernels &ops, const float *row, float threshold, float &confidence) {
    // Sigmoid is monotone. Only the peak and its neighbours need exponentials.
    const int peak = ops.peak_bin(row);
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
        float *work = prepare_workspace(*m->threads, m->work, frames);
        for (size_t start = 0; start < frames; start += chunk_frames) {
            const size_t end = std::min(frames, start + chunk_frames);
            const size_t left = start > context ? start - context : 0;
            const size_t right = std::min(frames, end + context);
            forward(*m->threads, m->net, work, mel + left * ASTRAF0_MEL_BINS,
                    int(right - left), int(start - left), int(end - start),
                    [&](int a, int z, const float *row, const Kernels &ops) {
                for (size_t t = start + a; t < start + z; ++t, row += head_width) {
                    if (logits) {
                        std::copy_n(row, ASTRAF0_PITCH_BINS, logits + t * ASTRAF0_PITCH_BINS);
                    } else {
                        float score;
                        hz[t] = decode(ops, row, threshold, score);
                        if (confidence) confidence[t] = score;
                    }
                }
            });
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
