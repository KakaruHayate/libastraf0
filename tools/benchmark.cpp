#include "astraf0.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
int positive(const char *s, int limit) {
    char *end;
    const long n = std::strtol(s, &end, 10);
    if (*end || n < 1 || n > limit) throw std::invalid_argument("argument out of range");
    return int(n);
}

void check(astraf0_status status) {
    if (status != ASTRAF0_OK) throw std::runtime_error(astraf0_status_string(status));
}
} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s model.onnx [frames [runs [threads...]]]\n", argv[0]);
        return 2;
    }
    try {
        const int n = argc > 2 ? positive(argv[2], 1000000) : 1600;
        const int runs = argc > 3 ? positive(argv[3], 10000) : 7;
        std::vector<int> counts;
        for (int i = 4; i < argc; ++i) counts.push_back(positive(argv[i], ASTRAF0_MAX_THREADS));
        if (counts.empty()) counts.push_back(1);

        astraf0_model *model = nullptr;
        check(astraf0_load(argv[1], &model));
        std::unique_ptr<astraf0_model, decltype(&astraf0_free)> owner(model, astraf0_free);
        std::vector<float> mel(n * ASTRAF0_MEL_BINS, -10.f), hz(n), confidence(n);
        const int peaks[] = {8, 18, 27, 37, 46, 53, 59, 65};
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < 8; ++j)
                for (int i = -1; i <= 1; ++i)
                    mel[t * ASTRAF0_MEL_BINS + peaks[j] + i] =
                        (i ? -2.f : 0.f) - j * .25f + (t % 17) * .08f;

        auto predict = [&] {
            check(astraf0_predict(model, mel.data(), n, ASTRAF0_DEFAULT_THRESHOLD,
                                  hz.data(), confidence.data()));
        };
        predict();
        const auto ref_hz = hz, ref_confidence = confidence;
        std::puts("backend,frames,threads,runs,median_ms,realtime_x");
        for (int threads : counts) {
            check(astraf0_set_threads(model, threads));
            for (int i = 0; i < 3; ++i) predict();
            std::vector<double> times(runs);
            for (double &ms : times) {
                using Clock = std::chrono::steady_clock;
                const auto start = Clock::now();
                predict();
                ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
                if (hz != ref_hz || confidence != ref_confidence)
                    throw std::runtime_error("output differs from single-thread prediction");
            }
            std::sort(times.begin(), times.end());
            const double ms = (times[(runs - 1) / 2] + times[runs / 2]) / 2;
            std::printf("%s,%d,%d,%d,%.4f,%.1f\n", astraf0_backend(), n, threads, runs, ms, n * 10. / ms);
            std::fflush(stdout);
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
