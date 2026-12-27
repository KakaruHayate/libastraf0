#include "astraf0.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <vector>

int main(int argc, char **argv) {
    if (argc < 3 || argc > 5) {
        std::fprintf(stderr, "Usage: %s model.onnx mel.f32 [threshold [threads]] > pitch.csv\n", argv[0]);
        return 2;
    }
    float threshold = ASTRAF0_DEFAULT_THRESHOLD;
    if (argc >= 4) {
        char *end = nullptr;
        threshold = std::strtof(argv[3], &end);
        if (end == argv[3] || *end || !(threshold >= 0 && threshold <= 1)) {
            std::fprintf(stderr, "Expected a threshold in [0, 1]\n");
            return 2;
        }
    }
    long threads = 1;
    if (argc == 5) {
        char *end = nullptr;
        threads = std::strtol(argv[4], &end, 10);
        if (*end || threads < 1 || threads > ASTRAF0_MAX_THREADS) {
            std::fprintf(stderr, "Expected 1 to %d threads\n", ASTRAF0_MAX_THREADS);
            return 2;
        }
    }
    try {
        std::ifstream file(argv[2], std::ios::binary | std::ios::ate);
        const std::streamoff bytes = file.tellg();
        if (!file || bytes <= 0 || bytes % (ASTRAF0_MEL_BINS * sizeof(float)) != 0) {
            std::fprintf(stderr, "Expected a readable, nonempty [frames,128] float32 file\n");
            return 1;
        }
        std::vector<float> mel(static_cast<size_t>(bytes) / sizeof(float));
        if (!file.seekg(0).read(reinterpret_cast<char *>(mel.data()), bytes)) {
            std::fprintf(stderr, "Could not read Mel data\n");
            return 1;
        }
        const size_t n = mel.size() / ASTRAF0_MEL_BINS;
        std::vector<float> hz(n), confidence(n);
        astraf0_model *model = nullptr;
        auto status = astraf0_load(argv[1], &model);
        std::unique_ptr<astraf0_model, decltype(&astraf0_free)> owner(model, astraf0_free);
        if (status == ASTRAF0_OK)
            status = astraf0_set_threads(model, int(threads));
        if (status == ASTRAF0_OK)
            status = astraf0_predict(model, mel.data(), n, threshold, hz.data(), confidence.data());
        if (status != ASTRAF0_OK) {
            std::fprintf(stderr, "AstraF0: %s\n", astraf0_status_string(status));
            return 1;
        }

        std::puts("time_s,f0_hz,confidence");
        for (size_t i = 0; i < n; ++i)
            std::printf("%.2f,%.9g,%.9g\n", double(i) / 100., hz[i], confidence[i]);
        return std::fflush(stdout) == 0 && !std::ferror(stdout) ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
