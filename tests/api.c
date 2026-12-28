#include "astraf0.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "check failed at line %d: %s\n", __LINE__, #expr); \
    return 1; \
} } while (0)

enum { n = 97 };
static float mel[n * ASTRAF0_MEL_BINS], logits[n * ASTRAF0_PITCH_BINS];
static float hz[n], score[n];

/* Compare both edges of a full interior block with single-block crops.
 * Leave more than 296 context frames on both sides of each checked row.
 * Keep the crop origins aligned to the four-frame pooling grid. */
static int check_seam(astraf0_model *model) {
    enum { block = 4800, margin = 320, length = 2 * block + margin + 3 };
    static float input[length * ASTRAF0_MEL_BINS];
    static float all[length], crop[2 * margin], a[length], b[2 * margin];
    int t, i, seam;
    for (t = 0; t < length; ++t)
        for (i = 0; i < ASTRAF0_MEL_BINS; ++i)
            input[t * ASTRAF0_MEL_BINS + i] = mel[i] + ((t * 3 + i) % 17) * .08f;
    CHECK(astraf0_predict(model, input, length, .06f, all, a) == ASTRAF0_OK);
    CHECK(astraf0_set_threads(model, 4) == ASTRAF0_OK);
    {
        static float hz4[length], score4[length];
        CHECK(astraf0_predict(model, input, length, .06f, hz4, score4) == ASTRAF0_OK);
        CHECK(!memcmp(all, hz4, sizeof(all)) && !memcmp(a, score4, sizeof(a)));
    }
    for (seam = block; seam <= 2 * block; seam += block) {
        int offset = seam - margin;
        CHECK(astraf0_predict(model, input + offset * ASTRAF0_MEL_BINS,
                              2 * margin, .06f, crop, b) == ASTRAF0_OK);
        for (t = seam - 16; t < seam + 16; ++t) {
            CHECK(all[t] > 0.f && fabs(all[t] - crop[t - offset]) < .005);
            CHECK(fabs(a[t] - b[t - offset]) < .0001);
        }
    }
    return 0;
}

int main(int argc, char **argv) {
    const int peaks[] = {8, 18, 27, 37, 46, 53, 59, 65};
    astraf0_model *model = NULL, *copy = NULL, *bad = NULL;
    FILE *fp;
    long size;
    unsigned char *bytes;
    int q8, i, j, t;
    float cutoff;

    const char *expected = getenv("ASTRAF0_TEST_BACKEND");
    CHECK(argc == 3);
    printf("backend %s\n", astraf0_backend());
    if (expected && *expected) CHECK(!strcmp(expected, astraf0_backend()));
    CHECK(astraf0_load(NULL, &model) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_load(argv[1], NULL) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_load("nonexistent.onnx", &model) == ASTRAF0_IO_ERROR);
    CHECK(astraf0_load(argv[1], &model) == ASTRAF0_OK);

    fp = fopen(argv[1], "rb");
    CHECK(fp && fseek(fp, 0, SEEK_END) == 0);
    size = ftell(fp);
    CHECK(size > 20);
    rewind(fp);
    bytes = (unsigned char *)malloc((size_t)size);
    CHECK(bytes && fread(bytes, 1, size, fp) == (size_t)size);
    fclose(fp);
    q8 = strcmp(argv[2], "astraf0-q8") == 0;
    CHECK(astraf0_load_memory(bytes, size, &copy) == ASTRAF0_OK);
    CHECK(astraf0_load_memory(bytes, size - 1, &bad) == ASTRAF0_INVALID_MODEL && !bad);
    bytes[size / 2] ^= 1;
    CHECK(astraf0_load_memory(bytes, size, &bad) == ASTRAF0_INVALID_MODEL && !bad);
    free(bytes);
    CHECK(astraf0_set_threads(NULL, 1) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_set_threads(model, 0) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_set_threads(model, ASTRAF0_MAX_THREADS + 1) == ASTRAF0_INVALID_ARGUMENT);

    CHECK(astraf0_predict(model, mel, 0, .06f, hz, score) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_predict(model, mel, 1, NAN, hz, score) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_predict(model, mel, 1, 1.1f, hz, score) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_predict(model, mel, 1, .06f, NULL, score) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_logits(model, mel, 1, NULL) == ASTRAF0_INVALID_ARGUMENT);
    CHECK(astraf0_logits(NULL, mel, 1, logits) == ASTRAF0_INVALID_ARGUMENT);
    mel[0] = NAN;
    CHECK(astraf0_logits(model, mel, 1, logits) == ASTRAF0_INVALID_ARGUMENT);

    for (i = 0; i < n * ASTRAF0_MEL_BINS; ++i) mel[i] = -10.f;
    CHECK(astraf0_predict(model, mel, 1, ASTRAF0_DEFAULT_THRESHOLD, hz, score) == ASTRAF0_OK);
    CHECK(hz[0] == 0.f && score[0] > 0.f && score[0] < ASTRAF0_DEFAULT_THRESHOLD);
    CHECK(astraf0_logits(copy, mel, 1, logits) == ASTRAF0_OK);
    CHECK(fabs(logits[0] + 6.730547) < (q8 ? .4 : .001));

    for (t = 0; t < n; ++t)
        for (j = 0; j < 8; ++j)
            for (i = -1; i <= 1; ++i)
                mel[t * ASTRAF0_MEL_BINS + peaks[j] + i] = (i ? -2.f : 0.f) - j * .25f;
    CHECK(astraf0_predict(model, mel, n, .06f, hz, score) == ASTRAF0_OK);
    CHECK(astraf0_logits(copy, mel, n, logits) == ASTRAF0_OK);
    printf("center %.7f Hz, score %.7f, logit %.7f\n", hz[48], score[48], logits[48 * 360 + 168]);
    /* Reference from the upstream FP32 network on the same Mel matrix. */
    CHECK(fabs(hz[48] - 223.843048) < (q8 ? 2.0 : .005));
    CHECK(fabs(score[48] - .86061084) < (q8 ? .08 : .0001));
    CHECK(fabs(logits[48 * 360 + 168] - 1.820373) < (q8 ? .6 : .001));
    CHECK(fabs(logits[48 * 360 + 359] + 15.177241) < (q8 ? .6 : .001));
    {
        static float parallel[n * ASTRAF0_PITCH_BINS], f[n], s[n];
        const int counts[] = {2, 3, 4, 8, 12, 16, 24, 1};
        for (i = 0; i < (int)(sizeof(counts) / sizeof(counts[0])); ++i) {
            CHECK(astraf0_set_threads(copy, counts[i]) == ASTRAF0_OK);
            CHECK(astraf0_logits(copy, mel, n, parallel) == ASTRAF0_OK);
            CHECK(!memcmp(logits, parallel, sizeof(logits)));
            CHECK(astraf0_predict(copy, mel, n, .06f, f, s) == ASTRAF0_OK);
            CHECK(!memcmp(hz, f, sizeof(hz)) && !memcmp(score, s, sizeof(score)));
        }
    }
    /* Reuse the same workers across small, uneven and shrinking batches.
     * Exercise the pooling tail, convolution edges and parallel decoder. */
    {
        const int sizes[] = {97, 23, 24, 25, 5, 31, 32, 33, 47, 48, 49, 1, 96};
        static float serial[n], parallel[n], conf[n];
        int pass;
        CHECK(astraf0_set_threads(copy, 4) == ASTRAF0_OK);
        for (pass = 0; pass < 2; ++pass) {
            for (i = 0; i < (int)(sizeof(sizes) / sizeof(sizes[0])); ++i) {
                int count = sizes[i];
                CHECK(astraf0_predict(model, mel, count, .06f, serial, NULL) == ASTRAF0_OK);
                CHECK(astraf0_predict(copy, mel, count, .06f, parallel, conf) == ASTRAF0_OK);
                CHECK(!memcmp(serial, parallel, count * sizeof(float)));
            }
        }
    }
    cutoff = score[48];
    CHECK(astraf0_predict(copy, mel, n, cutoff, hz, NULL) == ASTRAF0_OK);
    CHECK(hz[48] == 0.f);
    CHECK(check_seam(model) == 0);
    astraf0_free(model);
    astraf0_free(copy);
    astraf0_free(NULL);
    return 0;
}
