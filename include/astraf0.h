#ifndef LIBASTRAF0_H
#define LIBASTRAF0_H

#include <stddef.h>

#if defined(_WIN32) && defined(ASTRAF0_SHARED)
#  ifdef ASTRAF0_BUILD
#    define ASTRAF0_API __declspec(dllexport)
#  else
#    define ASTRAF0_API __declspec(dllimport)
#  endif
#elif defined(__GNUC__) && defined(ASTRAF0_SHARED)
#  define ASTRAF0_API __attribute__((visibility("default")))
#else
#  define ASTRAF0_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ASTRAF0_MEL_BINS 128
#define ASTRAF0_PITCH_BINS 360
#define ASTRAF0_DEFAULT_THRESHOLD 0.06f
#define ASTRAF0_MAX_THREADS 24

typedef struct astraf0_model astraf0_model;

typedef enum astraf0_status {
    ASTRAF0_OK = 0,
    ASTRAF0_INVALID_ARGUMENT,
    ASTRAF0_IO_ERROR,
    ASTRAF0_INVALID_MODEL,
    ASTRAF0_OUT_OF_MEMORY,
    ASTRAF0_THREAD_ERROR
} astraf0_status;

/* Load an ONNX file from this project's exporter. On failure *out is NULL.
 * A handle owns its workspace and workers. Do not call it concurrently. */
ASTRAF0_API astraf0_status astraf0_load(const char *path, astraf0_model **out);
ASTRAF0_API astraf0_status astraf0_load_memory(const void *data, size_t bytes,
                                               astraf0_model **out);
ASTRAF0_API void astraf0_free(astraf0_model *model);
ASTRAF0_API const char *astraf0_status_string(astraf0_status status);
/* Selected at runtime. Returns a static string such as "avx2+fma", "avx",
 * "sse2", "neon" or "portable". New backends may be added. */
ASTRAF0_API const char *astraf0_backend(void);

/* Includes the caller. Defaults to 1. Workers are reused across calls.
 * On failure the previous setting remains active. */
ASTRAF0_API astraf0_status astraf0_set_threads(astraf0_model *model, int count);

/* One contiguous, frame-major natural-log Mel spectrogram [frames, 128].
 * frames must be positive. All buffers must be distinct. Outputs are [frames].
 * hz is zero where confidence <= threshold. confidence may be NULL. */
ASTRAF0_API astraf0_status astraf0_predict(astraf0_model *model, const float *mel,
                                           size_t frames, float threshold,
                                           float *hz, float *confidence);

/* Raw pre-sigmoid network output [frames, 360] for custom decoders. */
ASTRAF0_API astraf0_status astraf0_logits(astraf0_model *model, const float *mel,
                                          size_t frames, float *logits);

#ifdef __cplusplus
}
#endif
#endif
