#ifndef ADAI_PUBLIC_H
#define ADAI_PUBLIC_H

/* Stable, opaque embedding API. This header intentionally exposes no core,
 * CLI, tokenizer, or backend structure; consumers need only a C99 compiler
 * and the standard integer/size types. */

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ADAI_API_VERSION UINT32_C(1)
#define ADAI_VERSION_MAJOR UINT32_C(0)
#define ADAI_VERSION_MINOR UINT32_C(5)
#define ADAI_VERSION_PATCH UINT32_C(0)
#define ADAI_VERSION_PRERELEASE "dev"
#define ADAI_VERSION_STRING "0.5.0-dev"
#define ADAI_BUNDLE_FORMAT_OLDEST_SUPPORTED UINT32_C(1)
#define ADAI_BUNDLE_FORMAT_CURRENT UINT32_C(3)
#define ADAI_BUNDLE_INFO_V1_SIZE UINT32_C(64)

typedef struct adai_model adai_model_t;
typedef struct adai_tokenizer adai_tokenizer_t;
typedef struct adai_cache adai_cache_t;
typedef struct adai_generation adai_generation_t;

typedef enum {
    ADAI_OK = 0,
    ADAI_INVALID_ARGUMENT = 1,
    ADAI_IO_ERROR = 2,
    ADAI_FORMAT_ERROR = 3,
    ADAI_CHECKSUM_ERROR = 4,
    ADAI_UNSUPPORTED = 5,
    ADAI_OUT_OF_MEMORY = 6,
    ADAI_BUFFER_TOO_SMALL = 7,
    ADAI_MODEL_ERROR = 8,
    ADAI_FINISHED = 9,
} adai_status_t;

typedef enum {
    ADAI_LOAD_COPY = 0,
    ADAI_LOAD_MMAP = 1,
} adai_load_mode_t;

typedef struct {
    uint32_t struct_size;
    uint32_t format_version;
    uint64_t train_window;
    uint64_t seed;
    uint64_t input_fingerprint;
    uint64_t input_bytes;
    uint64_t reserved[3];
} adai_bundle_info_t;

#define ADAI_BUNDLE_INFO_INIT \
    { ADAI_BUNDLE_INFO_V1_SIZE, 0, 0, 0, 0, 0, {0, 0, 0} }

/* Runtime/header compatibility check. API version 1 remains source- and
 * ABI-compatible until the next major API version. */
uint32_t adai_api_version(void);
const char *adai_version_string(void);

/* Load one bundle into separately owned opaque model and tokenizer handles.
 * On failure both outputs are NULL. MMAP creates an inference-only model for
 * lossless versions 1 and 3; COPY also
 * accepts quantized versions 2 and 3. If out_info
 * is non-NULL, initialize it with ADAI_BUNDLE_INFO_INIT. On return,
 * struct_size reports the bytes understood by the loaded library. */
adai_status_t adai_bundle_load(const char *path,
                                     adai_load_mode_t mode,
                                     adai_model_t **out_model,
                                     adai_tokenizer_t **out_tokenizer,
                                     adai_bundle_info_t *out_info);

void adai_model_free(adai_model_t *model);
void adai_tokenizer_free(adai_tokenizer_t *tokenizer);
size_t adai_model_vocab_size(const adai_model_t *model);
size_t adai_model_max_sequence(const adai_model_t *model);

/* Caller-buffer convention: the pointed-to count/size is capacity on entry
 * and required size on return. A NULL/short output returns
 * ADAI_BUFFER_TOO_SMALL without a partial result. Byte strings are
 * length-delimited and may contain NUL. */
adai_status_t adai_tokenize(adai_tokenizer_t *tokenizer,
                                  const void *bytes, size_t byte_count,
                                  uint32_t *token_ids,
                                  size_t *inout_count);
adai_status_t adai_detokenize(adai_tokenizer_t *tokenizer,
                                    const uint32_t *token_ids,
                                    size_t token_count,
                                    void *bytes,
                                    size_t *inout_size);

adai_status_t adai_model_forward(adai_model_t *model,
                                       const uint32_t *token_ids,
                                       size_t token_count,
                                       float *logits,
                                       size_t logits_count);

/* Incremental cache handles retain their model, so destroying the caller's
 * model handle first is safe. A cache itself is stateful and not concurrent. */
adai_status_t adai_cache_create(adai_model_t *model,
                                      size_t capacity,
                                      adai_cache_t **out_cache);
void adai_cache_reset(adai_cache_t *cache);
void adai_cache_free(adai_cache_t *cache);
adai_status_t adai_cache_forward(adai_cache_t *cache,
                                       uint32_t token_id,
                                       float *logits,
                                       size_t logits_count);

/* Greedy generation session. reset tokenizes the prompt, prepends BOS for a
 * special-token tokenizer, retains the newest prompt tokens that fit, and
 * prefills the cache. next returns one token and its exact decoded byte piece;
 * EOS returns ADAI_FINISHED with a zero-byte piece. The handle retains both
 * model and tokenizer. */
adai_status_t adai_generation_create(
    adai_model_t *model, adai_tokenizer_t *tokenizer,
    size_t context_capacity, adai_generation_t **out_generation);
void adai_generation_free(adai_generation_t *generation);
adai_status_t adai_generation_reset(adai_generation_t *generation,
                                           const void *prompt,
                                           size_t prompt_size);
adai_status_t adai_generation_next_greedy(
    adai_generation_t *generation, uint32_t *out_token_id,
    void *piece, size_t *inout_piece_size);

const char *adai_status_string(adai_status_t status);

#ifdef __cplusplus
}
#endif

#endif /* ADAI_PUBLIC_H */
