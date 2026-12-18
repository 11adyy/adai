#include "adai.h"

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int report(const char *operation, adai_status_t status) {
    fprintf(stderr, "%s: %s\n", operation, adai_status_string(status));
    return 1;
}

static int parse_count(const char *text, size_t *out) {
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(text, &end, 10);
    if (errno || end == text || *end || value == 0 ||
        value > (unsigned long long)SIZE_MAX) return 0;
    *out = (size_t)value;
    return 1;
}

int main(int argc, char **argv) {
    size_t limit = 0;
    if (argc != 4 || !parse_count(argv[3], &limit)) {
        fprintf(stderr, "usage: %s MODEL_BUNDLE PROMPT TOKEN_COUNT\n", argv[0]);
        return 2;
    }

    adai_model_t *model = NULL;
    adai_tokenizer_t *tokenizer = NULL;
    adai_generation_t *generation = NULL;
    int result = 1;

    adai_status_t status = adai_bundle_load(
        argv[1], ADAI_LOAD_COPY, &model, &tokenizer, NULL);
    if (status != ADAI_OK) return report("load", status);
    status = adai_generation_create(model, tokenizer, 0, &generation);
    if (status != ADAI_OK) {
        report("create generation", status);
        goto done;
    }
    status = adai_generation_reset(generation, argv[2], strlen(argv[2]));
    if (status != ADAI_OK) {
        report("reset generation", status);
        goto done;
    }

    for (size_t i = 0; i < limit; i++) {
        uint32_t token = 0;
        size_t piece_size = 0;
        status = adai_generation_next_greedy(
            generation, &token, NULL, &piece_size);
        if (status == ADAI_FINISHED) break;
        if (status != ADAI_BUFFER_TOO_SMALL) {
            report("size generated piece", status);
            goto done;
        }

        unsigned char *piece = malloc(piece_size);
        if (!piece) {
            fputs("allocate generated piece: out of memory\n", stderr);
            goto done;
        }
        size_t piece_capacity = piece_size;
        status = adai_generation_next_greedy(
            generation, &token, piece, &piece_capacity);
        if (status != ADAI_OK) {
            free(piece);
            report("generate", status);
            goto done;
        }
        if (fwrite(piece, 1, piece_capacity, stdout) != piece_capacity) {
            free(piece);
            fputs("write generated piece: I/O error\n", stderr);
            goto done;
        }
        free(piece);
    }
    fputc('\n', stdout);
    result = ferror(stdout) ? 1 : 0;

done:
    adai_generation_free(generation);
    adai_tokenizer_free(tokenizer);
    adai_model_free(model);
    return result;
}
