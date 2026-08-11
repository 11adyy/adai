#!/usr/bin/env bash
set -euo pipefail

root="${1:-.}"
static="$root/libadai.a"
shared="$root/libadai.so"

for artifact in "$static" "$shared" \
                "$root/examples/embed_infer.out" \
                "$root/examples/embed_generate.out"; do
    if [[ ! -f "$artifact" ]]; then
        echo "public artifact missing: $artifact" >&2
        exit 1
    fi
done

required_symbols=(
    adai_bundle_load
    adai_model_free
    adai_tokenizer_free
    adai_model_vocab_size
    adai_model_max_sequence
    adai_tokenize
    adai_detokenize
    adai_model_forward
    adai_cache_create
    adai_cache_reset
    adai_cache_free
    adai_cache_forward
    adai_generation_create
    adai_generation_free
    adai_generation_reset
    adai_generation_next_greedy
    adai_status_string
)

static_symbols="$(nm -g --defined-only "$static" | awk 'NF >= 3 { print $3 }')"
for symbol in "${required_symbols[@]}"; do
    if ! grep -qx "$symbol" <<<"$static_symbols"; then
        echo "static library is missing public symbol: $symbol" >&2
        exit 1
    fi
done

shared_symbols="$(nm -D --defined-only "$shared" | awk 'NF >= 3 { print $3 }' | sed 's/@.*//')"
for symbol in "${required_symbols[@]}"; do
    if ! grep -qx "$symbol" <<<"$shared_symbols"; then
        echo "shared library is missing public symbol: $symbol" >&2
        exit 1
    fi
done

while IFS= read -r symbol; do
    [[ -z "$symbol" || "$symbol" == "ADAI_1.0" ]] && continue
    matched=0
    for expected in "${required_symbols[@]}"; do
        if [[ "$symbol" == "$expected" ]]; then
            matched=1
            break
        fi
    done
    if [[ $matched -eq 0 ]]; then
        echo "shared library exposes undocumented symbol: $symbol" >&2
        exit 1
    fi
done <<<"$shared_symbols"

echo "public artifacts: static/shared linkage and ADAI_1.0 exports verified"
