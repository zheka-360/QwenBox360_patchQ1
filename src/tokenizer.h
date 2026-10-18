#ifndef XLM_TOKENIZER_H
#define XLM_TOKENIZER_H

#include "gguf.h"
#include <stdint.h>

/* Greedy longest-match tokenizer over the GGUF vocab (SentencePiece-style,
 * word-start marked with U+2581 "lower one eighth block"). Not a bit-exact
 * BPE reimplementation, but a close, simple approximation good enough to
 * exercise the model; see README notes for the gap to a real SPM tokenizer. */

/* Encodes `text` into `out_ids` (caller-allocated, capacity max_ids).
 * Returns the number of tokens written, or -1 on overflow. Prepends BOS. */
int tokenize_encode(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids);

/* Appends token id's surface string to `out` (space-for-▁), nul-terminated,
 * bounded by out_cap. Returns the string length appended. */
int tokenize_decode_one(const gguf_model *g, int32_t id, char *out, int out_cap);

#endif
