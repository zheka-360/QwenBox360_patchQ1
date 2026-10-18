#ifndef XLM_TOKENIZER_BPE_H
#define XLM_TOKENIZER_BPE_H

#include "gguf.h"
#include <stdint.h>

/* GPT-2/Qwen-style byte-level BPE: the real algorithm (byte->unicode
 * remapping, then iterative lowest-rank-pair merging using the GGUF's own
 * merge list), with a simplified pre-tokenizer (split on whitespace,
 * attaching a leading space to the following word) rather than Qwen2's
 * exact regex -- close enough for plain prose in practice. */

int bpe_tokenize_encode(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids);

/* Same, but never prepends BOS -- for assembling one piece of a larger
 * token sequence (e.g. a chat-template segment) where BOS, if any, belongs
 * only at the very start of the whole thing. */
int bpe_tokenize_encode_raw(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids);

/* Appends token id's surface text to `out` (decoding the byte-remap back to
 * raw bytes), nul-terminated, bounded by out_cap. Returns the length appended. */
int bpe_tokenize_decode_one(const gguf_model *g, int32_t id, char *out, int out_cap);

#endif
