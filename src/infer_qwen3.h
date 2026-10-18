#ifndef XLM_INFER_QWEN3_H
#define XLM_INFER_QWEN3_H

#include "model_qwen3.h"
#include <stdint.h>

/* Qwen3 has 8 KV heads (vs Gemma's 1), so its per-position KV cache
 * footprint is much bigger for the same context length -- the model itself
 * (409 MB) already leaves only ~23 MB free. Storing the cache as fp16
 * instead of float32 (see ops.c's f32_to_fp16/fp16_to_f32) exactly halves
 * the per-position cost, so 256 positions here costs precisely what 128
 * did at float32 (28 MB either way) -- the same memory footprint as
 * before, just spent on 2x the context instead. */
#define Q3_MAX_CTX 256

typedef struct {
    uint16_t *k; /* fp16; n_layer * Q3_MAX_CTX * (n_head_kv * n_embd_head) */
    uint16_t *v;
    int n_layer;
    int kv_width; /* n_head_kv * n_embd_head */
} qwen3_kv_cache;

int qwen3_kv_cache_init(qwen3_kv_cache *c, const qwen3_model *m);
void qwen3_kv_cache_free(qwen3_kv_cache *c);

void qwen3_forward(const qwen3_model *m, qwen3_kv_cache *c, int32_t token_id, int pos, float *logits);

#endif
