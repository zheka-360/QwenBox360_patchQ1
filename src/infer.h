#ifndef XLM_INFER_H
#define XLM_INFER_H

#include "model.h"

/* Gemma3 has just 1 KV head, so its per-position KV cache cost is small
 * (~37 KB/position across 18 layers); 1536 positions is ~57 MB, trivial
 * against the ~169 MB this model leaves free -- room for prompt plus a
 * genuinely long (A4-page-ish) reply. */
#define MAX_CTX 1536

typedef struct {
    /* [layer][pos][n_embd_head], single KV head (n_head_kv == 1 for Gemma 3 270M) */
    float *k; /* n_layer * MAX_CTX * n_embd_head */
    float *v;
    int n_layer;
    int n_embd_head;
} kv_cache;

int kv_cache_init(kv_cache *c, const gemma3_model *m);
void kv_cache_free(kv_cache *c);

/* Runs one token through the model at absolute position pos (0-based),
 * updating the KV cache and writing n_vocab logits into `logits`
 * (caller-allocated, size m->n_vocab floats). */
void gemma3_forward(const gemma3_model *m, kv_cache *c, int32_t token_id, int pos, float *logits);

#endif
