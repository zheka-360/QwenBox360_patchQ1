#include "model.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const void *find(const gguf_model *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    return t ? t->data : NULL;
}

int gemma3_from_gguf(gemma3_model *m, gguf_model *gg) {
    memset(m, 0, sizeof(*m));
    m->gguf = *gg; /* shallow copy: m now owns the tensor storage */

    m->n_embd = (int)gg->embedding_length;
    m->n_layer = (int)gg->block_count;
    m->n_ff = (int)gg->feed_forward_length;
    m->n_head = (int)gg->head_count;
    m->n_head_kv = (int)gg->head_count_kv;
    m->n_embd_head = (int)gg->key_length;
    m->n_vocab = (int)gg->n_tokens;
    m->rms_norm_eps = gg->rms_norm_eps;
    m->rope_freq_base = gg->rope_freq_base;
    m->attn_scale = 1.0f / sqrtf((float)m->n_embd_head);

    if (m->n_layer > MAX_LAYERS) {
        fprintf(stderr, "model: %d layers exceeds MAX_LAYERS\n", m->n_layer);
        return -1;
    }

    m->token_embd = find(&m->gguf, "token_embd.weight");
    m->output_norm = (const float *)find(&m->gguf, "output_norm.weight");
    if (!m->token_embd || !m->output_norm) {
        fprintf(stderr, "model: missing token_embd.weight or output_norm.weight\n");
        return -1;
    }

    char name[GGUF_MAX_NAME];
    for (int i = 0; i < m->n_layer; i++) {
        gemma3_layer *l = &m->layers[i];
#define GET(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, i); \
            l->field = find(&m->gguf, name); \
            if (!l->field) { fprintf(stderr, "model: missing tensor %s\n", name); return -1; } \
        } while (0)
        GET(attn_norm, "blk.%d.attn_norm.weight");
        GET(attn_q, "blk.%d.attn_q.weight");
        GET(attn_k, "blk.%d.attn_k.weight");
        GET(attn_v, "blk.%d.attn_v.weight");
        GET(attn_q_norm, "blk.%d.attn_q_norm.weight");
        GET(attn_k_norm, "blk.%d.attn_k_norm.weight");
        GET(attn_output, "blk.%d.attn_output.weight");
        GET(attn_post_norm, "blk.%d.post_attention_norm.weight");
        GET(ffn_norm, "blk.%d.ffn_norm.weight");
        GET(ffn_gate, "blk.%d.ffn_gate.weight");
        GET(ffn_up, "blk.%d.ffn_up.weight");
        GET(ffn_down, "blk.%d.ffn_down.weight");
        GET(ffn_post_norm, "blk.%d.post_ffw_norm.weight");
#undef GET
    }

    return 0;
}

void gemma3_free(gemma3_model *m) {
    gguf_free(&m->gguf);
    memset(m, 0, sizeof(*m));
}
