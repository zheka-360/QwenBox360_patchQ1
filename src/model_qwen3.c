#include "model_qwen3.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static const void *find(const gguf_model *g, const char *name) {
    const gguf_tensor *t = gguf_find_tensor(g, name);
    return t ? t->data : NULL;
}

int qwen3_from_gguf(qwen3_model *m, gguf_model *gg) {
    memset(m, 0, sizeof(*m));
    m->gguf = *gg;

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

    if (m->n_layer > Q3_MAX_LAYERS) {
        fprintf(stderr, "model_qwen3: %d layers exceeds Q3_MAX_LAYERS\n", m->n_layer);
        return -1;
    }

    const gguf_tensor *te = gguf_find_tensor(&m->gguf, "token_embd.weight");
    m->is_q1 = (te && (te->type == GGUF_TYPE_Q1_0 || te->type == GGUF_TYPE_Q1_0_G128)) ? 1 : 0;
    m->is_q2 = (te && te->type == GGUF_TYPE_Q2_0) ? 1 : 0;
    m->token_embd = te ? te->data : NULL;
    m->output_norm = (const float *)find(&m->gguf, "output_norm.weight");
    if (!m->token_embd || !m->output_norm) {
        fprintf(stderr, "model_qwen3: missing token_embd.weight or output_norm.weight\n");
        return -1;
    }

    char name[GGUF_MAX_NAME];
    for (int i = 0; i < m->n_layer; i++) {
        qwen3_layer *l = &m->layers[i];
#define GET(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, i); \
            l->field = find(&m->gguf, name); \
            if (!l->field) { fprintf(stderr, "model_qwen3: missing tensor %s\n", name); return -1; } \
        } while (0)
        GET(attn_norm, "blk.%d.attn_norm.weight");
        GET(attn_q, "blk.%d.attn_q.weight");
        GET(attn_k, "blk.%d.attn_k.weight");
        GET(attn_v, "blk.%d.attn_v.weight");
        GET(attn_q_norm, "blk.%d.attn_q_norm.weight");
        GET(attn_k_norm, "blk.%d.attn_k_norm.weight");
        GET(attn_output, "blk.%d.attn_output.weight");
        GET(ffn_norm, "blk.%d.ffn_norm.weight");
        GET(ffn_gate, "blk.%d.ffn_gate.weight");
        GET(ffn_up, "blk.%d.ffn_up.weight");
        GET(ffn_down, "blk.%d.ffn_down.weight");
#undef GET
    }

    return 0;
}

void qwen3_free(qwen3_model *m) {
    gguf_free(&m->gguf);
    memset(m, 0, sizeof(*m));
}
