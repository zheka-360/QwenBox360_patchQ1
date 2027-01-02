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

        size_t row_bytes_embd = m->is_q1 ? ((size_t)(m->n_embd / 128) * 18)
                          : m->is_q2 ? ((size_t)(m->n_embd / 32) * 10)
                                     : ((size_t)(m->n_embd / 32) * 18);
    size_t qdim_rows  = (size_t)m->n_head * (size_t)m->n_embd_head;
    size_t kvdim_rows = (size_t)m->n_head_kv * (size_t)m->n_embd_head;

    char name[GGUF_MAX_NAME];
    for (int i = 0; i < m->n_layer; i++) {
        qwen3_layer *l = &m->layers[i];
#define GET_REQ(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, i); \
            l->field = find(&m->gguf, name); \
            if (!l->field) { \
                fprintf(stderr, "model_qwen3: missing tensor %s\n", name); \
                for (uint32_t ti = 0; ti < m->gguf.n_tensors; ti++) { \
                    if (strncmp(m->gguf.tensors[ti].name, "blk.0.", 6) == 0) \
                        fprintf(stderr, "  available: %s\n", m->gguf.tensors[ti].name); \
                } \
                return -1; \
            } \
        } while (0)
#define GET_OPT(field, fmt) do { \
            snprintf(name, sizeof(name), fmt, i); \
            l->field = find(&m->gguf, name); \
        } while (0)

        GET_REQ(attn_norm, "blk.%d.attn_norm.weight");

        GET_OPT(attn_q, "blk.%d.attn_q.weight");
        GET_OPT(attn_k, "blk.%d.attn_k.weight");
        GET_OPT(attn_v, "blk.%d.attn_v.weight");
        if (!l->attn_q || !l->attn_k || !l->attn_v) {
            snprintf(name, sizeof(name), "blk.%d.attn_qkv.weight", i);
            const uint8_t *qkv = (const uint8_t *)find(&m->gguf, name);
            if (!qkv) {
                fprintf(stderr, "model_qwen3: missing blk.%d.attn_q or attn_qkv\n", i);
                for (uint32_t ti = 0; ti < m->gguf.n_tensors; ti++) { \
                    if (strncmp(m->gguf.tensors[ti].name, "blk.0.", 6) == 0) \
                        fprintf(stderr, "  available: %s\n", m->gguf.tensors[ti].name); \
                }
                return -1;
            }
            l->attn_q = qkv;
            l->attn_k = qkv + qdim_rows * row_bytes_embd;
            l->attn_v = qkv + (qdim_rows + kvdim_rows) * row_bytes_embd;
        }

        GET_OPT(attn_q_norm, "blk.%d.attn_q_norm.weight");
        GET_OPT(attn_k_norm, "blk.%d.attn_k_norm.weight");

        GET_REQ(attn_output, "blk.%d.attn_output.weight");
        GET_REQ(ffn_norm, "blk.%d.ffn_norm.weight");

        GET_OPT(ffn_gate, "blk.%d.ffn_gate.weight");
        GET_OPT(ffn_up, "blk.%d.ffn_up.weight");
        if (!l->ffn_gate || !l->ffn_up) {
            snprintf(name, sizeof(name), "blk.%d.ffn_gate_up.weight", i);
            const uint8_t *gu = (const uint8_t *)find(&m->gguf, name);
            if (!gu) {
                fprintf(stderr, "model_qwen3: missing blk.%d.ffn_gate or ffn_gate_up\n", i);
                return -1;
            }
            l->ffn_gate = gu;
            l->ffn_up   = gu + (size_t)m->n_ff * row_bytes_embd;
        }

        GET_REQ(ffn_down, "blk.%d.ffn_down.weight");
#undef GET_REQ
#undef GET_OPT
    }

    return 0;
}

void qwen3_free(qwen3_model *m) {
    if (!m) return;
    gguf_free(&m->gguf);
    memset(m, 0, sizeof(*m));
}
