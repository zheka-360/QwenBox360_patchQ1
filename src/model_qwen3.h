#ifndef XLM_MODEL_QWEN3_H
#define XLM_MODEL_QWEN3_H

#include "gguf.h"

#define Q3_MAX_LAYERS 40

/* Qwen3's transformer block is a plain pre-norm transformer -- no Gemma-3-
 * style sandwich norms (no attn_post_norm/ffn_post_norm) and no embedding
 * scaling. All weight matrices below are Q4_0; norms are F32. */
typedef struct {
    const float *attn_norm;
    const void  *attn_q;          /* Q4_0 (n_embd -> n_head*n_embd_head) */
    const void  *attn_k;          /* Q4_0 (n_embd -> n_head_kv*n_embd_head) */
    const void  *attn_v;          /* Q4_0 (n_embd -> n_head_kv*n_embd_head) */
    const float *attn_q_norm;     /* (n_embd_head) */
    const float *attn_k_norm;     /* (n_embd_head) */
    const void  *attn_output;     /* Q4_0 (n_head*n_embd_head -> n_embd) */
    const float *ffn_norm;
    const void  *ffn_gate;        /* Q4_0 (n_embd -> n_ff) */
    const void  *ffn_up;          /* Q4_0 (n_embd -> n_ff) */
    const void  *ffn_down;        /* Q4_0 (n_ff -> n_embd) */
} qwen3_layer;

typedef struct {
    int n_embd;
    int n_layer;
    int n_ff;
    int n_head;
    int n_head_kv;
    int n_embd_head;
    int n_vocab;
    float rms_norm_eps;
    float rope_freq_base;
    float attn_scale; /* 1/sqrt(n_embd_head) */

    const void  *token_embd;  /* Q4_0 or Q1_0 (n_embd -> n_vocab), also the tied lm_head */
    int is_q1;
    int is_q2;
    const float *output_norm;
    qwen3_layer layers[Q3_MAX_LAYERS];

    gguf_model gguf;
} qwen3_model;

int qwen3_from_gguf(qwen3_model *m, gguf_model *gg);
void qwen3_free(qwen3_model *m);

#endif
