#ifndef XLM_MODEL_H
#define XLM_MODEL_H

#include "gguf.h"

#define MAX_LAYERS 32

typedef struct {
    const float *attn_norm;       /* (n_embd) */
    const void  *attn_q;          /* Q8_0 (n_embd -> n_head*n_embd_head) */
    const void  *attn_k;          /* Q8_0 (n_embd -> n_head_kv*n_embd_head) */
    const void  *attn_v;          /* Q8_0 (n_embd -> n_head_kv*n_embd_head) */
    const float *attn_q_norm;     /* (n_embd_head) */
    const float *attn_k_norm;     /* (n_embd_head) */
    const void  *attn_output;     /* Q8_0 (n_head*n_embd_head -> n_embd) */
    const float *attn_post_norm;  /* (n_embd) */
    const float *ffn_norm;        /* (n_embd) */
    const void  *ffn_gate;        /* Q8_0 (n_embd -> n_ff) */
    const void  *ffn_up;          /* Q8_0 (n_embd -> n_ff) */
    const void  *ffn_down;        /* Q8_0 (n_ff -> n_embd) */
    const float *ffn_post_norm;   /* (n_embd) */
} gemma3_layer;

typedef struct {
    /* hyperparameters */
    int n_embd;
    int n_layer;
    int n_ff;
    int n_head;
    int n_head_kv;
    int n_embd_head;   /* key_length == value_length */
    int n_vocab;
    float rms_norm_eps;
    float rope_freq_base;
    float attn_scale;  /* 1/sqrt(n_embd_head) for non-27B models */

    const void  *token_embd;  /* Q8_0 (n_embd -> n_vocab), also used as tied lm_head */
    const float *output_norm; /* (n_embd) */
    gemma3_layer layers[MAX_LAYERS];

    gguf_model gguf; /* owns all the backing storage above */
} gemma3_model;

/* Wires up a gemma3_model's pointers into an already-loaded gguf_model.
 * Returns 0 on success. Takes ownership of gg (freed by gemma3_free). */
int gemma3_from_gguf(gemma3_model *m, gguf_model *gg);

void gemma3_free(gemma3_model *m);

#endif
