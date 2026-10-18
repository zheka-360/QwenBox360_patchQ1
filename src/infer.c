#include "infer.h"
#include "ops.h"
#include "threadpool.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *alloc_aligned_floats(int n);
static void free_aligned(void *p);

int kv_cache_init(kv_cache *c, const gemma3_model *m) {
    c->n_layer = m->n_layer;
    c->n_embd_head = m->n_embd_head;
    /* 16-byte aligned (not calloc) so vec_dot/vec_mac can vec_ld straight
     * out of cache slots; n_embd_head is always a multiple of 4. */
    size_t n = (size_t)m->n_layer * MAX_CTX * m->n_embd_head;
    c->k = alloc_aligned_floats((int)n);
    c->v = alloc_aligned_floats((int)n);
    if (c->k) memset(c->k, 0, n * sizeof(float));
    if (c->v) memset(c->v, 0, n * sizeof(float));
    return (c->k && c->v) ? 0 : -1;
}

void kv_cache_free(kv_cache *c) {
    free_aligned(c->k); free_aligned(c->v);
    c->k = c->v = NULL;
}

static float *kv_slot(float *base, int n_embd_head, int layer, int pos) {
    return base + ((size_t)layer * MAX_CTX + pos) * n_embd_head;
}

/* 16-byte-aligned so the VMX128 matmul kernel (ops.c) can vec_ld straight
 * out of these buffers when it's active; harmless overhead otherwise.
 * newlib here has no posix_memalign, so this does it by hand: over-allocate,
 * round up, and stash the real malloc'd pointer just before the aligned
 * address for free_aligned() to recover. Must be freed with free_aligned(),
 * not plain free(). */
static float *alloc_aligned_floats(int n) {
    size_t bytes = sizeof(float) * (size_t)n;
    void *raw = malloc(bytes + 16 + sizeof(void *));
    if (!raw) return NULL;
    uintptr_t aligned = ((uintptr_t)raw + sizeof(void *) + 15) & ~(uintptr_t)15;
    ((void **)aligned)[-1] = raw;
    return (float *)aligned;
}

static void free_aligned(void *p) {
    if (!p) return;
    free(((void **)p)[-1]);
}

/* Allocated once and reused across calls instead of malloc/free per token
 * (same fix as Qwen3's: per-token churn of a dozen allocations visibly
 * fragmented the heap and cost real throughput on a console already short
 * on free memory). */
typedef struct {
    int inited;
    float *x, *normed, *Q, *K, *V, *attn_concat, *attn_proj, *sa_out, *normed2, *gate, *up, *h_ffn, *down, *scores;
} gemma3_scratch;

static gemma3_scratch g_scratch;

static void ensure_scratch(const gemma3_model *m) {
    if (g_scratch.inited) return;
    int n_embd = m->n_embd, n_ff = m->n_ff, qdim = m->n_head * m->n_embd_head, dh = m->n_embd_head;
    g_scratch.x = alloc_aligned_floats(n_embd);
    g_scratch.normed = alloc_aligned_floats(n_embd);
    g_scratch.Q = alloc_aligned_floats(qdim);
    g_scratch.K = alloc_aligned_floats(dh);
    g_scratch.V = alloc_aligned_floats(dh);
    g_scratch.attn_concat = alloc_aligned_floats(qdim);
    g_scratch.attn_proj = alloc_aligned_floats(n_embd);
    g_scratch.sa_out = alloc_aligned_floats(n_embd);
    g_scratch.normed2 = alloc_aligned_floats(n_embd);
    g_scratch.gate = alloc_aligned_floats(n_ff);
    g_scratch.up = alloc_aligned_floats(n_ff);
    g_scratch.h_ffn = alloc_aligned_floats(n_ff);
    g_scratch.down = (float *)malloc(sizeof(float) * (size_t)n_embd);
    g_scratch.scores = (float *)malloc(sizeof(float) * MAX_CTX);
    g_scratch.inited = 1;
}

/* Gemma3 has a single KV head (every Q head attends over the same cache
 * rows), so unlike Qwen3's version there's no per-head KV-group offset --
 * otherwise the same reasoning: independent heads, farmed out to the pool
 * instead of running serially in just the calling thread. */
typedef struct {
    kv_cache *c;
    float *Q, *attn_concat;
    int dh, il, pos;
} attn_heads_ctx;

static void attn_head_fn(void *ctx_, int h_begin, int h_end) {
    attn_heads_ctx *a = (attn_heads_ctx *)ctx_;
    float local_scores[MAX_CTX] __attribute__((aligned(16))); /* softmax's SIMD path needs this */
    for (int h = h_begin; h < h_end; h++) {
        float *qh = a->Q + (size_t)h * a->dh;
        for (int p = 0; p <= a->pos; p++) {
            const float *kp = kv_slot(a->c->k, a->dh, a->il, p);
            local_scores[p] = vec_dot(qh, kp, a->dh); /* scale already folded into Q */
        }
        softmax(local_scores, a->pos + 1);
        float *oh = a->attn_concat + (size_t)h * a->dh;
        memset(oh, 0, sizeof(float) * (size_t)a->dh);
        for (int p = 0; p <= a->pos; p++) {
            const float *vp = kv_slot(a->c->v, a->dh, a->il, p);
            vec_mac(oh, vp, local_scores[p], a->dh);
        }
    }
}

void gemma3_forward(const gemma3_model *m, kv_cache *c, int32_t token_id, int pos, float *logits) {
    const int n_embd = m->n_embd;
    const int n_ff = m->n_ff;
    const int n_head = m->n_head;
    const int dh = m->n_embd_head;            /* dim per head */
    const int qdim = n_head * dh;              /* total Q width */

    ensure_scratch(m);
    float *x = g_scratch.x, *normed = g_scratch.normed, *Q = g_scratch.Q, *K = g_scratch.K, *V = g_scratch.V;
    float *attn_concat = g_scratch.attn_concat, *attn_proj = g_scratch.attn_proj, *sa_out = g_scratch.sa_out;
    float *normed2 = g_scratch.normed2, *gate = g_scratch.gate, *up = g_scratch.up, *h_ffn = g_scratch.h_ffn;
    float *down = g_scratch.down, *scores = g_scratch.scores;

    /* 1. embedding lookup (token_embd row = n_embd contiguous f32-after-dequant
     * values; stored Q8_0, so we dequantize that one row directly here). */
    {
        const uint8_t *base = (const uint8_t *)m->token_embd;
        int n_blocks = n_embd / 32;
        size_t row_bytes = (size_t)n_blocks * 34;
        const uint8_t *row = base + (size_t)token_id * row_bytes;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 34;
            uint16_t scale_raw; memcpy(&scale_raw, block, 2);
            float scale = fp16_to_f32(scale_raw);
            const int8_t *qs = (const int8_t *)(block + 2);
            for (int i = 0; i < 32; i++) x[b * 32 + i] = (float)qs[i] * scale;
        }
    }
    elemwise_scale(x, x, sqrtf((float)n_embd), n_embd);

    for (int il = 0; il < m->n_layer; il++) {
        const gemma3_layer *l = &m->layers[il];

        rmsnorm(normed, x, l->attn_norm, n_embd, m->rms_norm_eps);

        matmul_q8_0_mt(Q, l->attn_q, normed, n_embd, qdim);
        matmul_q8_0_mt(K, l->attn_k, normed, n_embd, dh);
        matmul_q8_0_mt(V, l->attn_v, normed, n_embd, dh);

        for (int h = 0; h < n_head; h++) {
            float *qh = Q + (size_t)h * dh;
            rmsnorm(qh, qh, l->attn_q_norm, dh, m->rms_norm_eps);
            rope_neox(qh, dh, pos, m->rope_freq_base);
            elemwise_scale(qh, qh, m->attn_scale, dh);
        }
        rmsnorm(K, K, l->attn_k_norm, dh, m->rms_norm_eps);
        rope_neox(K, dh, pos, m->rope_freq_base);

        memcpy(kv_slot(c->k, dh, il, pos), K, sizeof(float) * dh);
        memcpy(kv_slot(c->v, dh, il, pos), V, sizeof(float) * dh);

        /* Measured slower than plain serial on real hardware (see the same
         * note in infer_qwen3.c): kept serial. */
        {
            attn_heads_ctx actx = { c, Q, attn_concat, dh, il, pos };
            attn_head_fn(&actx, 0, n_head);
        }

        matmul_q8_0_mt(attn_proj, l->attn_output, attn_concat, qdim, n_embd);
        rmsnorm(attn_proj, attn_proj, l->attn_post_norm, n_embd, m->rms_norm_eps);
        elemwise_add(sa_out, x, attn_proj, n_embd);

        rmsnorm(normed2, sa_out, l->ffn_norm, n_embd, m->rms_norm_eps);
        matmul_q8_0_mt(gate, l->ffn_gate, normed2, n_embd, n_ff);
        matmul_q8_0_mt(up, l->ffn_up, normed2, n_embd, n_ff);
        gelu(gate, gate, n_ff);
        elemwise_mul(h_ffn, gate, up, n_ff);
        matmul_q8_0_mt(down, l->ffn_down, h_ffn, n_ff, n_embd);
        rmsnorm(down, down, l->ffn_post_norm, n_embd, m->rms_norm_eps);
        elemwise_add(x, sa_out, down, n_embd);
    }

    rmsnorm(x, x, m->output_norm, n_embd, m->rms_norm_eps);
    matmul_q8_0_mt(logits, m->token_embd, x, n_embd, m->n_vocab);
}
