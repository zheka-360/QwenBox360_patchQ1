#include "infer_qwen3.h"
#include "ops.h"
#include "threadpool.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *alloc_aligned_floats(int n);
static void free_aligned(void *p);

int qwen3_kv_cache_init(qwen3_kv_cache *c, const qwen3_model *m) {
    c->n_layer = m->n_layer;
    c->kv_width = m->n_head_kv * m->n_embd_head;
    /* fp16 storage (half the memory of float32) is what makes Q3_MAX_CTX=384
     * fit; read back through fp16_to_f32 in attn_head_fn below, so there's
     * no VMX128 alignment requirement on this buffer itself. */
    size_t n = (size_t)m->n_layer * Q3_MAX_CTX * c->kv_width;
    c->k = (uint16_t *)calloc(n, sizeof(uint16_t));
    c->v = (uint16_t *)calloc(n, sizeof(uint16_t));
    return (c->k && c->v) ? 0 : -1;
}

void qwen3_kv_cache_free(qwen3_kv_cache *c) {
    free(c->k); free(c->v);
    c->k = c->v = NULL;
}

static uint16_t *kv_slot(uint16_t *base, int kv_width, int layer, int pos) {
    return base + ((size_t)layer * Q3_MAX_CTX + pos) * kv_width;
}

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

#define Q4_0_BLOCK_ELEMS 32
#define Q4_0_BLOCK_BYTES 18

/* Scratch buffers used to be malloc'd and freed on every single call -- 12
 * allocations and frees per token, thousands of times per reply. On a
 * console already down to a few MB free that churn visibly fragmented the
 * heap and tanked throughput (0.17 tok/s, far below what the matmul cost
 * alone predicts). The model's dimensions are fixed for the process's whole
 * life, so these are allocated once and reused -- faster and it stops
 * eating into the already-tight memory budget call after call. */
typedef struct {
    int inited;
    float *x, *normed, *Q, *K, *V, *attn_concat, *attn_proj, *normed2, *gate, *up, *h_ffn, *down, *scores;
} qwen3_scratch;

static qwen3_scratch g_scratch;

static void ensure_scratch(const qwen3_model *m) {
    if (g_scratch.inited) return;
    int n_embd = m->n_embd, n_ff = m->n_ff;
    int qdim = m->n_head * m->n_embd_head;
    int kvdim = m->n_head_kv * m->n_embd_head;
    g_scratch.x = alloc_aligned_floats(n_embd);
    g_scratch.normed = alloc_aligned_floats(n_embd);
    g_scratch.Q = alloc_aligned_floats(qdim);
    g_scratch.K = alloc_aligned_floats(kvdim);
    g_scratch.V = alloc_aligned_floats(kvdim);
    g_scratch.attn_concat = alloc_aligned_floats(qdim);
    g_scratch.attn_proj = alloc_aligned_floats(n_embd);
    g_scratch.normed2 = alloc_aligned_floats(n_embd);
    g_scratch.gate = alloc_aligned_floats(n_ff);
    g_scratch.up = alloc_aligned_floats(n_ff);
    g_scratch.h_ffn = alloc_aligned_floats(n_ff);
    g_scratch.down = (float *)malloc(sizeof(float) * (size_t)n_embd);
    g_scratch.scores = (float *)malloc(sizeof(float) * Q3_MAX_CTX);
    g_scratch.inited = 1;
}

/* The n_head attention heads are fully independent of each other (each only
 * reads its own slice of Q and its KV-group's cache rows, and writes a
 * disjoint slice of attn_concat), so they're farmed out across the thread
 * pool exactly like the matmuls -- previously this loop ran in just the
 * calling thread while the other lanes sat idle between matmul calls. */
typedef struct {
    qwen3_kv_cache *c;
    float *Q, *attn_concat;
    int kvdim, dh, group, il, pos;
} attn_heads_ctx;

/* dh is at most 128 here (Qwen3's n_embd_head); 128 floats is comfortably
 * stack-safe and keeps the fp16->float32 unpack local to each head's own
 * stack frame, no extra heap traffic. */
#define Q3_MAX_DH 128

static void attn_head_fn(void *ctx_, int h_begin, int h_end) {
    attn_heads_ctx *a = (attn_heads_ctx *)ctx_;
    float local_scores[Q3_MAX_CTX] __attribute__((aligned(16))); /* softmax's SIMD path needs this */
    float kf[Q3_MAX_DH] __attribute__((aligned(16)));
    float vf[Q3_MAX_DH] __attribute__((aligned(16)));
    for (int h = h_begin; h < h_end; h++) {
        int kvh = h / a->group;
        float *qh = a->Q + (size_t)h * a->dh;
        for (int p = 0; p <= a->pos; p++) {
            const uint16_t *kp = kv_slot(a->c->k, a->kvdim, a->il, p) + (size_t)kvh * a->dh;
            for (int i = 0; i < a->dh; i++) kf[i] = fp16_to_f32(kp[i]);
            local_scores[p] = vec_dot(qh, kf, a->dh);
        }
        softmax(local_scores, a->pos + 1);
        float *oh = a->attn_concat + (size_t)h * a->dh;
        memset(oh, 0, sizeof(float) * (size_t)a->dh);
        for (int p = 0; p <= a->pos; p++) {
            const uint16_t *vp = kv_slot(a->c->v, a->kvdim, a->il, p) + (size_t)kvh * a->dh;
            for (int i = 0; i < a->dh; i++) vf[i] = fp16_to_f32(vp[i]);
            vec_mac(oh, vf, local_scores[p], a->dh);
        }
    }
}

void qwen3_forward(const qwen3_model *m, qwen3_kv_cache *c, int32_t token_id, int pos, float *logits) {
    const int n_embd = m->n_embd;
    const int n_ff = m->n_ff;
    const int n_head = m->n_head;
    const int n_head_kv = m->n_head_kv;
    const int dh = m->n_embd_head;
    const int qdim = n_head * dh;
    const int kvdim = n_head_kv * dh;
    const int group = n_head / n_head_kv; /* Q heads sharing each KV head */

    ensure_scratch(m);
    float *x = g_scratch.x, *normed = g_scratch.normed, *Q = g_scratch.Q, *K = g_scratch.K, *V = g_scratch.V;
    float *attn_concat = g_scratch.attn_concat, *attn_proj = g_scratch.attn_proj, *normed2 = g_scratch.normed2;
    float *gate = g_scratch.gate, *up = g_scratch.up, *h_ffn = g_scratch.h_ffn;
    float *down = g_scratch.down, *scores = g_scratch.scores;

    if (m->is_q1) {
        const uint8_t *base = (const uint8_t *)m->token_embd;
        int n_blocks = n_embd / 128;
        size_t row_bytes = (size_t)n_blocks * 18;
        const uint8_t *row = base + (size_t)token_id * row_bytes;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw; memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                for (int k = 0; k < 8; k++) {
                    x[b * 128 + j * 8 + k] = ((byte >> k) & 1) ? d : -d;
                }
            }
        }
        
        } else if (m->is_q2) {
        const uint8_t *base = (const uint8_t *)m->token_embd;
        int n_blocks = n_embd / 64;
        size_t row_bytes = (size_t)n_blocks * 18;
        const uint8_t *row = base + (size_t)token_id * row_bytes;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw; memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            for (int j = 0; j < 16; j++) {
                uint8_t byte = qs[j];
                x[b * 64 + j * 4 + 0] = (float)((byte & 3) - 1) * d;
                x[b * 64 + j * 4 + 1] = (float)(((byte >> 2) & 3) - 1) * d;
                x[b * 64 + j * 4 + 2] = (float)(((byte >> 4) & 3) - 1) * d;
                x[b * 64 + j * 4 + 3] = (float)(((byte >> 6) & 3) - 1) * d;
            }
        }
    } else {

        const uint8_t *base = (const uint8_t *)m->token_embd;
        int n_blocks = n_embd / Q4_0_BLOCK_ELEMS;
        size_t row_bytes = (size_t)n_blocks * Q4_0_BLOCK_BYTES;
        const uint8_t *row = base + (size_t)token_id * row_bytes;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * Q4_0_BLOCK_BYTES;
            uint16_t scale_raw; memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            for (int j = 0; j < 16; j++) {
                int x0 = (qs[j] & 0x0F) - 8;
                int x1 = (qs[j] >> 4) - 8;
                x[b * 32 + j] = (float)x0 * d;
                x[b * 32 + j + 16] = (float)x1 * d;
            }
        }
    }

    for (int il = 0; il < m->n_layer; il++) {
        const qwen3_layer *l = &m->layers[il];

        rmsnorm(normed, x, l->attn_norm, n_embd, m->rms_norm_eps);

        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(Q, l->attn_q, normed, n_embd, qdim);
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(K, l->attn_k, normed, n_embd, kvdim);
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(V, l->attn_v, normed, n_embd, kvdim);


                for (int h = 0; h < n_head; h++) {
            float *qh = Q + (size_t)h * dh;
            if (l->attn_q_norm) rmsnorm(qh, qh, l->attn_q_norm, dh, m->rms_norm_eps);
            rope_neox(qh, dh, pos, m->rope_freq_base);
            elemwise_scale(qh, qh, m->attn_scale, dh);
        }
        for (int h = 0; h < n_head_kv; h++) {
            float *kh = K + (size_t)h * dh;
            if (l->attn_k_norm) rmsnorm(kh, kh, l->attn_k_norm, dh, m->rms_norm_eps);
            rope_neox(kh, dh, pos, m->rope_freq_base);
        }

        {
            uint16_t *kdst = kv_slot(c->k, kvdim, il, pos);
            uint16_t *vdst = kv_slot(c->v, kvdim, il, pos);
            for (int i = 0; i < kvdim; i++) kdst[i] = f32_to_fp16(K[i]);
            for (int i = 0; i < kvdim; i++) vdst[i] = f32_to_fp16(V[i]);
        }

        /* Measured slower than plain serial on real hardware (1.40 -> 1.33
         * tok/s): threadpool_parallel_for's mutex/condvar round trip, paid
         * 28 times a token (once per layer) on top of the matmuls' own,
         * costs more on Xenon's weak cores than splitting this comparatively
         * small per-head loop saves. Kept serial; attn_head_fn/attn_heads_ctx
         * stay defined in case a longer context ever tips the balance. */
        {
            attn_heads_ctx actx = { c, Q, attn_concat, kvdim, dh, group, il, pos };
            attn_head_fn(&actx, 0, n_head);
        }
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(attn_proj, l->attn_output, attn_concat, qdim, n_embd);
        elemwise_add(x, x, attn_proj, n_embd); /* plain residual, no post-attn norm */

        rmsnorm(normed2, x, l->ffn_norm, n_embd, m->rms_norm_eps);
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(gate, l->ffn_gate, normed2, n_embd, n_ff);
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(up, l->ffn_up, normed2, n_embd, n_ff);
        silu(gate, gate, n_ff);
        elemwise_mul(h_ffn, gate, up, n_ff);
        (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(down, l->ffn_down, h_ffn, n_ff, n_embd);
        elemwise_add(x, x, down, n_embd); /* plain residual, no post-ffn norm */
    }

    rmsnorm(x, x, m->output_norm, n_embd, m->rms_norm_eps);
    (m->is_q1 ? matmul_q1_0_mt : (m->is_q2 ? matmul_q2_0_mt : matmul_q4_0_mt))(logits, m->token_embd, x, n_embd, m->n_vocab);
}
