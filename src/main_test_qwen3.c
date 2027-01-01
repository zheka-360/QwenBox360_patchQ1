#include "gguf.h"
#include "model_qwen3.h"
#include "infer_qwen3.h"
#include "tokenizer_bpe.h"
#include "threadpool.h"
#include "sample.h"
#include "ops.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_secs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Same ChatML + pre-closed <think></think> trick as server_main_qwen3.c's
 * build_chat_prompt -- kept in sync so this test exercises exactly what the
 * server sends. See the comment there for why. */
#define QWEN_IM_START 151644
#define QWEN_IM_END   151645
#define QWEN_THINK_OPEN  151667
#define QWEN_THINK_CLOSE 151668

static int build_chat_prompt(const gguf_model *g, const char *user_text, int32_t *out_ids, int max_ids) {
    int n = 0;
    int32_t tmp[256];
#define PUT(id) do { if (n >= max_ids) return -1; out_ids[n++] = (id); } while (0)
#define PUT_TEXT(str) do { \
        int tn = bpe_tokenize_encode_raw(g, (str), tmp, 256); \
        if (tn < 0) return -1; \
        for (int i = 0; i < tn; i++) PUT(tmp[i]); \
    } while (0)
    PUT(QWEN_IM_START); PUT_TEXT("user\n"); PUT_TEXT(user_text); PUT(QWEN_IM_END);
    PUT_TEXT("\n"); PUT(QWEN_IM_START); PUT_TEXT("assistant\n");
    PUT(QWEN_THINK_OPEN); PUT_TEXT("\n\n"); PUT(QWEN_THINK_CLOSE); PUT_TEXT("\n\n");
#undef PUT
#undef PUT_TEXT
    return n;
}

int main(int argc, char **argv) {
#ifdef XLM_CONSOLE
    const char *model_path = "game:\\bonsai-1.7b-q1_0.gguf";
    {
        FILE *probe = fopen(model_path, "rb");
        if (probe) fclose(probe);
        else model_path = "game:\\qwen3-0.6b-q4_0.gguf";
    }
    const char *prompt = "What is the capital of Austria?";
    int n_new = 20;
#else
    const char *model_path = argc > 1 ? argv[1] : "/root/models/qwen3-0.6b-ggmlorg-q4_0.gguf";
    const char *prompt = argc > 2 ? argv[2] : "What is the capital of Austria?";
    int n_new = argc > 3 ? atoi(argv[3]) : 20;
#endif

    gguf_model gg;
    fprintf(stderr, "loading %s ...\n", model_path);
    if (gguf_load(model_path, &gg) != 0) { fprintf(stderr, "load failed\n"); return 1; }

    qwen3_model m;
    if (qwen3_from_gguf(&m, &gg) != 0) { fprintf(stderr, "model wiring failed\n"); return 1; }
    fprintf(stderr, "model: n_embd=%d n_layer=%d n_ff=%d n_head=%d n_head_kv=%d n_embd_head=%d n_vocab=%d\n",
            m.n_embd, m.n_layer, m.n_ff, m.n_head, m.n_head_kv, m.n_embd_head, m.n_vocab);

    qwen3_kv_cache cache;
    if (qwen3_kv_cache_init(&cache, &m) != 0) { fprintf(stderr, "kv cache alloc failed\n"); return 1; }
    if (threadpool_init() != 0) { fprintf(stderr, "threadpool init failed\n"); return 1; }
    sampler_init();
    ops_simd_selftest();

    int32_t ids[256];
    int n_prompt = build_chat_prompt(&m.gguf, prompt, ids, 256);
    if (n_prompt < 0) { fprintf(stderr, "prompt too long\n"); return 1; }

    fprintf(stderr, "prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt; i++) fprintf(stderr, " %d", ids[i]);
    fprintf(stderr, "\n");

    float *logits = (float *)malloc(sizeof(float) * (size_t)m.n_vocab);
    int pos = 0;
    double t0 = now_secs();

    for (; pos < n_prompt; pos++) {
        qwen3_forward(&m, &cache, ids[pos], pos, logits);
    }

    printf("%s", prompt);
    fflush(stdout);

    /* 256, not 64: with replies now running to hundreds of tokens, a short
     * window let whole repeated phrases (not just single tokens) fall
     * outside the repetition penalty and loop -- seen for real: the same
     * two sentences recurring verbatim ~70+ tokens apart. */
    int32_t recent[256];
    int n_recent = 0;
    for (int step = 0; step < n_new && pos < Q3_MAX_CTX; step++, pos++) {
        int32_t next = sample_token(logits, m.n_vocab, m.gguf.token_types, m.gguf.eos_token_id,
                                     recent, n_recent, m.is_q1 ? 0.7f : 0.8f, m.is_q1 ? 1.25f : 1.3f, m.is_q1 ? 20 : 40);
        if (n_recent < 256) recent[n_recent++] = next;
        else { memmove(recent, recent + 1, sizeof(int32_t) * 255); recent[255] = next; }
        char piece[64];
        bpe_tokenize_decode_one(&m.gguf, next, piece, sizeof(piece));
        printf("%s", piece);
        fflush(stdout);
        if (next == m.gguf.eos_token_id) break;
        qwen3_forward(&m, &cache, next, pos, logits);
    }
    printf("\n");

    double secs = now_secs() - t0;
    fprintf(stderr, "\n%d tokens in %.2fs (%.2f tok/s)\n", pos, secs, pos / secs);

    free(logits);
    qwen3_kv_cache_free(&cache);
    qwen3_free(&m);
    return 0;
}
