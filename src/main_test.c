#include "gguf.h"
#include "model.h"
#include "infer.h"
#include "tokenizer.h"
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

static int32_t argmax(const float *logits, int n) {
    int32_t best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}

int main(int argc, char **argv) {
    /* Real consoles give titles no usable argv (confirmed: argc 1, empty
     * argv[0], null argv[1]), so the console build's defaults are fixed
     * paths/values; argv still works for the host-side native test. */
#ifdef XLM_CONSOLE
    const char *model_path = "game:\\gemma-3-270m-Q8_0.gguf";
    const char *prompt = "The capital of France is";
    int n_new = 12;
#else
    const char *model_path = argc > 1 ? argv[1] : "/root/models/gemma-3-270m-Q8_0.gguf";
    const char *prompt = argc > 2 ? argv[2] : "The capital of France is";
    int n_new = argc > 3 ? atoi(argv[3]) : 20;
#endif

    gguf_model gg;
    fprintf(stderr, "loading %s ...\n", model_path);
    if (gguf_load(model_path, &gg) != 0) { fprintf(stderr, "load failed\n"); return 1; }

    gemma3_model m;
    if (gemma3_from_gguf(&m, &gg) != 0) { fprintf(stderr, "model wiring failed\n"); return 1; }
    fprintf(stderr, "model: n_embd=%d n_layer=%d n_ff=%d n_head=%d n_head_kv=%d n_embd_head=%d n_vocab=%d\n",
            m.n_embd, m.n_layer, m.n_ff, m.n_head, m.n_head_kv, m.n_embd_head, m.n_vocab);

    kv_cache cache;
    if (kv_cache_init(&cache, &m) != 0) { fprintf(stderr, "kv cache alloc failed\n"); return 1; }
    if (threadpool_init() != 0) { fprintf(stderr, "threadpool init failed\n"); return 1; }
    sampler_init();
    ops_simd_selftest();

    int32_t ids[256];
    int n_prompt = tokenize_encode(&m.gguf, prompt, ids, 256);
    if (n_prompt < 0) { fprintf(stderr, "prompt too long\n"); return 1; }

    fprintf(stderr, "prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt; i++) fprintf(stderr, " %d", ids[i]);
    fprintf(stderr, "\n");

    float *logits = (float *)malloc(sizeof(float) * m.n_vocab);
    int pos = 0;
    double t0 = now_secs();

    /* prime the KV cache on the prompt */
    for (; pos < n_prompt; pos++) {
        gemma3_forward(&m, &cache, ids[pos], pos, logits);
    }

    printf("%s", prompt);
    fflush(stdout);

    /* 256, not 64: with replies now running to hundreds of tokens, a short
     * window let whole repeated phrases (not just single tokens) fall
     * outside the repetition penalty and loop -- seen for real: the same
     * two sentences recurring verbatim ~70+ tokens apart. */
    int32_t recent[256];
    int n_recent = 0;
    for (int step = 0; step < n_new && pos < MAX_CTX; step++, pos++) {
        int32_t next = sample_token(logits, m.n_vocab, m.gguf.token_types, m.gguf.eos_token_id,
                                     recent, n_recent, 0.8f, 1.3f, 40);
        if (n_recent < 256) recent[n_recent++] = next;
        else { memmove(recent, recent + 1, sizeof(int32_t) * 255); recent[255] = next; }
        char piece[64];
        tokenize_decode_one(&m.gguf, next, piece, sizeof(piece));
        printf("%s", piece);
        fflush(stdout);
        if (next == m.gguf.eos_token_id) break;
        gemma3_forward(&m, &cache, next, pos, logits);
    }
    printf("\n");

    double secs = now_secs() - t0;
    fprintf(stderr, "\n%d tokens in %.2fs (%.2f tok/s)\n", pos, secs, pos / secs);

    free(logits);
    kv_cache_free(&cache);
    gemma3_free(&m);
    return 0;
}
