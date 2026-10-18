#include "sample.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

extern int getentropy(void *buffer, size_t length_bytes);

void sampler_init(void) {
    unsigned seed = 0;
    if (getentropy(&seed, sizeof(seed)) != 0) seed = 0x9E3779B9u; /* fallback: a fixed but non-zero seed */
    srand(seed);
}

static float randf(void) {
    return (float)rand() / ((float)RAND_MAX + 1.0f);
}

typedef struct { float logit; int32_t id; } cand;

int32_t sample_token(float *logits, int n_vocab, const int32_t *token_types, int32_t eos_id,
                      const int32_t *recent_tokens, int n_recent,
                      float temperature, float repetition_penalty, int top_k) {
    if (token_types) {
        for (int i = 0; i < n_vocab; i++) {
            if (i == eos_id) continue;
            int32_t t = token_types[i];
            if (t != 1 && t != 6) logits[i] = -1e30f; /* not NORMAL or BYTE: mask it out */
        }
    }

    for (int i = 0; i < n_recent; i++) {
        int32_t id = recent_tokens[i];
        if (id < 0 || id >= n_vocab) continue;
        if (logits[id] > 0) logits[id] /= repetition_penalty;
        else logits[id] *= repetition_penalty;
    }

    if (temperature > 0.0f && temperature != 1.0f) {
        float inv_t = 1.0f / temperature;
        for (int i = 0; i < n_vocab; i++) logits[i] *= inv_t;
    }

    /* Running top-k: keep the k largest logits seen so far, smallest of the
     * kept set at index 0 so a worse candidate is rejected in O(1). */
    if (top_k <= 0 || top_k > n_vocab) top_k = n_vocab;
    cand *top = (cand *)malloc(sizeof(cand) * (size_t)top_k);
    int have = 0;
    int min_idx = 0;

    for (int i = 0; i < n_vocab; i++) {
        float v = logits[i];
        if (have < top_k) {
            top[have].logit = v;
            top[have].id = i;
            have++;
            if (have == top_k) {
                min_idx = 0;
                for (int j = 1; j < top_k; j++) if (top[j].logit < top[min_idx].logit) min_idx = j;
            }
        } else if (v > top[min_idx].logit) {
            top[min_idx].logit = v;
            top[min_idx].id = i;
            min_idx = 0;
            for (int j = 1; j < top_k; j++) if (top[j].logit < top[min_idx].logit) min_idx = j;
        }
    }

    float max = top[0].logit;
    for (int j = 1; j < have; j++) if (top[j].logit > max) max = top[j].logit;
    float sum = 0.0f;
    for (int j = 0; j < have; j++) { top[j].logit = expf(top[j].logit - max); sum += top[j].logit; }

    float r = randf() * sum;
    int32_t chosen = top[have - 1].id;
    float acc = 0.0f;
    for (int j = 0; j < have; j++) {
        acc += top[j].logit;
        if (r <= acc) { chosen = top[j].id; break; }
    }

    free(top);
    return chosen;
}
