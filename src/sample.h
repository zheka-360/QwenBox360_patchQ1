#ifndef XLM_SAMPLE_H
#define XLM_SAMPLE_H

#include <stdint.h>

/* Seeds the sampler's PRNG from the console's hardware RNG (getentropy).
 * Call once at startup. */
void sampler_init(void);

/* Picks a token from `logits` (n_vocab floats, modified in place): masks out
 * everything but ordinary word tokens (GGUF token_type 1) and byte-fallback
 * tokens (type 6), except eos_id which stays sampleable so generation can
 * end -- without this, Gemma 3's multimodal control tokens like
 * <start_of_image> (type 4, "user defined") can and do get sampled into
 * plain-text output. Then applies a repetition penalty against the last
 * n_recent tokens, temperature scaling, and samples from the top_k
 * remaining candidates. Plain greedy argmax loops a small model like this
 * into "000000..."-style repetition on any prompt it has little to say
 * about; this is the standard fix. */
int32_t sample_token(float *logits, int n_vocab, const int32_t *token_types, int32_t eos_id,
                      const int32_t *recent_tokens, int n_recent,
                      float temperature, float repetition_penalty, int top_k);

#endif
