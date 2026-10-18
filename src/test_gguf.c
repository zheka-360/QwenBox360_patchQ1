#include "gguf.h"
#include <stdio.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/root/models/gemma-3-270m-Q8_0.gguf";
    gguf_model m;
    if (gguf_load(path, &m) != 0) {
        fprintf(stderr, "load failed\n");
        return 1;
    }

    printf("n_tensors=%u n_tokens=%u\n", m.n_tensors, m.n_tokens);
    printf("context_length=%u embedding_length=%u block_count=%u ffn_length=%u\n",
           m.context_length, m.embedding_length, m.block_count, m.feed_forward_length);
    printf("head_count=%u head_count_kv=%u key_length=%u value_length=%u sliding_window=%u\n",
           m.head_count, m.head_count_kv, m.key_length, m.value_length, m.sliding_window);
    printf("rms_norm_eps=%g rope_freq_base=%g\n", m.rms_norm_eps, m.rope_freq_base);
    printf("bos=%d eos=%d unk=%d pad=%d\n", m.bos_token_id, m.eos_token_id, m.unknown_token_id, m.padding_token_id);

    const gguf_tensor *norm = gguf_find_tensor(&m, "output_norm.weight");
    if (!norm) { fprintf(stderr, "output_norm.weight not found\n"); return 1; }
    float *nv = (float *)norm->data;
    printf("output_norm.weight first 8: %g %g %g %g %g %g %g %g\n",
           nv[0], nv[1], nv[2], nv[3], nv[4], nv[5], nv[6], nv[7]);

    const gguf_tensor *emb = gguf_find_tensor(&m, "token_embd.weight");
    if (!emb) { fprintf(stderr, "token_embd.weight not found\n"); return 1; }
    unsigned char *eb = (unsigned char *)emb->data;
    unsigned short scale_raw; __builtin_memcpy(&scale_raw, eb, 2);
    signed char *qs = (signed char *)(eb + 2);
    printf("token_embd.weight block0 scale_raw=0x%04x first 8 int8: %d %d %d %d %d %d %d %d\n",
           scale_raw, qs[0], qs[1], qs[2], qs[3], qs[4], qs[5], qs[6], qs[7]);

    printf("sample tokens: '%s' '%s' '%s'\n", m.token_strings[0], m.token_strings[1], m.token_strings[2]);

    gguf_free(&m);
    printf("OK\n");
    return 0;
}
