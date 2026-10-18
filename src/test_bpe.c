#include "gguf.h"
#include "tokenizer_bpe.h"
#include <stdio.h>

int main(int argc, char **argv) {
    const char *path = argc > 1 ? argv[1] : "/root/models/qwen3-0.6b-ggmlorg-q4_0.gguf";
    const char *text = argc > 2 ? argv[2] : "The capital of Austria is Vienna";

    gguf_model g;
    if (gguf_load(path, &g) != 0) { fprintf(stderr, "load failed\n"); return 1; }
    printf("n_tokens=%u n_merges=%u\n", g.n_tokens, g.n_merges);

    int32_t ids[256];
    int n = bpe_tokenize_encode(&g, text, ids, 256);
    printf("n=%d ids:", n);
    for (int i = 0; i < n; i++) printf(" %d", ids[i]);
    printf("\n");

    for (int i = 0; i < n; i++) {
        char piece[64];
        bpe_tokenize_decode_one(&g, ids[i], piece, sizeof(piece));
        printf("[%s]", piece);
    }
    printf("\n");

    gguf_free(&g);
    return 0;
}
