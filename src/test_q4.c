#include "gguf.h"
#include "ops.h"
#include <stdio.h>
#include <string.h>

#include "x_array.h"

int main(void) {
    gguf_model m;
    if (gguf_load("/root/models/qwen3-0.6b-ggmlorg-q4_0.gguf", &m) != 0) { fprintf(stderr,"load fail\n"); return 1; }
    const gguf_tensor *t = gguf_find_tensor(&m, "blk.0.attn_k.weight");
    if (!t) { fprintf(stderr,"tensor not found\n"); return 1; }
    printf("tensor dims n_dims=%d dims[0]=%llu dims[1]=%llu type=%u\n", t->n_dims,
           (unsigned long long)t->dims[0], (unsigned long long)t->dims[1], t->type);
    float y[1024];
    matmul_q4_0(y, t->data, x, 1024, 1024);
    printf("y[0] = %.10f (expect 0.2699212051462735)\n", y[0]);
    return 0;
}
