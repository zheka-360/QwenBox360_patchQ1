/* Minimal GGUF reader for Gemma-3-style models, with explicit byte-swap support
 * for big-endian targets (Xbox 360 / PowerPC). Only the two tensor types Gemma 3
 * 270M actually uses are supported: F32 and Q8_0. No external dependencies beyond
 * the C standard library (fopen/fread/malloc), so it builds under newlib as-is. */
#ifndef XLM_GGUF_H
#define XLM_GGUF_H

#include <stddef.h>
#include <stdint.h>

#define GGUF_MAX_NAME 128
#define GGUF_MAX_TENSORS 512
#define GGUF_MAX_DIMS 4

typedef enum {
    GGUF_TYPE_F32 = 0,
    GGUF_TYPE_Q4_0 = 2,
    GGUF_TYPE_Q8_0 = 8,
    GGUF_TYPE_Q2_0 = 10,
    GGUF_TYPE_Q1_0 = 41,
    GGUF_TYPE_Q1_0_G128 = 143,
} gguf_tensor_type;

typedef struct {
    char name[GGUF_MAX_NAME];
    int n_dims;
    uint64_t dims[GGUF_MAX_DIMS];
    uint32_t type;
    uint64_t offset;    /* relative to data section start */
    uint64_t n_elements;
    uint64_t n_bytes;   /* on-disk size, per ggml block layout */
    void *data;         /* host-native, byte-swap-corrected, malloc'd */
} gguf_tensor;

typedef struct {
    /* Hyperparameters pulled out of the KV store (gemma3.*). */
    uint32_t context_length;
    uint32_t embedding_length;
    uint32_t block_count;
    uint32_t feed_forward_length;
    uint32_t head_count;
    uint32_t head_count_kv;
    uint32_t key_length;
    uint32_t value_length;
    uint32_t sliding_window;
    float rms_norm_eps;
    float rope_freq_base;

    /* Tokenizer vocab, parallel arrays of length n_tokens. */
    char **token_strings;
    float *token_scores;
    int32_t *token_types;
    uint32_t n_tokens;

    /* BPE merge rules (GPT2/Qwen-style tokenizers), in priority order --
     * index is the merge's rank, lower merges first. Each entry is "A B"
     * (the two symbol strings joined by one space), as GGUF stores them. */
    char **merges;
    uint32_t n_merges;
    int32_t bos_token_id;
    int32_t eos_token_id;
    int32_t unknown_token_id;
    int32_t padding_token_id;

    gguf_tensor tensors[GGUF_MAX_TENSORS];
    uint32_t n_tensors;
} gguf_model;

/* Loads and fully byte-swap-corrects a GGUF file into host-native memory.
 * Returns 0 on success, nonzero (with a message on stderr) on failure. */
int gguf_load(const char *path, gguf_model *out);

/* Finds a tensor by exact name, or NULL. */
const gguf_tensor *gguf_find_tensor(const gguf_model *m, const char *name);

void gguf_free(gguf_model *m);

#endif
