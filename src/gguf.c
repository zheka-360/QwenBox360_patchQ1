#include "gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define XLM_BIG_ENDIAN 1
#endif
#ifdef XLM_FORCE_BIG_ENDIAN
#define XLM_BIG_ENDIAN 1
#endif

static uint16_t bswap16(uint16_t v) { return (uint16_t)((v >> 8) | (v << 8)); }
static uint32_t bswap32(uint32_t v) {
    return ((v >> 24) & 0xFFu) | ((v >> 8) & 0xFF00u) | ((v << 8) & 0xFF0000u) | ((v << 24) & 0xFF000000u);
}
static uint64_t bswap64(uint64_t v) {
    return ((uint64_t)bswap32((uint32_t)(v & 0xFFFFFFFFu)) << 32) | bswap32((uint32_t)(v >> 32));
}

/* GGUF value type ids, as written in the file. */
enum {
    GT_U8 = 0, GT_I8 = 1, GT_U16 = 2, GT_I16 = 3, GT_U32 = 4, GT_I32 = 5,
    GT_F32 = 6, GT_BOOL = 7, GT_STRING = 8, GT_ARRAY = 9, GT_U64 = 10, GT_I64 = 11, GT_F64 = 12,
};

typedef struct {
    FILE *f;
    int error;
} reader;

static void rd_raw(reader *r, void *dst, size_t n) {
    if (r->error) return;
    if (fread(dst, 1, n, r->f) != n) {
        fprintf(stderr, "gguf: short read (%zu bytes)\n", n);
        r->error = 1;
    }
}

static uint8_t rd_u8(reader *r) { uint8_t v = 0; rd_raw(r, &v, 1); return v; }
static int8_t rd_i8(reader *r) { int8_t v = 0; rd_raw(r, &v, 1); return v; }

static uint16_t rd_u16(reader *r) {
    uint16_t v = 0; rd_raw(r, &v, 2);
#ifdef XLM_BIG_ENDIAN
    v = bswap16(v);
#endif
    return v;
}

static uint32_t rd_u32(reader *r) {
    uint32_t v = 0; rd_raw(r, &v, 4);
#ifdef XLM_BIG_ENDIAN
    v = bswap32(v);
#endif
    return v;
}

static uint64_t rd_u64(reader *r) {
    uint64_t v = 0; rd_raw(r, &v, 8);
#ifdef XLM_BIG_ENDIAN
    v = bswap64(v);
#endif
    return v;
}

static float rd_f32(reader *r) {
    uint32_t bits = rd_u32(r);
    float v; memcpy(&v, &bits, 4); return v;
}

static double rd_f64(reader *r) {
    uint64_t bits = rd_u64(r);
    double v; memcpy(&v, &bits, 8); return v;
}

/* Reads a GGUF string into a freshly malloc'd, null-terminated buffer. */
static char *rd_string(reader *r) {
    uint64_t n = rd_u64(r);
    char *s = (char *)malloc((size_t)n + 1);
    if (!s) { r->error = 1; return NULL; }
    rd_raw(r, s, (size_t)n);
    s[n] = '\0';
    return s;
}

/* Skips (or, for the keys we care about, captures) one KV value of the given type. */
static void skip_scalar(reader *r, uint32_t vtype) {
    switch (vtype) {
        case GT_U8: case GT_I8: case GT_BOOL: (void)rd_u8(r); break;
        case GT_U16: case GT_I16: (void)rd_u16(r); break;
        case GT_U32: case GT_I32: case GT_F32: (void)rd_u32(r); break;
        case GT_U64: case GT_I64: case GT_F64: (void)rd_u64(r); break;
        case GT_STRING: { char *s = rd_string(r); free(s); break; }
        default: fprintf(stderr, "gguf: bad scalar type %u\n", vtype); r->error = 1; break;
    }
}

static void skip_value(reader *r, uint32_t vtype);

static void skip_array(reader *r) {
    uint32_t elem_type = rd_u32(r);
    uint64_t n = rd_u64(r);
    for (uint64_t i = 0; i < n && !r->error; i++) skip_value(r, elem_type);
}

static void skip_value(reader *r, uint32_t vtype) {
    if (vtype == GT_ARRAY) skip_array(r);
    else skip_scalar(r, vtype);
}

static int streq(const char *a, const char *b) { return strcmp(a, b) == 0; }

static void capture_kv(reader *r, const char *key, uint32_t vtype, gguf_model *out) {
    /* Keys are "<arch>.<field>" (gemma3.*, qwen3.*, ...); match on the field
     * name alone so the same loader works across architectures that share
     * these standard GGUF field names. */
    const char *dot = strchr(key, '.');
    const char *field = dot ? dot + 1 : key;
    if (vtype == GT_U32 && streq(field, "context_length")) { out->context_length = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "embedding_length")) { out->embedding_length = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "block_count")) { out->block_count = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "feed_forward_length")) { out->feed_forward_length = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "attention.head_count")) { out->head_count = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "attention.head_count_kv")) { out->head_count_kv = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "attention.key_length")) { out->key_length = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "attention.value_length")) { out->value_length = rd_u32(r); return; }
    if (vtype == GT_U32 && streq(field, "attention.sliding_window")) { out->sliding_window = rd_u32(r); return; }
    if (vtype == GT_F32 && streq(field, "attention.layer_norm_rms_epsilon")) { out->rms_norm_eps = rd_f32(r); return; }
    if (vtype == GT_F32 && streq(field, "rope.freq_base")) { out->rope_freq_base = rd_f32(r); return; }
    if ((vtype == GT_I32 || vtype == GT_U32) && streq(key, "tokenizer.ggml.bos_token_id")) { out->bos_token_id = (int32_t)rd_u32(r); return; }
    if ((vtype == GT_I32 || vtype == GT_U32) && streq(key, "tokenizer.ggml.eos_token_id")) { out->eos_token_id = (int32_t)rd_u32(r); return; }
    if ((vtype == GT_I32 || vtype == GT_U32) && streq(key, "tokenizer.ggml.unknown_token_id")) { out->unknown_token_id = (int32_t)rd_u32(r); return; }
    if ((vtype == GT_I32 || vtype == GT_U32) && streq(key, "tokenizer.ggml.padding_token_id")) { out->padding_token_id = (int32_t)rd_u32(r); return; }

    if (vtype == GT_ARRAY && streq(key, "tokenizer.ggml.tokens")) {
        uint32_t elem_type = rd_u32(r);
        uint64_t n = rd_u64(r);
        out->n_tokens = (uint32_t)n;
        out->token_strings = (char **)malloc(sizeof(char *) * (size_t)n);
        for (uint64_t i = 0; i < n && !r->error; i++) out->token_strings[i] = rd_string(r);
        (void)elem_type; /* always GT_STRING */
        return;
    }
    if (vtype == GT_ARRAY && streq(key, "tokenizer.ggml.scores")) {
        uint32_t elem_type = rd_u32(r);
        uint64_t n = rd_u64(r);
        out->token_scores = (float *)malloc(sizeof(float) * (size_t)n);
        for (uint64_t i = 0; i < n && !r->error; i++) out->token_scores[i] = rd_f32(r);
        (void)elem_type;
        return;
    }
    if (vtype == GT_ARRAY && streq(key, "tokenizer.ggml.merges")) {
        uint32_t elem_type = rd_u32(r);
        uint64_t n = rd_u64(r);
        out->n_merges = (uint32_t)n;
        out->merges = (char **)malloc(sizeof(char *) * (size_t)n);
        for (uint64_t i = 0; i < n && !r->error; i++) out->merges[i] = rd_string(r);
        (void)elem_type;
        return;
    }
    if (vtype == GT_ARRAY && streq(key, "tokenizer.ggml.token_type")) {
        uint32_t elem_type = rd_u32(r);
        uint64_t n = rd_u64(r);
        out->token_types = (int32_t *)malloc(sizeof(int32_t) * (size_t)n);
        for (uint64_t i = 0; i < n && !r->error; i++) out->token_types[i] = (int32_t)rd_u32(r);
        (void)elem_type;
        return;
    }

    skip_value(r, vtype);
}

/* Q8_0 block layout, matching ggml: 1 fp16 scale (d) followed by 32 int8 values. */
#define Q8_0_BLOCK_ELEMS 32
#define Q8_0_BLOCK_BYTES 34

/* Q4_0 block layout, matching ggml: 1 fp16 scale (d) followed by 16 bytes of
 * packed 4-bit values (32 elements, two per byte: low nibble = element j,
 * high nibble = element j+16 -- NOT element 2j/2j+1; see ggml-quants.c
 * dequantize_row_q4_0). */
#define Q4_0_BLOCK_ELEMS 32
#define Q4_0_BLOCK_BYTES 18
#define Q1_0_BLOCK_ELEMS 128
#define Q1_0_BLOCK_BYTES 18
#define Q2_0_BLOCK_ELEMS 64
#define Q2_0_BLOCK_BYTES 18

static uint64_t tensor_n_bytes(const gguf_tensor *t) {
    if (t->type == GGUF_TYPE_F32) return t->n_elements * 4;
    if (t->type == GGUF_TYPE_Q8_0) {
        uint64_t n_blocks = t->n_elements / Q8_0_BLOCK_ELEMS;
        return n_blocks * Q8_0_BLOCK_BYTES;
    }
    if (t->type == GGUF_TYPE_Q4_0) {
        uint64_t n_blocks = t->n_elements / Q4_0_BLOCK_ELEMS;
        return n_blocks * Q4_0_BLOCK_BYTES;
    }
    if (t->type == GGUF_TYPE_Q1_0 || t->type == GGUF_TYPE_Q1_0_G128) {
        uint64_t n_blocks = t->n_elements / Q1_0_BLOCK_ELEMS;
        return n_blocks * Q1_0_BLOCK_BYTES;
    }
    if (t->type == GGUF_TYPE_Q2_0) {
        uint64_t n_blocks = t->n_elements / Q2_0_BLOCK_ELEMS;
        return n_blocks * Q2_0_BLOCK_BYTES;
    }
    return 0;
}

static int load_tensor_data(reader *r, gguf_tensor *t) {
    uint64_t n_bytes = tensor_n_bytes(t);
    if (n_bytes == 0) {
        fprintf(stderr, "gguf: unsupported tensor type %u for %s\n", t->type, t->name);
        return -1;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)n_bytes);
    if (!buf) {
        fprintf(stderr, "gguf: OOM allocating %llu bytes for %s\n",
                (unsigned long long)n_bytes, t->name);
        return -1;
    }

    rd_raw(r, buf, (size_t)n_bytes);
    
    if (r->error) { free(buf); return -1; }

#ifdef XLM_BIG_ENDIAN
    if (t->type == GGUF_TYPE_F32) {
        uint32_t *w = (uint32_t *)buf;
        uint64_t n = n_bytes / 4;
        for (uint64_t i = 0; i < n; i++) w[i] = bswap32(w[i]);
    } else if (t->type == GGUF_TYPE_Q8_0) {
        uint64_t n_blocks = n_bytes / Q8_0_BLOCK_BYTES;
        for (uint64_t b = 0; b < n_blocks; b++) {
            uint8_t *block = buf + b * Q8_0_BLOCK_BYTES;
            uint16_t scale;
            memcpy(&scale, block, 2);
            scale = bswap16(scale);
            memcpy(block, &scale, 2);
            /* the 32 int8 values after the scale need no byte-order fix */
        }
        } else if (t->type == GGUF_TYPE_Q4_0 || t->type == GGUF_TYPE_Q1_0 || t->type == GGUF_TYPE_Q1_0_G128) {
        uint64_t n_blocks = n_bytes / 18;
        for (uint64_t b = 0; b < n_blocks; b++) {
            uint8_t *block = buf + b * 18;
            uint16_t scale;
            memcpy(&scale, block, 2);
            scale = bswap16(scale);
            memcpy(block, &scale, 2);
        }
    } else if (t->type == GGUF_TYPE_Q2_0) {
        uint64_t n_blocks = n_bytes / Q2_0_BLOCK_BYTES;
        for (uint64_t b = 0; b < n_blocks; b++) {
            uint8_t *block = buf + b * Q2_0_BLOCK_BYTES;
            uint16_t scale;
            memcpy(&scale, block, 2);
            scale = bswap16(scale);
            memcpy(block, &scale, 2);
        }
    }

#endif

    t->data = buf;
    return 0;
}

static uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }

int gguf_load(const char *path, gguf_model *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "gguf: cannot open %s\n", path); return -1; }

    reader r = { f, 0 };
    char magic[4];
    rd_raw(&r, magic, 4);
    if (r.error || memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf: bad magic\n");
        fclose(f);
        return -1;
    }
    uint32_t version = rd_u32(&r);
    uint64_t n_tensors = rd_u64(&r);
    uint64_t n_kv = rd_u64(&r);
    (void)version;

    if (n_tensors > GGUF_MAX_TENSORS) {
        fprintf(stderr, "gguf: %llu tensors exceeds GGUF_MAX_TENSORS\n", (unsigned long long)n_tensors);
        fclose(f);
        return -1;
    }

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv && !r.error; i++) {
        char *key = rd_string(&r);
        uint32_t vtype = rd_u32(&r);
        if (key && streq(key, "general.alignment") && vtype == GT_U32) {
            alignment = rd_u32(&r);
        } else {
            capture_kv(&r, key ? key : "", vtype, out);
        }
        free(key);
    }

    out->n_tensors = (uint32_t)n_tensors;
    for (uint64_t i = 0; i < n_tensors && !r.error; i++) {
        gguf_tensor *t = &out->tensors[i];
        char *name = rd_string(&r);
        if (name) {
            strncpy(t->name, name, GGUF_MAX_NAME - 1);
            t->name[GGUF_MAX_NAME - 1] = '\0';
            free(name);
        }
        uint32_t n_dims = rd_u32(&r);
        t->n_dims = (int)n_dims;
        uint64_t n_elements = 1;
        for (uint32_t d = 0; d < n_dims && d < GGUF_MAX_DIMS; d++) {
            t->dims[d] = rd_u64(&r);
            n_elements *= t->dims[d];
        }
        t->type = rd_u32(&r);
        t->offset = rd_u64(&r);
        t->n_elements = n_elements;
        t->n_bytes = tensor_n_bytes(t);
    }

    if (r.error) { fclose(f); gguf_free(out); return -1; }

    int64_t header_end = ftell(f);
    uint64_t data_start = align_up((uint64_t)header_end, alignment);

    for (uint64_t i = 0; i < n_tensors && !r.error; i++) {
        gguf_tensor *t = &out->tensors[i];
        if (fseek(f, (long)(data_start + t->offset), SEEK_SET) != 0) { r.error = 1; break; }
        if (load_tensor_data(&r, t) != 0) break;
    }

    fclose(f);
    if (r.error) { gguf_free(out); return -1; }
    return 0;
}

const gguf_tensor *gguf_find_tensor(const gguf_model *m, const char *name) {
    for (uint32_t i = 0; i < m->n_tensors; i++) {
        if (streq(m->tensors[i].name, name)) return &m->tensors[i];
    }
    return NULL;
}

void gguf_free(gguf_model *m) {
    for (uint32_t i = 0; i < m->n_tensors; i++) free(m->tensors[i].data);
    if (m->token_strings) {
        for (uint32_t i = 0; i < m->n_tokens; i++) free(m->token_strings[i]);
        free(m->token_strings);
    }
    free(m->token_scores);
    free(m->token_types);
    if (m->merges) {
        for (uint32_t i = 0; i < m->n_merges; i++) free(m->merges[i]);
        free(m->merges);
    }
    memset(m, 0, sizeof(*m));
}
