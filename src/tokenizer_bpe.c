#include "tokenizer_bpe.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- small open-addressing string hash tables, built lazily per gguf_model,
 * so vocab/merge-rank lookups (O(n) scanning 150k+ entries otherwise) are
 * fast enough to run on Xenon. Keyed by the gguf_model pointer itself, since
 * a title only ever loads one model. --- */

typedef struct { const char *key; int32_t value; } ht_slot;

typedef struct {
    ht_slot *slots;
    size_t cap;
} ht;

static uint32_t fnv1a(const char *s) {
    uint32_t h = 2166136261u;
    for (; *s; s++) { h ^= (uint8_t)*s; h *= 16777619u; }
    return h;
}

static void ht_init(ht *t, size_t min_entries) {
    /* Load factor ~1.4 (not 2x): with 150k+ entries each extra doubling is a
     * few more MB on a console that's already tight on RAM, and a bit more
     * linear-probing on lookup is cheap next to a 0.6B-parameter matmul. */
    size_t cap = 64;
    while (cap < min_entries + min_entries / 2) cap *= 2;
    t->cap = cap;
    t->slots = (ht_slot *)calloc(cap, sizeof(ht_slot));
}

static void ht_put(ht *t, const char *key, int32_t value) {
    size_t i = fnv1a(key) & (t->cap - 1);
    while (t->slots[i].key) i = (i + 1) & (t->cap - 1);
    t->slots[i].key = key;
    t->slots[i].value = value;
}

/* Returns the value, or -1 if not found. */
static int32_t ht_get(const ht *t, const char *key) {
    size_t i = fnv1a(key) & (t->cap - 1);
    while (t->slots[i].key) {
        if (strcmp(t->slots[i].key, key) == 0) return t->slots[i].value;
        i = (i + 1) & (t->cap - 1);
    }
    return -1;
}

static const gguf_model *g_cached_for = NULL;
static ht g_vocab_ht, g_merge_ht;
static char **g_merge_keys = NULL; /* owned copies of "A B" join strings */

static void ensure_tables(const gguf_model *g) {
    if (g_cached_for == g) return;
    fprintf(stderr, "tok: n_tokens=%u n_merges=%u\n", g->n_tokens, g->n_merges);
    ht_init(&g_vocab_ht, g->n_tokens ? g->n_tokens : 64);
    if (g->token_strings) {
        for (uint32_t i = 0; i < g->n_tokens; i++) {
            if (g->token_strings[i]) ht_put(&g_vocab_ht, g->token_strings[i], (int32_t)i);
        }
    }
    ht_init(&g_merge_ht, g->n_merges ? g->n_merges : 64);
    if (g->merges && g->n_merges > 0) {
        g_merge_keys = (char **)malloc(sizeof(char *) * g->n_merges);
        for (uint32_t i = 0; i < g->n_merges; i++) {
            g_merge_keys[i] = g->merges[i];
            if (g_merge_keys[i]) ht_put(&g_merge_ht, g_merge_keys[i], (int32_t)i);
        }
    }
    g_cached_for = g;
}

/* --- GPT-2 byte<->unicode-codepoint remap, built once (not model-specific). --- */

static uint32_t g_byte_to_cp[256];
static int32_t g_cp_to_byte[512]; /* codepoints used here are all < 512 */
static int g_tables_built = 0;

static void build_byte_tables(void) {
    if (g_tables_built) return;
    int assigned[256] = {0};
    for (int b = 33; b <= 126; b++) { g_byte_to_cp[b] = (uint32_t)b; assigned[b] = 1; }
    for (int b = 161; b <= 172; b++) { g_byte_to_cp[b] = (uint32_t)b; assigned[b] = 1; }
    for (int b = 174; b <= 255; b++) { g_byte_to_cp[b] = (uint32_t)b; assigned[b] = 1; }
    int n = 0;
    for (int b = 0; b < 256; b++) {
        if (!assigned[b]) { g_byte_to_cp[b] = 256u + (uint32_t)n; n++; }
    }
    for (int i = 0; i < 512; i++) g_cp_to_byte[i] = -1;
    for (int b = 0; b < 256; b++) g_cp_to_byte[g_byte_to_cp[b]] = b;
    g_tables_built = 1;
}

static int cp_to_utf8(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    out[0] = (char)(0xC0 | (cp >> 6));
    out[1] = (char)(0x80 | (cp & 0x3F));
    return 2;
}

/* Decodes one UTF-8 codepoint from s, returns bytes consumed (1-4), or 1 on
 * a malformed lead byte (treated as a raw byte). */
static int utf8_decode(const char *s, uint32_t *cp) {
    unsigned char c0 = (unsigned char)s[0];
    if (c0 < 0x80) { *cp = c0; return 1; }
    if ((c0 & 0xE0) == 0xC0) { *cp = ((uint32_t)(c0 & 0x1F) << 6) | ((unsigned char)s[1] & 0x3F); return 2; }
    if ((c0 & 0xF0) == 0xE0) {
        *cp = ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)((unsigned char)s[1] & 0x3F) << 6) | ((unsigned char)s[2] & 0x3F);
        return 3;
    }
    if ((c0 & 0xF8) == 0xF0) {
        *cp = ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)((unsigned char)s[1] & 0x3F) << 12)
            | ((uint32_t)((unsigned char)s[2] & 0x3F) << 6) | ((unsigned char)s[3] & 0x3F);
        return 4;
    }
    *cp = c0;
    return 1;
}

#define MAX_SYMBOLS 256

/* One "word" (a whitespace-delimited chunk, byte-remapped) is BPE-merged in
 * place: symbols[] holds each piece as a small string; repeatedly merge the
 * adjacent pair with the lowest merge rank until none applies. */
static int bpe_merge_word(const gguf_model *g, char symbols[MAX_SYMBOLS][64], int n) {
    char joined[192];
    for (;;) {
        int best_rank = -1;
        int best_i = -1;
        for (int i = 0; i < n - 1; i++) {
            snprintf(joined, sizeof(joined), "%s %s", symbols[i], symbols[i + 1]);
            int32_t rank = ht_get(&g_merge_ht, joined);
            if (rank >= 0 && (best_rank < 0 || rank < best_rank)) { best_rank = rank; best_i = i; }
        }
        if (best_i < 0) break;
        char merged[64];
        snprintf(merged, sizeof(merged), "%s%s", symbols[best_i], symbols[best_i + 1]);
        strncpy(symbols[best_i], merged, 63);
        symbols[best_i][63] = '\0';
        for (int j = best_i + 1; j < n - 1; j++) strcpy(symbols[j], symbols[j + 1]);
        n--;
    }
    return n;
}

/* The BPE encoding proper, no BOS handling -- used both by bpe_tokenize_encode
 * below and by anything (like a chat-template builder) assembling a token
 * sequence from several pieces, where only the very first piece, if any,
 * should get a BOS and the rest must not. */
int bpe_tokenize_encode_raw(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids) {
    build_byte_tables();
    ensure_tables(g);

    int n_out = 0;
    size_t len = strlen(text);
    size_t pos = 0;

    while (pos < len) {
        /* one "word": optional leading run of spaces (becomes Ġ-per-space
         * prefix, GPT2-style) folded onto the following non-space run */
        size_t start = pos;
        while (pos < len && text[pos] == ' ') pos++;
        size_t word_start = pos;
        while (pos < len && text[pos] != ' ') pos++;
        if (pos == word_start && pos < len) pos++; /* lone char fallback, avoid a stall */

        size_t n_spaces = word_start - start;
        size_t word_len = pos - word_start;
        if (n_spaces == 0 && word_len == 0) continue;

        char symbols[MAX_SYMBOLS][64];
        int n_sym = 0;

        for (size_t i = 0; i < n_spaces && n_sym < MAX_SYMBOLS; i++) {
            char utf8[8]; int nb = cp_to_utf8(g_byte_to_cp[(unsigned char)' '], utf8);
            utf8[nb] = '\0';
            strcpy(symbols[n_sym++], utf8);
        }
        for (size_t i = 0; i < word_len && n_sym < MAX_SYMBOLS; i++) {
            char utf8[8]; int nb = cp_to_utf8(g_byte_to_cp[(unsigned char)text[word_start + i]], utf8);
            utf8[nb] = '\0';
            strcpy(symbols[n_sym++], utf8);
        }
        if (n_sym == 0) continue;

        n_sym = bpe_merge_word(g, symbols, n_sym);

        for (int i = 0; i < n_sym; i++) {
            int32_t id = ht_get(&g_vocab_ht, symbols[i]);
            if (id < 0) continue; /* shouldn't happen: every single byte-symbol is in the base vocab */
            if (n_out >= max_ids) return -1;
            out_ids[n_out++] = id;
        }
    }
    return n_out;
}

int bpe_tokenize_encode(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids) {
    int n = 0;
    if (g->bos_token_id >= 0 && n < max_ids) out_ids[n++] = g->bos_token_id;
    int rest = bpe_tokenize_encode_raw(g, text, out_ids + n, max_ids - n);
    if (rest < 0) return -1;
    return n + rest;
}

int bpe_tokenize_decode_one(const gguf_model *g, int32_t id, char *out, int out_cap) {
    build_byte_tables();
    if (id < 0 || (uint32_t)id >= g->n_tokens) { if (out_cap > 0) out[0] = '\0'; return 0; }
    const char *s = g->token_strings[id];

    size_t i = 0, slen = strlen(s);
    int oi = 0;
    while (i < slen && oi + 1 < out_cap) {
        uint32_t cp;
        int n = utf8_decode(s + i, &cp);
        i += (size_t)n;
        if (cp < 512 && g_cp_to_byte[cp] >= 0) {
            out[oi++] = (char)g_cp_to_byte[cp];
        } /* a codepoint outside the byte-remap range (e.g. a special token's
           * own literal text) is dropped rather than risk garbage output */
    }
    out[oi] = '\0';
    return oi;
}
