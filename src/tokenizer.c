#include "tokenizer.h"
#include <stdio.h>
#include <string.h>
#include <ctype.h>

/* U+2581 LOWER ONE EIGHTH BLOCK, the SentencePiece word-start marker. */
static const unsigned char SPM_SPACE[3] = { 0xE2, 0x96, 0x81 };

int tokenize_encode(const gguf_model *g, const char *text, int32_t *out_ids, int max_ids) {
    /* Build a working buffer with spaces replaced by the SPM word-start marker. */
    char buf[4096];
    size_t bi = 0;
    for (const char *p = text; *p && bi + 3 < sizeof(buf); p++) {
        if (*p == ' ') {
            memcpy(buf + bi, SPM_SPACE, 3);
            bi += 3;
        } else {
            buf[bi++] = *p;
        }
    }
    buf[bi] = '\0';

    int n = 0;
    if (g->bos_token_id >= 0 && n < max_ids) out_ids[n++] = g->bos_token_id;

    size_t pos = 0;
    while (pos < bi) {
        int best_id = -1;
        size_t best_len = 0;
        for (uint32_t t = 0; t < g->n_tokens; t++) {
            const char *s = g->token_strings[t];
            size_t slen = strlen(s);
            if (slen == 0 || slen > best_len) {
                if (slen <= bi - pos && memcmp(buf + pos, s, slen) == 0) {
                    best_len = slen;
                    best_id = (int)t;
                }
            }
        }
        if (best_id < 0) {
            /* Fall back to a single raw byte via the "<0xXX>" byte tokens. */
            char byte_tok[8];
            snprintf(byte_tok, sizeof(byte_tok), "<0x%02X>", (unsigned char)buf[pos]);
            for (uint32_t t = 0; t < g->n_tokens; t++) {
                if (strcmp(g->token_strings[t], byte_tok) == 0) { best_id = (int)t; break; }
            }
            best_len = 1;
            if (best_id < 0) best_id = g->unknown_token_id;
        }
        if (n >= max_ids) return -1;
        out_ids[n++] = best_id;
        pos += best_len;
    }
    return n;
}

int tokenize_decode_one(const gguf_model *g, int32_t id, char *out, int out_cap) {
    if (id < 0 || (uint32_t)id >= g->n_tokens) { if (out_cap > 0) out[0] = '\0'; return 0; }
    const char *s = g->token_strings[id];

    /* "<0xXX>" byte-fallback tokens decode to the single raw byte. */
    unsigned int byte;
    if (sscanf(s, "<0x%02X>", &byte) == 1 && strlen(s) == 6) {
        if (out_cap >= 2) { out[0] = (char)byte; out[1] = '\0'; return 1; }
        return 0;
    }

    size_t slen = strlen(s);
    size_t oi = 0;
    for (size_t i = 0; i < slen && oi + 1 < (size_t)out_cap; ) {
        if (i + 3 <= slen && memcmp(s + i, SPM_SPACE, 3) == 0) {
            out[oi++] = ' ';
            i += 3;
        } else {
            out[oi++] = s[i++];
        }
    }
    out[oi] = '\0';
    return (int)oi;
}
