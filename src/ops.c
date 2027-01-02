#include "ops.h"
#include "threadpool.h"
#include "applog.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef XLM_CONSOLE
#include <altivec.h>
#endif

#define Q8_0_BLOCK_ELEMS 32
#define Q8_0_BLOCK_BYTES 34

static int g_use_simd = 0; /* flips to 1 only after ops_simd_selftest() passes */

float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) & 1u;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t frac = (uint32_t)h & 0x3FFu;
    uint32_t bits;

    if (exp == 0) {
        if (frac == 0) {
            bits = sign << 31;
        } else {
            /* subnormal half -> normalized float */
            int shift = 0;
            while ((frac & 0x400u) == 0) { frac <<= 1; shift++; }
            frac &= 0x3FFu;
            uint32_t fexp = (uint32_t)(127 - 15 - shift + 1);
            bits = (sign << 31) | (fexp << 23) | (frac << 13);
        }
    } else if (exp == 0x1F) {
        bits = (sign << 31) | (0xFFu << 23) | (frac << 13);
    } else {
        uint32_t fexp = exp - 15 + 127;
        bits = (sign << 31) | (fexp << 23) | (frac << 13);
    }

    float f;
    memcpy(&f, &bits, 4);
    return f;
}

uint16_t f32_to_fp16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint32_t sign = (bits >> 16) & 0x8000u;
    int32_t exp = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFFu;

    if (exp <= 0) return (uint16_t)sign; /* subnormal/zero -> flush to zero */
    if (exp >= 0x1F) return (uint16_t)(sign | 0x7C00u); /* overflow -> inf */
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

void rmsnorm(float *y, const float *x, const float *weight, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    float rms = (float)(1.0 / sqrt(ss / n + eps));
    for (int i = 0; i < n; i++) y[i] = x[i] * rms * weight[i];
}

static void matmul_q8_0_rows_scalar(float *y, const void *w_q8_0, const float *x, int n_in,
                                     int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q8_0;
    int n_blocks = n_in / Q8_0_BLOCK_ELEMS;
    size_t row_bytes = (size_t)n_blocks * Q8_0_BLOCK_BYTES;

    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * Q8_0_BLOCK_BYTES;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float scale = fp16_to_f32(scale_raw);
            const int8_t *qs = (const int8_t *)(block + 2);
            const float *xb = x + (size_t)b * Q8_0_BLOCK_ELEMS;
            float block_sum = 0.0f;
            for (int i = 0; i < Q8_0_BLOCK_ELEMS; i++) {
                block_sum += (float)qs[i] * xb[i];
            }
            sum += block_sum * scale;
        }
        y[o] = sum;
    }
}

#ifdef XLM_CONSOLE
/* a[0]+a[1]+a[2]+a[3] for a float32x4 vector. */
static float hsum4(vector float v) {
    vector float t1 = vec_add(v, vec_sld(v, v, 8));
    vector float t2 = vec_add(t1, vec_sld(t1, t1, 4));
    return vec_extract(t2, 0);
}

/* Same math as matmul_q8_0_rows_scalar, but dequantizing and accumulating
 * 4 elements at a time on Xenon's VMX128 unit. Standard AltiVec intrinsics
 * only (vec_ld/vec_unpackh/unpackl/vec_ctf/vec_madd) -- no POWER9-only ops
 * (vec_xl, vec_mule/mulo), which Xenon (2005 PowerPC) doesn't have, unlike
 * the POWER9 path ggml's own PowerPC backend uses.
 *
 * vec_ld needs 16-byte-aligned addresses (it silently truncates otherwise):
 * `x` is allocated 16-byte-aligned by its caller (infer.c) and each block's
 * 32 floats of x sit at a 128-byte-aligned offset within it, so the 8
 * vec_ld(0..112, xb) below are safe. The Q8_0 int8 payload is NOT aligned
 * (34-byte block stride), so it's copied to an aligned stack buffer first. */
static void matmul_q8_0_rows_simd(float *y, const void *w_q8_0, const float *x, int n_in,
                                   int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q8_0;
    int n_blocks = n_in / Q8_0_BLOCK_ELEMS;
    size_t row_bytes = (size_t)n_blocks * Q8_0_BLOCK_BYTES;

    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * Q8_0_BLOCK_BYTES;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float scale = fp16_to_f32(scale_raw);

            signed char qs[32] __attribute__((aligned(16)));
            memcpy(qs, block + 2, 32);

            vector signed char c0 = vec_ld(0, qs);
            vector signed char c1 = vec_ld(16, qs);

            vector signed short s0 = vec_unpackh(c0), s1 = vec_unpackl(c0);
            vector signed short s2 = vec_unpackh(c1), s3 = vec_unpackl(c1);

            vector signed int i0 = vec_unpackh(s0), i1 = vec_unpackl(s0);
            vector signed int i2 = vec_unpackh(s1), i3 = vec_unpackl(s1);
            vector signed int i4 = vec_unpackh(s2), i5 = vec_unpackl(s2);
            vector signed int i6 = vec_unpackh(s3), i7 = vec_unpackl(s3);

            vector float f0 = vec_ctf(i0, 0), f1 = vec_ctf(i1, 0);
            vector float f2 = vec_ctf(i2, 0), f3 = vec_ctf(i3, 0);
            vector float f4 = vec_ctf(i4, 0), f5 = vec_ctf(i5, 0);
            vector float f6 = vec_ctf(i6, 0), f7 = vec_ctf(i7, 0);

            const float *xb = x + (size_t)b * Q8_0_BLOCK_ELEMS;
            vector float x0 = vec_ld(0, xb),   x1 = vec_ld(16, xb);
            vector float x2 = vec_ld(32, xb),  x3 = vec_ld(48, xb);
            vector float x4 = vec_ld(64, xb),  x5 = vec_ld(80, xb);
            vector float x6 = vec_ld(96, xb),  x7 = vec_ld(112, xb);

            vector float acc = vec_splats(0.0f);
            acc = vec_madd(f0, x0, acc);
            acc = vec_madd(f1, x1, acc);
            acc = vec_madd(f2, x2, acc);
            acc = vec_madd(f3, x3, acc);
            acc = vec_madd(f4, x4, acc);
            acc = vec_madd(f5, x5, acc);
            acc = vec_madd(f6, x6, acc);
            acc = vec_madd(f7, x7, acc);

            sum += hsum4(acc) * scale;
        }
        y[o] = sum;
    }
}
#endif

static void matmul_q8_0_rows(float *y, const void *w_q8_0, const float *x, int n_in,
                              int row_begin, int row_end) {
#ifdef XLM_CONSOLE
    if (g_use_simd) {
        matmul_q8_0_rows_simd(y, w_q8_0, x, n_in, row_begin, row_end);
        return;
    }
#endif
    matmul_q8_0_rows_scalar(y, w_q8_0, x, n_in, row_begin, row_end);
}

void matmul_q8_0(float *y, const void *w_q8_0, const float *x, int n_in, int n_out) {
    matmul_q8_0_rows(y, w_q8_0, x, n_in, 0, n_out);
}

#define Q4_0_BLOCK_ELEMS 32
#define Q4_0_BLOCK_BYTES 18

static void matmul_q4_0_rows_scalar(float *y, const void *w_q4_0, const float *x, int n_in,
                                     int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q4_0;
    int n_blocks = n_in / Q4_0_BLOCK_ELEMS;
    size_t row_bytes = (size_t)n_blocks * Q4_0_BLOCK_BYTES;

    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * Q4_0_BLOCK_BYTES;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            const float *xb = x + (size_t)b * Q4_0_BLOCK_ELEMS;
            /* ggml's packing: byte j holds element j (low nibble) and
             * element j+16 (high nibble), not element 2j/2j+1. */
            for (int j = 0; j < 16; j++) {
                int x0 = (qs[j] & 0x0F) - 8;
                int x1 = (qs[j] >> 4) - 8;
                sum += (float)x0 * d * xb[j];
                sum += (float)x1 * d * xb[j + 16];
            }
        }
        y[o] = sum;
    }
}

#ifdef XLM_CONSOLE
/* Same math as matmul_q4_0_rows_scalar, 4 elements at a time on VMX128.
 * Unpacking 32 4-bit values a byte at a time (shift, mask, subtract 8,
 * sign-extend) is exactly the kind of bit-twiddling SIMD is built for, and
 * it shows: this is where most of Qwen3's console slowdown relative to the
 * x86 test host (far worse than Gemma 3's Q8_0 path) was coming from. */
static void matmul_q4_0_rows_simd(float *y, const void *w_q4_0, const float *x, int n_in,
                                   int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q4_0;
    int n_blocks = n_in / Q4_0_BLOCK_ELEMS;
    size_t row_bytes = (size_t)n_blocks * Q4_0_BLOCK_BYTES;
    const vector unsigned char v_0F = vec_splat_u8(0x0F);
    const vector unsigned char v_4 = vec_splat_u8(4);
    const vector signed char v_8 = vec_splat_s8(8);

    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * Q4_0_BLOCK_BYTES;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);

            unsigned char qs[16] __attribute__((aligned(16)));
            memcpy(qs, block + 2, 16);
            vector unsigned char packed = vec_ld(0, qs);

            /* low nibble = element j (0-15), high nibble = element j+16 */
            vector unsigned char lo_u = vec_and(packed, v_0F);
            vector unsigned char hi_u = vec_sr(packed, v_4);
            vector signed char lo = vec_sub((vector signed char)lo_u, v_8);
            vector signed char hi = vec_sub((vector signed char)hi_u, v_8);

            vector signed short lo_s0 = vec_unpackh(lo), lo_s1 = vec_unpackl(lo);
            vector signed short hi_s0 = vec_unpackh(hi), hi_s1 = vec_unpackl(hi);

            vector signed int lo_i0 = vec_unpackh(lo_s0), lo_i1 = vec_unpackl(lo_s0);
            vector signed int lo_i2 = vec_unpackh(lo_s1), lo_i3 = vec_unpackl(lo_s1);
            vector signed int hi_i0 = vec_unpackh(hi_s0), hi_i1 = vec_unpackl(hi_s0);
            vector signed int hi_i2 = vec_unpackh(hi_s1), hi_i3 = vec_unpackl(hi_s1);

            vector float lo_f0 = vec_ctf(lo_i0, 0), lo_f1 = vec_ctf(lo_i1, 0);
            vector float lo_f2 = vec_ctf(lo_i2, 0), lo_f3 = vec_ctf(lo_i3, 0);
            vector float hi_f0 = vec_ctf(hi_i0, 0), hi_f1 = vec_ctf(hi_i1, 0);
            vector float hi_f2 = vec_ctf(hi_i2, 0), hi_f3 = vec_ctf(hi_i3, 0);

            const float *xb = x + (size_t)b * Q4_0_BLOCK_ELEMS;
            vector float xlo0 = vec_ld(0, xb),  xlo1 = vec_ld(16, xb);
            vector float xlo2 = vec_ld(32, xb), xlo3 = vec_ld(48, xb);
            vector float xhi0 = vec_ld(64, xb), xhi1 = vec_ld(80, xb);
            vector float xhi2 = vec_ld(96, xb), xhi3 = vec_ld(112, xb);

            vector float acc = vec_splats(0.0f);
            acc = vec_madd(lo_f0, xlo0, acc);
            acc = vec_madd(lo_f1, xlo1, acc);
            acc = vec_madd(lo_f2, xlo2, acc);
            acc = vec_madd(lo_f3, xlo3, acc);
            acc = vec_madd(hi_f0, xhi0, acc);
            acc = vec_madd(hi_f1, xhi1, acc);
            acc = vec_madd(hi_f2, xhi2, acc);
            acc = vec_madd(hi_f3, xhi3, acc);

            sum += hsum4(acc) * d;
        }
        y[o] = sum;
    }
}
#endif

static void matmul_q4_0_rows(float *y, const void *w_q4_0, const float *x, int n_in,
                              int row_begin, int row_end) {
#ifdef XLM_CONSOLE
    if (g_use_simd) {
        matmul_q4_0_rows_simd(y, w_q4_0, x, n_in, row_begin, row_end);
        return;
    }
#endif
    matmul_q4_0_rows_scalar(y, w_q4_0, x, n_in, row_begin, row_end);
}

void matmul_q4_0(float *y, const void *w_q4_0, const float *x, int n_in, int n_out) {
    matmul_q4_0_rows(y, w_q4_0, x, n_in, 0, n_out);
}

typedef struct { float *y; const void *w; const float *x; int n_in; } q4_0_ctx;

static void q4_0_row_fn(void *ctx_, int begin, int end) {
    q4_0_ctx *c = (q4_0_ctx *)ctx_;
    matmul_q4_0_rows(c->y, c->w, c->x, c->n_in, begin, end);
}

void matmul_q4_0_mt(float *y, const void *w_q4_0, const float *x, int n_in, int n_out) {
    q4_0_ctx ctx = { y, w_q4_0, x, n_in };
    threadpool_parallel_for(n_out, q4_0_row_fn, &ctx);
}

static float g_q1_lut[256][8] __attribute__((aligned(16)));
static int g_q1_lut_inited = 0;

static void ensure_q1_lut(void) {
    if (g_q1_lut_inited) return;
    for (int b = 0; b < 256; b++) {
        for (int k = 0; k < 8; k++) {
            g_q1_lut[b][k] = ((b >> k) & 1) ? 1.0f : -1.0f;
        }
    }
    g_q1_lut_inited = 1;
}

#ifdef XLM_CONSOLE
static void matmul_q1_0_rows_simd(float *y, const void *w_q1_0, const float *x, int n_in,
                                  int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q1_0;
    int n_blocks = n_in / 128;
    size_t row_bytes = (size_t)n_blocks * 18;
    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            const float *xb = x + (size_t)b * 128;
            vector float acc0 = vec_splats(0.0f);
            vector float acc1 = vec_splats(0.0f);
            for (int j = 0; j < 16; j++) {
                const float *lut = g_q1_lut[qs[j]];
                const float *xj = xb + j * 8;
                vector float w0 = vec_ld(0, lut);
                vector float w1 = vec_ld(16, lut);
                vector float x0 = vec_ld(0, xj);
                vector float x1 = vec_ld(16, xj);
                acc0 = vec_madd(w0, x0, acc0);
                acc1 = vec_madd(w1, x1, acc1);
            }
            sum += hsum4(vec_add(acc0, acc1)) * d;
        }
        y[o] = sum;
    }
}
#endif

static void matmul_q1_0_rows(float *y, const void *w_q1_0, const float *x, int n_in,
                             int row_begin, int row_end) {
    ensure_q1_lut();
#ifdef XLM_CONSOLE
    matmul_q1_0_rows_simd(y, w_q1_0, x, n_in, row_begin, row_end);
    return;
#endif
    const uint8_t *base = (const uint8_t *)w_q1_0;
    int n_blocks = n_in / 128;
    size_t row_bytes = (size_t)n_blocks * 18;
    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            const float *xb = x + (size_t)b * 128;
            float bsum = 0.0f;
            for (int j = 0; j < 16; j++) {
                const float *lut = g_q1_lut[qs[j]];
                const float *xj = xb + j * 8;
                bsum += lut[0]*xj[0] + lut[1]*xj[1] + lut[2]*xj[2] + lut[3]*xj[3]
                      + lut[4]*xj[4] + lut[5]*xj[5] + lut[6]*xj[6] + lut[7]*xj[7];
            }
            sum += bsum * d;
        }
        y[o] = sum;
    }
}

void matmul_q1_0(float *y, const void *w_q1_0, const float *x, int n_in, int n_out) {
    matmul_q1_0_rows(y, w_q1_0, x, n_in, 0, n_out);
}

static void q1_0_row_fn(void *ctx_, int begin, int end) {
    q4_0_ctx *c = (q4_0_ctx *)ctx_;
    matmul_q1_0_rows(c->y, c->w, c->x, c->n_in, begin, end);
}

void matmul_q1_0_mt(float *y, const void *w_q1_0, const float *x, int n_in, int n_out) {
    ensure_q1_lut();
    q4_0_ctx ctx = { y, w_q1_0, x, n_in };
    threadpool_parallel_for(n_out, q1_0_row_fn, &ctx);
}
static float g_q2_lut[256][4] __attribute__((aligned(16)));
static int g_q2_lut_inited = 0;

static void ensure_q2_lut(void) {
    if (g_q2_lut_inited) return;
    for (int b = 0; b < 256; b++) {
        g_q2_lut[b][0] = (float)((b & 3) - 1);
        g_q2_lut[b][1] = (float)(((b >> 2) & 3) - 1);
        g_q2_lut[b][2] = (float)(((b >> 4) & 3) - 1);
        g_q2_lut[b][3] = (float)(((b >> 6) & 3) - 1);
    }
    g_q2_lut_inited = 1;
}

#ifdef XLM_CONSOLE
static void matmul_q2_0_rows_simd(float *y, const void *w_q2_0, const float *x, int n_in,
                                  int row_begin, int row_end) {
    const uint8_t *base = (const uint8_t *)w_q2_0;
    int n_blocks = n_in / 64;
    size_t row_bytes = (size_t)n_blocks * 18;
    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            const float *xb = x + (size_t)b * 64;
            vector float acc = vec_splats(0.0f);
            for (int j = 0; j < 16; j++) {
                vector float wv = vec_ld(0, g_q2_lut[qs[j]]);
                vector float xv = vec_ld(0, xb + j * 4);
                acc = vec_madd(wv, xv, acc);
            }
            sum += hsum4(acc) * d;
        }
        y[o] = sum;
    }
}
#endif

static void matmul_q2_0_rows(float *y, const void *w_q2_0, const float *x, int n_in,
                             int row_begin, int row_end) {
    ensure_q2_lut();
#ifdef XLM_CONSOLE
    matmul_q2_0_rows_simd(y, w_q2_0, x, n_in, row_begin, row_end);
    return;
#endif
    const uint8_t *base = (const uint8_t *)w_q2_0;
    int n_blocks = n_in / 64;
    size_t row_bytes = (size_t)n_blocks * 18;
    for (int o = row_begin; o < row_end; o++) {
        const uint8_t *row = base + (size_t)o * row_bytes;
        float sum = 0.0f;
        for (int b = 0; b < n_blocks; b++) {
            const uint8_t *block = row + (size_t)b * 18;
            uint16_t scale_raw;
            memcpy(&scale_raw, block, 2);
            float d = fp16_to_f32(scale_raw);
            const uint8_t *qs = block + 2;
            const float *xb = x + (size_t)b * 64;
            float bsum = 0.0f;
            for (int j = 0; j < 16; j++) {
                const float *lut = g_q2_lut[qs[j]];
                const float *xj = xb + j * 4;
                bsum += lut[0]*xj[0] + lut[1]*xj[1] + lut[2]*xj[2] + lut[3]*xj[3];
            }
            sum += bsum * d;
        }
        y[o] = sum;
    }
}

void matmul_q2_0(float *y, const void *w_q2_0, const float *x, int n_in, int n_out) {
    matmul_q2_0_rows(y, w_q2_0, x, n_in, 0, n_out);
}

static void q2_0_row_fn(void *ctx_, int begin, int end) {
    q4_0_ctx *c = (q4_0_ctx *)ctx_;
    matmul_q2_0_rows(c->y, c->w, c->x, c->n_in, begin, end);
}

void matmul_q2_0_mt(float *y, const void *w_q2_0, const float *x, int n_in, int n_out) {
    ensure_q2_lut();
    q4_0_ctx ctx = { y, w_q2_0, x, n_in };
    threadpool_parallel_for(n_out, q2_0_row_fn, &ctx);
}

static void matmul_f32_rows(float *y, const float *w, const float *x, int n_in,
                             int row_begin, int row_end) {
    for (int o = row_begin; o < row_end; o++) {
        const float *row = w + (size_t)o * n_in;
        float sum = 0.0f;
        for (int i = 0; i < n_in; i++) sum += row[i] * x[i];
        y[o] = sum;
    }
}

void matmul_f32(float *y, const float *w, const float *x, int n_in, int n_out) {
    matmul_f32_rows(y, w, x, n_in, 0, n_out);
}

typedef struct { float *y; const void *w; const float *x; int n_in; } q8_0_ctx;

static void q8_0_row_fn(void *ctx_, int begin, int end) {
    q8_0_ctx *c = (q8_0_ctx *)ctx_;
    matmul_q8_0_rows(c->y, c->w, c->x, c->n_in, begin, end);
}

void matmul_q8_0_mt(float *y, const void *w_q8_0, const float *x, int n_in, int n_out) {
    q8_0_ctx ctx = { y, w_q8_0, x, n_in };
    threadpool_parallel_for(n_out, q8_0_row_fn, &ctx);
}

typedef struct { float *y; const float *w; const float *x; int n_in; } f32_ctx;

static void f32_row_fn(void *ctx_, int begin, int end) {
    f32_ctx *c = (f32_ctx *)ctx_;
    matmul_f32_rows(c->y, c->w, c->x, c->n_in, begin, end);
}

void matmul_f32_mt(float *y, const float *w, const float *x, int n_in, int n_out) {
    f32_ctx ctx = { y, w, x, n_in };
    threadpool_parallel_for(n_out, f32_row_fn, &ctx);
}

/* RoPE's cos/sin only depend on (pos, dim-pair-index, freq_base, n_dims) --
 * never on which layer or head is calling, or whether it's Q or K. The
 * naive version recomputed them from scratch (two transcendental calls
 * each) on every single call: 24 times per token for Qwen3 (16 Q heads + 8
 * K heads, one rope_neox call each, per layer) and more for Gemma3, when
 * there are really only (max position) x (n_dims/2) distinct values for
 * the whole run. Cached once, looked up thereafter. */
#define ROPE_CACHE_MAX_POS 1536 /* must cover the larger of Gemma3's MAX_CTX and Qwen3's Q3_MAX_CTX */
static float *g_rope_cos = NULL;
static float *g_rope_sin = NULL;
static int g_rope_half = 0;
static float g_rope_freq_base = 0.0f;

static void ensure_rope_cache(int n_dims, float freq_base) {
    int half = n_dims / 2;
    if (g_rope_cos && g_rope_half == half && g_rope_freq_base == freq_base) return;
    free(g_rope_cos);
    free(g_rope_sin);
    g_rope_cos = (float *)malloc(sizeof(float) * (size_t)ROPE_CACHE_MAX_POS * (size_t)half);
    g_rope_sin = (float *)malloc(sizeof(float) * (size_t)ROPE_CACHE_MAX_POS * (size_t)half);
    for (int pos = 0; pos < ROPE_CACHE_MAX_POS; pos++) {
        for (int i = 0; i < half; i++) {
            double freq = pow((double)freq_base, -2.0 * i / n_dims);
            double theta = (double)pos * freq;
            g_rope_cos[pos * half + i] = (float)cos(theta);
            g_rope_sin[pos * half + i] = (float)sin(theta);
        }
    }
    g_rope_half = half;
    g_rope_freq_base = freq_base;
}

void rope_neox(float *vec, int n_dims, int pos, float freq_base) {
    int half = n_dims / 2;
    ensure_rope_cache(n_dims, freq_base);
    const float *cp = g_rope_cos + (size_t)pos * half;
    const float *sp = g_rope_sin + (size_t)pos * half;
    for (int i = 0; i < half; i++) {
        float c = cp[i];
        float s = sp[i];
        float x1 = vec[i];
        float x2 = vec[i + half];
        vec[i] = x1 * c - x2 * s;
        vec[i + half] = x2 * c + x1 * s;
    }
}

float vec_dot(const float *a, const float *b, int n) {
#ifdef XLM_CONSOLE
    if (g_use_simd) {
        vector float acc = vec_splats(0.0f);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            vector float va = vec_ld(0, a + i);
            vector float vb = vec_ld(0, b + i);
            acc = vec_madd(va, vb, acc);
        }
        float sum = hsum4(acc);
        for (; i < n; i++) sum += a[i] * b[i];
        return sum;
    }
#endif
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += a[i] * b[i];
    return sum;
}

void vec_mac(float *acc, const float *v, float w, int n) {
#ifdef XLM_CONSOLE
    if (g_use_simd) {
        vector float vw = vec_splats(w);
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            vector float va = vec_ld(0, acc + i);
            vector float vv = vec_ld(0, v + i);
            vec_st(vec_madd(vv, vw, va), 0, acc + i);
        }
        for (; i < n; i++) acc[i] += v[i] * w;
        return;
    }
#endif
    for (int i = 0; i < n; i++) acc[i] += v[i] * w;
}

#ifdef XLM_CONSOLE
/* Vectorized expf, 4 floats at once: the Cephes/sse_mathfun range-reduction
 * + polynomial algorithm (x = n*ln2 + r, exp(x) = 2^n * exp(r), exp(r) via a
 * degree-5 minimax polynomial), ported to AltiVec. Extremely widely used and
 * well-understood in its SSE form; the only AltiVec-specific wrinkle is that
 * classic AltiVec has no plain float multiply, only multiply-add, so every
 * "a*b" below goes through vec_madd with a zero addend. softmax/silu don't
 * need libm's last-bit accuracy, just to not visibly warp the distribution
 * or activation shape -- validated to ~1e-5 relative error in the self-test
 * below, several orders tighter than that bar. */
static vector float vmulf(vector float a, vector float b) {
    return vec_madd(a, b, vec_splats(0.0f));
}

static vector float expf_vec4(vector float x) {
    const vector float exp_hi = vec_splats(88.3762626647950f);
    const vector float exp_lo = vec_splats(-88.3762626647949f);
    const vector float log2ef = vec_splats(1.44269504088896341f);
    const vector float half = vec_splats(0.5f);
    const vector float one = vec_splats(1.0f);
    const vector float zero = vec_splats(0.0f);
    const vector float ln2_hi = vec_splats(0.693359375f);
    const vector float ln2_lo = vec_splats(-2.12194440e-4f);
    const vector float p0 = vec_splats(1.9875691500e-4f);
    const vector float p1 = vec_splats(1.3981999507e-3f);
    const vector float p2 = vec_splats(8.3334519073e-3f);
    const vector float p3 = vec_splats(4.1665795894e-2f);
    const vector float p4 = vec_splats(1.6666665459e-1f);
    const vector float p5 = vec_splats(5.0000001201e-1f);

    x = vec_min(x, exp_hi);
    x = vec_max(x, exp_lo);

    vector float fx = vec_madd(x, log2ef, half);
    vector signed int emm0i = vec_cts(fx, 0);
    vector float tmp = vec_ctf(emm0i, 0);
    vector unsigned int mask_gt = (vector unsigned int)vec_cmpgt(tmp, fx);
    vector float one_masked = vec_sel(zero, one, mask_gt);
    fx = vec_sub(tmp, one_masked);

    tmp = vmulf(fx, ln2_hi);
    vector float z = vmulf(fx, ln2_lo);
    x = vec_sub(x, tmp);
    x = vec_sub(x, z);

    z = vmulf(x, x);

    vector float y = p0;
    y = vec_madd(y, x, p1);
    y = vec_madd(y, x, p2);
    y = vec_madd(y, x, p3);
    y = vec_madd(y, x, p4);
    y = vec_madd(y, x, p5);
    y = vec_madd(y, z, x);
    y = vec_add(y, one);

    vector signed int emm0 = vec_cts(fx, 0);
    emm0 = vec_add(emm0, (vector signed int)vec_splats((int)0x7f));
    emm0 = vec_sl(emm0, (vector unsigned int)vec_splats(23u));
    vector float pow2n = (vector float)emm0;

    return vmulf(y, pow2n);
}

/* 1e-6 ulp-grade points aside, checks expf_vec4 against real expf() across a
 * wide sweep (not a handful of samples) before anything is allowed to use
 * it; see ops_simd_selftest. */
static int expf_vec4_selftest(void) {
    float worst_rel = 0.0f;
    for (float x = -20.0f; x <= 20.0f; x += 0.013f) {
        float ref = expf(x);
        vector float vx = vec_splats(x);
        vector float vr = expf_vec4(vx);
        float got = vec_extract(vr, 0);
        float rel = fabsf(got - ref) / (fabsf(ref) + 1e-30f);
        if (rel > worst_rel) worst_rel = rel;
    }
    applog("ops: VMX128 expf self-test worst relative error %.3g\n", worst_rel);
    return worst_rel < 1e-4f;
}
#endif

static int g_use_fast_exp = 0;

void softmax(float *x, int n) {
    float max = x[0];
    for (int i = 1; i < n; i++) if (x[i] > max) max = x[i];
    float sum = 0.0f;
    int i = 0;
#ifdef XLM_CONSOLE
    if (g_use_fast_exp) {
        vector float vmax = vec_splats(max);
        vector float vsum = vec_splats(0.0f);
        for (; i + 4 <= n; i += 4) {
            vector float v = vec_ld(0, x + i);
            v = expf_vec4(vec_sub(v, vmax));
            vec_st(v, 0, x + i);
            vsum = vec_add(vsum, v);
        }
        sum = hsum4(vsum);
    }
#endif
    for (; i < n; i++) { x[i] = expf(x[i] - max); sum += x[i]; }
    float inv = 1.0f / sum;
    for (i = 0; i < n; i++) x[i] *= inv;
}

void gelu(float *y, const float *x, int n) {
    const float k = 0.7978845608028654f; /* sqrt(2/pi) */
    for (int i = 0; i < n; i++) {
        float v = x[i];
        float inner = k * (v + 0.044715f * v * v * v);
        y[i] = 0.5f * v * (1.0f + tanhf(inner));
    }
}

void silu(float *y, const float *x, int n) {
    int i = 0;
#ifdef XLM_CONSOLE
    if (g_use_fast_exp) {
        vector float one = vec_splats(1.0f);
        for (; i + 4 <= n; i += 4) {
            vector float v = vec_ld(0, x + i);
            vector float e = expf_vec4(vec_sub(vec_splats(0.0f), v));
            vector float denom = vec_add(one, e);
            /* y = v / denom = v * (1/denom); AltiVec has no divide, so use
             * vec_re (reciprocal estimate) plus one Newton-Raphson step. */
            vector float inv = vec_re(denom);
            inv = vmulf(inv, vec_sub(vec_splats(2.0f), vmulf(denom, inv)));
            vec_st(vmulf(v, inv), 0, y + i);
        }
    }
#endif
    for (; i < n; i++) {
        float v = x[i];
        y[i] = v / (1.0f + expf(-v));
    }
}

void elemwise_add(float *y, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) y[i] = a[i] + b[i];
}

void elemwise_mul(float *y, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) y[i] = a[i] * b[i];
}

void elemwise_scale(float *y, const float *x, float s, int n) {
    for (int i = 0; i < n; i++) y[i] = x[i] * s;
}

#ifdef XLM_CONSOLE
int ops_simd_selftest(void) {
    enum { NB = 6, NIN = NB * Q8_0_BLOCK_ELEMS };
    uint8_t w[NB * Q8_0_BLOCK_BYTES];
    float x[NIN] __attribute__((aligned(16)));

    /* Deterministic synthetic data covering int8's extremes, zero, varied
     * fp16 scales, and a mix of positive/negative/fractional activations --
     * not real model weights, just enough to exercise every code path the
     * real kernel takes (every byte position, every unpack, both signs). */
    unsigned seed = 12345;
    for (int b = 0; b < NB; b++) {
        uint8_t *block = w + (size_t)b * Q8_0_BLOCK_BYTES;
        uint16_t scale_raw = (uint16_t)(0x3400 + b * 0x0123); /* assorted small fp16 values */
        memcpy(block, &scale_raw, 2);
        for (int i = 0; i < Q8_0_BLOCK_ELEMS; i++) {
            seed = seed * 1103515245u + 12345u;
            int8_t v = (int8_t)(seed >> 16);
            if (i == 0) v = -128;       /* int8 minimum */
            if (i == 1) v = 127;        /* int8 maximum */
            if (i == 2) v = 0;
            block[2 + i] = (uint8_t)v;
        }
    }
    for (int i = 0; i < NIN; i++) {
        seed = seed * 1103515245u + 12345u;
        x[i] = ((float)(int32_t)seed / (float)INT32_MAX) * 3.0f - 1.5f;
    }

    float y_scalar[1], y_simd[1];
    matmul_q8_0_rows_scalar(y_scalar, w, x, NIN, 0, 1);
    matmul_q8_0_rows_simd(y_simd, w, x, NIN, 0, 1);

    float diff = fabsf(y_scalar[0] - y_simd[0]);
    float tol = fabsf(y_scalar[0]) * 1e-3f + 1e-3f; /* float accumulation order differs */
    int ok_q8 = diff <= tol;

    applog("ops: VMX128 Q8_0 self-test %s (scalar=%.6f simd=%.6f diff=%.6g tol=%.6g)\n",
           ok_q8 ? "PASS" : "FAILED", y_scalar[0], y_simd[0], diff, tol);

    /* Same approach for Q4_0: synthetic blocks covering every nibble value
     * (0-15, so both the -8 extremes and zero after the offset) and a mix
     * of activations. */
    enum { NB4 = 6, NIN4 = NB4 * Q4_0_BLOCK_ELEMS };
    uint8_t w4[NB4 * Q4_0_BLOCK_BYTES];
    float x4[NIN4] __attribute__((aligned(16)));
    seed = 67890;
    for (int b = 0; b < NB4; b++) {
        uint8_t *block = w4 + (size_t)b * Q4_0_BLOCK_BYTES;
        uint16_t scale_raw = (uint16_t)(0x3200 + b * 0x0111);
        memcpy(block, &scale_raw, 2);
        for (int i = 0; i < 16; i++) {
            seed = seed * 1103515245u + 12345u;
            uint8_t lo = (uint8_t)((seed >> 8) & 0x0F);
            uint8_t hi = (uint8_t)((seed >> 16) & 0x0F);
            if (i == 0) lo = 0;   /* nibble 0 -> -8 after offset */
            if (i == 1) lo = 15;  /* nibble 15 -> 7 after offset */
            if (i == 2) hi = 8;   /* nibble 8 -> 0 after offset */
            block[2 + i] = (uint8_t)((hi << 4) | lo);
        }
    }
    for (int i = 0; i < NIN4; i++) {
        seed = seed * 1103515245u + 12345u;
        x4[i] = ((float)(int32_t)seed / (float)INT32_MAX) * 3.0f - 1.5f;
    }

    float y4_scalar[1], y4_simd[1];
    matmul_q4_0_rows_scalar(y4_scalar, w4, x4, NIN4, 0, 1);
    matmul_q4_0_rows_simd(y4_simd, w4, x4, NIN4, 0, 1);

    float diff4 = fabsf(y4_scalar[0] - y4_simd[0]);
    float tol4 = fabsf(y4_scalar[0]) * 1e-3f + 1e-3f;
    int ok_q4 = diff4 <= tol4;

    applog("ops: VMX128 Q4_0 self-test %s (scalar=%.6f simd=%.6f diff=%.6g tol=%.6g)\n",
           ok_q4 ? "PASS" : "FAILED", y4_scalar[0], y4_simd[0], diff4, tol4);

    /* vec_dot/vec_mac (the attention score/weighted-sum kernels) never got
     * their own check like the matmuls above -- test them now, against a
     * plain scalar loop, on 16-byte-aligned synthetic data shaped like real
     * calls (n a multiple of 4, varied positive/negative/fractional values,
     * including the int8 extremes' float equivalents). */
    enum { VN = 256 }; /* covers both Gemma3's dh=256 and Qwen3's dh=128 */
    float va[VN] __attribute__((aligned(16)));
    float vb[VN] __attribute__((aligned(16)));
    float vacc_scalar[VN] __attribute__((aligned(16)));
    float vacc_simd[VN] __attribute__((aligned(16)));
    seed = 24680;
    for (int i = 0; i < VN; i++) {
        seed = seed * 1103515245u + 12345u;
        va[i] = ((float)(int32_t)seed / (float)INT32_MAX) * 4.0f - 2.0f;
        seed = seed * 1103515245u + 12345u;
        vb[i] = ((float)(int32_t)seed / (float)INT32_MAX) * 4.0f - 2.0f;
        vacc_scalar[i] = vacc_simd[i] = (float)i * 0.01f - 1.0f;
    }

    float dot_scalar = 0.0f;
    for (int i = 0; i < VN; i++) dot_scalar += va[i] * vb[i];
    float dot_simd = vec_dot(va, vb, VN);
    float dot_diff = fabsf(dot_scalar - dot_simd);
    float dot_tol = fabsf(dot_scalar) * 1e-3f + 1e-2f;
    int ok_dot = dot_diff <= dot_tol;
    applog("ops: VMX128 vec_dot self-test %s (scalar=%.6f simd=%.6f diff=%.6g tol=%.6g)\n",
           ok_dot ? "PASS" : "FAILED", dot_scalar, dot_simd, dot_diff, dot_tol);

    for (int i = 0; i < VN; i++) vacc_scalar[i] += va[i] * 0.37f;
    vec_mac(vacc_simd, va, 0.37f, VN);
    float mac_max_diff = 0.0f;
    for (int i = 0; i < VN; i++) {
        float d = fabsf(vacc_scalar[i] - vacc_simd[i]);
        if (d > mac_max_diff) mac_max_diff = d;
    }
    int ok_mac = mac_max_diff <= 1e-3f;
    applog("ops: VMX128 vec_mac self-test %s (max diff=%.6g)\n", ok_mac ? "PASS" : "FAILED", mac_max_diff);

    int ok = ok_q8 && ok_q4 && ok_dot && ok_mac;
    applog("ops: VMX128 overall: %s\n", ok ? "using SIMD matmul/attention" : "falling back to scalar");
    g_use_simd = ok;

    /* The fast-exp path (see expf_vec4 above) is disabled: on real hardware
     * it gave no measurable speedup (matmuls dominate, not the transcendental
     * calls) while a model that previously answered coherently started
     * producing garbled output -- most likely the vec_re+Newton-Raphson
     * reciprocal silu() leans on, which never got its own self-test the way
     * expf_vec4 did. No upside to keep the risk for zero benefit; left
     * g_use_fast_exp at 0 (plain libm expf) rather than chase it further. */
    (void)expf_vec4_selftest();

    return ok;
}
#else
int ops_simd_selftest(void) { return 0; }
#endif
