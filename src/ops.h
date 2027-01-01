/* Minimal, portable (newlib/PowerPC-friendly) tensor math kernels for a
 * Gemma-3-style transformer forward pass. No SIMD, no threading: these are
 * plain scalar C loops, written to compile anywhere a C17 compiler and libm
 * exist. Not fast, but correct and easy to verify. */
#ifndef XLM_OPS_H
#define XLM_OPS_H

#include <stddef.h>
#include <stdint.h>

/* y = x / rms(x) * weight, elementwise, over n elements. weight already
 * carries Gemma3's "+1.0" conversion-time shift baked in -- multiply as-is. */
void rmsnorm(float *y, const float *x, const float *weight, int n, float eps);

/* y[o] = sum_i w_row[o][i] * x[i], for o in [0, n_out), i in [0, n_in).
 * w_q8_0 holds n_out rows, each row n_in/32 blocks of {fp16 scale, 32 int8}. */
void matmul_q8_0(float *y, const void *w_q8_0, const float *x, int n_in, int n_out);

/* Same, for Q4_0-quantized weights (n_in/32 blocks of {fp16 scale, 16 bytes
 * of packed 4-bit values}, scalar only for now -- no VMX128 path yet). */
void matmul_q4_0(float *y, const void *w_q4_0, const float *x, int n_in, int n_out);
void matmul_q4_0_mt(float *y, const void *w_q4_0, const float *x, int n_in, int n_out);
void matmul_q1_0(float *y, const void *w_q1_0, const float *x, int n_in, int n_out);
void matmul_q1_0_mt(float *y, const void *w_q1_0, const float *x, int n_in, int n_out);
void matmul_q2_0(float *y, const void *w_q2_0, const float *x, int n_in, int n_out);
void matmul_q2_0_mt(float *y, const void *w_q2_0, const float *x, int n_in, int n_out);

/* Same, but the weight matrix is already plain f32 (row-major, n_out rows of
 * n_in floats) -- used for the handful of tensors stored unquantized. */
void matmul_f32(float *y, const float *w, const float *x, int n_in, int n_out);

/* Thread-pool-parallel versions (see threadpool.h): split n_out rows across
 * Xenon's hardware threads. Call threadpool_init() once before using these. */
void matmul_q8_0_mt(float *y, const void *w_q8_0, const float *x, int n_in, int n_out);
void matmul_f32_mt(float *y, const float *w, const float *x, int n_in, int n_out);

/* In-place NEOX-style RoPE over one head's vector (n_dims, normally the full
 * head dim), at absolute position pos, with the given frequency base. */
void rope_neox(float *vec, int n_dims, int pos, float freq_base);

/* sum(a[i]*b[i]) over n elements -- the attention score dot product.
 * acc[i] += v[i]*w over n elements -- the attention-weighted V accumulate.
 * VMX128-accelerated when available; both need `a`/`b`/`acc`/`v` 16-byte
 * aligned and n a multiple of 4 for the fast path to actually engage on
 * every element (a scalar tail handles any remainder either way), which
 * holds for every call site here since head dims are always a multiple of
 * 4 and the buffers they index into are allocated 16-byte aligned. */
float vec_dot(const float *a, const float *b, int n);
void vec_mac(float *acc, const float *v, float w, int n);

/* In-place softmax over n elements. */
void softmax(float *x, int n);

/* ggml's tanh-approximation GELU, elementwise, y[i] = gelu(x[i]). */
void gelu(float *y, const float *x, int n);

/* y[i] = x[i] * sigmoid(x[i]), elementwise -- Qwen3's FFN activation. */
void silu(float *y, const float *x, int n);

/* y[i] = a[i] + b[i] / y[i] = a[i] * b[i], elementwise.
 * Named elemwise_* rather than the more obvious vec_add/vec_mul because
 * those are reserved AltiVec intrinsic names once <altivec.h> is in scope
 * (ops.c includes it for the console build) -- colliding with them breaks
 * the build with confusing errors. */
void elemwise_add(float *y, const float *a, const float *b, int n);
void elemwise_mul(float *y, const float *a, const float *b, int n);
void elemwise_scale(float *y, const float *x, float s, int n);

/* IEEE754 half-precision -> float, used to decode Q8_0 block scales. */
float fp16_to_f32(uint16_t h);

/* float -> IEEE754 half-precision (round toward zero, flushes subnormals to
 * zero): used for Qwen3's fp16 KV cache, which halves that cache's memory
 * cost so a longer context fits in the console's tight RAM budget. Values
 * attention actually produces (post-RoPE, unit-scale-ish) never approach
 * half-precision's range limits, so the precision loss is the only real
 * cost -- acceptable for attention scores the same way the Q4_0/Q8_0 weight
 * quantization already is. */
uint16_t f32_to_fp16(float f);

/* Runs the VMX128 Q8_0 kernel against synthetic test vectors and compares it
 * element-by-element to the scalar reference. Returns 1 and switches
 * matmul_q8_0/_mt to the SIMD path only if every comparison matches within
 * tolerance; returns 0 (and leaves the scalar path in place) otherwise. Call
 * once at startup, before the first real matmul. On a non-console build
 * (no VMX128), always returns 0. */
int ops_simd_selftest(void);

#endif
