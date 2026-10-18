#ifndef XLM_THREADPOOL_H
#define XLM_THREADPOOL_H

/* A tiny fixed-size persistent thread pool, built once and reused for every
 * matmul in the forward pass (spawning pthreads per call would cost more
 * than the matmuls it's meant to speed up). Splits row ranges of ops.c's
 * dominant cost -- matmul_q8_0/matmul_f32 -- statically across workers. */

#define TP_NUM_WORKERS 5 /* + the calling thread = 6, matching Xenon's hardware threads */

typedef void (*tp_row_fn)(void *ctx, int row_begin, int row_end);

/* Starts the worker threads. Call once, before any parallel_for. */
int threadpool_init(void);

/* Splits [0, n_rows) into TP_NUM_WORKERS+1 chunks, runs fn(ctx, begin, end)
 * for each chunk across the pool plus the calling thread, and returns once
 * every chunk is done. fn must be safe to call concurrently for disjoint
 * row ranges (true of matmul_q8_0/matmul_f32: each output row is independent). */
void threadpool_parallel_for(int n_rows, tp_row_fn fn, void *ctx);

void threadpool_shutdown(void);

/* How many of the TP_NUM_WORKERS+1 lanes (workers plus the calling thread)
 * are inside a row-range right now -- the closest honest stand-in for "CPU
 * usage" this single-title environment has: there's no OS-level load
 * average to read, since nothing else is running to measure against. */
int threadpool_active_lanes(void);

#endif
