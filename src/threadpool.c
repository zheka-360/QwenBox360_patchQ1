#include "threadpool.h"
#include <pthread.h>
#include <stdlib.h>
#ifdef XLM_CONSOLE
#include "xsdk/thread.h"
#endif

typedef struct {
    tp_row_fn fn;
    void *ctx;
    int begin, end;
} tp_job;

static pthread_t g_threads[TP_NUM_WORKERS];
static pthread_mutex_t g_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wake = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_done = PTHREAD_COND_INITIALIZER;

static tp_job g_jobs[TP_NUM_WORKERS];
static volatile unsigned g_generation = 0;   /* bumped each parallel_for call, so a worker
                                               * that wakes spuriously knows whether there is
                                               * genuinely new work waiting for it */
static volatile unsigned g_worker_seen[TP_NUM_WORKERS];
static volatile int g_remaining = 0;         /* workers still running this generation's job */
static volatile int g_shutdown = 0;
static volatile int g_active_lanes = 0;      /* workers (+ the calling thread) inside fn() right now */

static void *worker_main(void *arg) {
    long id = (long)arg;
    unsigned my_seen = 0;

#ifdef XLM_CONSOLE
    /* Without this, a newly created thread stays on its creator's hardware
     * thread (xsdk/thread.h), so all pool workers would otherwise pile onto
     * hardware thread 0 alongside main -- zero real parallelism, pure
     * synchronization overhead on top. Hardware thread 0 is main's; workers
     * take 1 through TP_NUM_WORKERS (Xenon pairs {0,1} {2,3} {4,5} per core,
     * so this also spreads workers across all three physical cores first). */
    xsdk_thread_move((uint32_t)(id + 1));
#endif

    for (;;) {
        pthread_mutex_lock(&g_mutex);
        while (!g_shutdown && g_worker_seen[id] == g_generation) {
            pthread_cond_wait(&g_wake, &g_mutex);
        }
        if (g_shutdown) { pthread_mutex_unlock(&g_mutex); break; }
        my_seen = g_generation;
        g_worker_seen[id] = my_seen;
        tp_job job = g_jobs[id];
        pthread_mutex_unlock(&g_mutex);

        __sync_fetch_and_add(&g_active_lanes, 1);
        job.fn(job.ctx, job.begin, job.end);
        __sync_fetch_and_sub(&g_active_lanes, 1);

        pthread_mutex_lock(&g_mutex);
        g_remaining--;
        if (g_remaining == 0) pthread_cond_signal(&g_done);
        pthread_mutex_unlock(&g_mutex);
    }
    return NULL;
}

int threadpool_init(void) {
    for (int i = 0; i < TP_NUM_WORKERS; i++) g_worker_seen[i] = 0;
    for (long i = 0; i < TP_NUM_WORKERS; i++) {
        if (pthread_create(&g_threads[i], NULL, worker_main, (void *)i) != 0) return -1;
    }
    return 0;
}

void threadpool_parallel_for(int n_rows, tp_row_fn fn, void *ctx) {
    int n_chunks = TP_NUM_WORKERS + 1; /* workers + the calling thread */
    int base = n_rows / n_chunks;
    int extra = n_rows % n_chunks;
    int pos = 0;

    pthread_mutex_lock(&g_mutex);
    g_generation++;
    g_remaining = TP_NUM_WORKERS;
    for (int i = 0; i < TP_NUM_WORKERS; i++) {
        int len = base + (i < extra ? 1 : 0);
        g_jobs[i].fn = fn;
        g_jobs[i].ctx = ctx;
        g_jobs[i].begin = pos;
        g_jobs[i].end = pos + len;
        pos += len;
    }
    pthread_cond_broadcast(&g_wake);
    pthread_mutex_unlock(&g_mutex);

    /* The calling thread does the last chunk itself instead of idling. */
    int my_len = base + (TP_NUM_WORKERS < extra ? 1 : 0);
    __sync_fetch_and_add(&g_active_lanes, 1);
    fn(ctx, pos, pos + my_len);
    __sync_fetch_and_sub(&g_active_lanes, 1);

    pthread_mutex_lock(&g_mutex);
    while (g_remaining > 0) pthread_cond_wait(&g_done, &g_mutex);
    pthread_mutex_unlock(&g_mutex);
}

int threadpool_active_lanes(void) {
    return g_active_lanes;
}

void threadpool_shutdown(void) {
    pthread_mutex_lock(&g_mutex);
    g_shutdown = 1;
    pthread_cond_broadcast(&g_wake);
    pthread_mutex_unlock(&g_mutex);
    for (int i = 0; i < TP_NUM_WORKERS; i++) pthread_join(g_threads[i], NULL);
}
