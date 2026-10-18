#include "gguf.h"
#include "model.h"
#include "infer.h"
#include "tokenizer.h"
#include "http.h"
#include "threadpool.h"
#include "sample.h"
#include "ops.h"
#include "applog.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>
#ifdef XLM_CONSOLE
#include "xsdk/kernel.h"
#endif

static double now_secs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

/* Written only by the (single) request-handling thread, read by the stats
 * thread; plain volatiles are enough since these are simple display values,
 * not anything correctness-sensitive -- an occasionally stale read is fine. */
typedef struct {
    volatile int generating;
    volatile int tokens_done;
    volatile int tokens_total;
    volatile float tok_s;
    volatile int mem_free_mb;
} live_stats;

static live_stats g_stats = {0, 0, 0, 0.0f, 0};

static int query_mem_free_mb(void) {
#ifdef XLM_CONSOLE
    MM_QUERY_STATISTICS_RESULT st;
    st.size = sizeof(st);
    if (MmQueryStatistics(&st) == 0) {
        uint32_t page_kb = 4; /* Xenon's page size, confirmed in docs/HARDWARE.md */
        return (int)((st.title.available_pages * page_kb) / 1024);
    }
#endif
    return -1;
}

static void log_memory(void) {
    int mb = query_mem_free_mb();
    if (mb >= 0) applog("mem: %d MB free of the title's reservation\n", mb);
}

#define PORT 8080
#define STATS_PORT 8081
#define MAX_NEW_TOKENS 800 /* roughly an A4 page's worth of English prose */

/* A second listening socket + thread dedicated to GET /stats, so the page
 * can poll live progress while the main thread is deep inside a (slow,
 * single-threaded-by-design) /generate call and can't accept() again until
 * it returns. */
static void *stats_thread_main(void *arg) {
    (void)arg;
    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) return NULL;
    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(STATS_PORT);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) return NULL;
    if (listen(srv, 4) != 0) return NULL;

    for (;;) {
        struct sockaddr_in client;
        socklen_t clen = sizeof(client);
        int fd = accept(srv, (struct sockaddr *)&client, &clen);
        if (fd < 0) continue;

        /* Sampled right here, in this thread, concurrently with whatever the
         * main thread is doing -- a live snapshot of how many of the pool's
         * lanes (workers + main) are mid-matmul right now. There's no OS
         * load average to read on a single-title console, so this (not a
         * fabricated percentage) is what "CPU usage" means here. */
        int active = threadpool_active_lanes();
        int max_lanes = TP_NUM_WORKERS + 1;
        char body[320];
        int blen = snprintf(body, sizeof(body),
            "{\"generating\":%d,\"tokens_done\":%d,\"tokens_total\":%d,\"tok_s\":%.2f,\"mem_free_mb\":%d,"
            "\"active_lanes\":%d,\"max_lanes\":%d,\"cpu_percent\":%.0f}",
            g_stats.generating, g_stats.tokens_done, g_stats.tokens_total, g_stats.tok_s, g_stats.mem_free_mb,
            active, max_lanes, 100.0 * active / max_lanes);
        char hdr[256];
        int hlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
            "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", blen);
        send(fd, hdr, (size_t)hlen, 0);
        send(fd, body, (size_t)blen, 0);
        close(fd);
    }
    return NULL;
}

static const char PAGE[] =
"<!doctype html><html><head><meta charset=utf-8>"
"<title>LlmBox360</title>"
"<link rel=icon href=\"data:image/svg+xml,"
"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
"<text y='.9em' font-size='90'>\xf0\x9f\x8e\xae</text></svg>\">"
"<style>body{font-family:sans-serif;max-width:640px;margin:2em auto;padding:0 1em}"
"textarea{width:100%;height:4em;font-size:1em}button{font-size:1em;padding:.5em 1em}"
"pre{white-space:pre-wrap;background:#eee;padding:1em;min-height:3em}"
"#stats{display:flex;gap:1.5em;font-family:monospace;background:#222;color:#0f0;"
"padding:.6em 1em;border-radius:4px;margin-top:1em}"
"#stats span{opacity:.5}#stats b{opacity:1}#stats.idle{color:#666}"
"#minilog{font-family:monospace;font-size:.8em;max-height:8em;overflow:auto}"
"footer{margin-top:2em;color:#888;font-size:.8em;line-height:1.6;border-top:1px solid #ddd;padding-top:.5em}"
"</style>"
"</head><body>"
"<h1>LlmBox360 \xe2\x80\x94 Gemma 3 270M on Xbox 360</h1>"
"<textarea id=p>The capital of France is</textarea><br><br>"
"<button onclick=go()>Generate</button>"
"<p><i>Slow by design: this runs entirely on the console's own CPU.</i></p>"
"<pre id=out></pre>"
"<div id=stats class=idle>"
"<div><span>status</span> <b id=s_status>idle</b></div>"
"<div><span>tok/s</span> <b id=s_toks>-</b></div>"
"<div><span>tokens</span> <b id=s_tok>-</b></div>"
"<div><span>cpu</span> <b id=s_cpu>-</b></div>"
"<div><span>ram free</span> <b id=s_mem>-</b></div>"
"</div>"
"<p><a href=/log target=_blank>full log</a></p>"
"<pre id=minilog></pre>"
"<footer>"
"Gemma 3 270M IT (Q8_0 GGUF) &middot; native inference, hand-written in C, no llama.cpp/ggml<br>"
"Toolchain: xsdk (github.com/xenosworks/xsdk), GCC " __VERSION__ ", target powerpc-xsdk-elf (Xenon/VMX128)<br>"
"Built " __DATE__ " " __TIME__ "<br>"
"Made with Claude &middot; Directed with love by j0hann3sk"
"</footer>"
"<script>"
"let poller=null;"
"async function pollStats(){"
"  try{"
"    const r=await fetch('http://'+location.hostname+':8081/stats');"
"    const j=await r.json();"
"    document.getElementById('stats').className=j.generating?'':'idle';"
"    document.getElementById('s_status').textContent=j.generating?'generating':'idle';"
"    document.getElementById('s_toks').textContent=j.tok_s.toFixed(2)+' tok/s';"
"    document.getElementById('s_tok').textContent=j.tokens_done+' / '+j.tokens_total;"
"    document.getElementById('s_cpu').textContent=j.cpu_percent.toFixed(0)+'% ('+j.active_lanes+'/'+j.max_lanes+' threads)';"
"    document.getElementById('s_mem').textContent=j.mem_free_mb+' MB';"
"    if(!j.generating && poller){clearInterval(poller); poller=null;}"
"  }catch(e){}"
"}"
"async function pollLog(){"
"  try{"
"    const r=await fetch('/log'); const t=await r.text();"
"    const lines=t.split('\\n'); const tail=lines.slice(-8).join('\\n');"
"    document.getElementById('minilog').textContent=tail;"
"  }catch(e){}"
"}"
"async function go(){"
"  const out=document.getElementById('out'); out.textContent='';"
"  if(poller)clearInterval(poller);"
"  poller=setInterval(()=>{pollStats();pollLog();},500);"
"  const r=await fetch('/generate',{method:'POST',body:document.getElementById('p').value});"
"  const reader=r.body.getReader(); const dec=new TextDecoder();"
"  while(true){const {done,value}=await reader.read(); if(done)break;"
"    out.textContent+=dec.decode(value,{stream:true});}"
"  pollStats(); pollLog();"
"}"
"pollStats(); pollLog();"
"</script></body></html>";

static int32_t argmax(const float *logits, int n) {
    int32_t best = 0;
    float bv = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > bv) { bv = logits[i]; best = i; }
    return best;
}

static void handle_generate(gemma3_model *m, kv_cache *cache, float *logits, http_request *req) {
    char prompt[2048];
    size_t plen = req->body_len < sizeof(prompt) - 1 ? req->body_len : sizeof(prompt) - 1;
    memcpy(prompt, req->body, plen);
    prompt[plen] = '\0';

    http_begin_chunked_response(req->fd, 200, "OK", "text/plain; charset=utf-8");

    int32_t ids[256];
    int n_prompt = tokenize_encode(&m->gguf, prompt, ids, 256);
    if (n_prompt < 0) {
        http_write_chunk(req->fd, "[prompt too long]", 17);
        http_end_chunked_response(req->fd);
        return;
    }

    g_stats.generating = 1;
    g_stats.tokens_done = 0;
    g_stats.tokens_total = MAX_NEW_TOKENS;
    g_stats.tok_s = 0.0f;

    double t_start = now_secs();
    int pos = 0;
    for (; pos < n_prompt; pos++) {
        gemma3_forward(m, cache, ids[pos], pos, logits);
    }
    double t_prompt_done = now_secs();
    applog("generate: %d prompt tokens primed in %.2fs (%.2f tok/s)\n",
           n_prompt, t_prompt_done - t_start, n_prompt / (t_prompt_done - t_start));

    int n_generated = 0;
    /* 256, not 64: with replies now running to hundreds of tokens, a short
     * window let whole repeated phrases (not just single tokens) fall
     * outside the repetition penalty and loop -- seen for real: the same
     * two sentences recurring verbatim ~70+ tokens apart. */
    int32_t recent[256];
    int n_recent = 0;
    for (int step = 0; step < MAX_NEW_TOKENS && pos < MAX_CTX; step++, pos++) {
        int32_t next = sample_token(logits, m->n_vocab, m->gguf.token_types, m->gguf.eos_token_id,
                                     recent, n_recent, 0.8f, 1.3f, 40);
        if (n_recent < 256) recent[n_recent++] = next;
        else { memmove(recent, recent + 1, sizeof(int32_t) * 255); recent[255] = next; }
        char piece[64];
        int plen2 = tokenize_decode_one(&m->gguf, next, piece, sizeof(piece));
        if (plen2 > 0) http_write_chunk(req->fd, piece, (size_t)plen2);
        n_generated++;
        g_stats.tokens_done = n_generated;
        g_stats.tok_s = (float)(n_generated / (now_secs() - t_prompt_done));
        g_stats.mem_free_mb = query_mem_free_mb();
        if (next == m->gguf.eos_token_id) break;
        gemma3_forward(m, cache, next, pos, logits);
    }
    double t_end = now_secs();
    double gen_secs = t_end - t_prompt_done;
    applog("generate: %d tokens generated in %.2fs (%.2f tok/s)\n",
           n_generated, gen_secs, n_generated / gen_secs);
    log_memory();
    g_stats.generating = 0;

    http_end_chunked_response(req->fd);
}

int main(void) {
    gguf_model gg;
#ifdef XLM_CONSOLE
    const char *model_path = "game:\\gemma-3-270m-Q8_0.gguf";
#else
    const char *model_path = "/root/models/gemma-3-270m-Q8_0.gguf";
#endif
    applog_init();
    applog("loading %s ...\n", model_path);
    if (gguf_load(model_path, &gg) != 0) { fprintf(stderr, "load failed\n"); return 1; }

    gemma3_model m;
    if (gemma3_from_gguf(&m, &gg) != 0) { fprintf(stderr, "model wiring failed\n"); return 1; }
    applog("model ready: n_layer=%d n_vocab=%d\n", m.n_layer, m.n_vocab);

    kv_cache cache;
    if (kv_cache_init(&cache, &m) != 0) { fprintf(stderr, "kv cache alloc failed\n"); return 1; }
    if (threadpool_init() != 0) { fprintf(stderr, "threadpool init failed\n"); return 1; }
    sampler_init();
    ops_simd_selftest();
    float *logits = (float *)malloc(sizeof(float) * (size_t)m.n_vocab);
    g_stats.mem_free_mb = query_mem_free_mb();

    pthread_t stats_tid;
    pthread_create(&stats_tid, NULL, stats_thread_main, NULL);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) { fprintf(stderr, "socket() failed\n"); return 1; }

    int yes = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(PORT);
    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) { fprintf(stderr, "bind() failed\n"); return 1; }
    if (listen(srv, 4) != 0) { fprintf(stderr, "listen() failed\n"); return 1; }

    applog("listening on port %d\n", PORT);

    for (;;) {
        struct sockaddr_in client;
        socklen_t clen = sizeof(client);
        int fd = accept(srv, (struct sockaddr *)&client, &clen);
        if (fd < 0) continue;

        http_request req;
        if (http_read_request(fd, &req) == 0) {
            applog("%s %s\n", req.method, req.path);
            if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/") == 0) {
                http_write_response(fd, 200, "OK", "text/html; charset=utf-8", PAGE, sizeof(PAGE) - 1);
            } else if (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/log") == 0) {
                http_write_response(fd, 200, "OK", "text/plain; charset=utf-8", applog_buffer(), applog_length());
            } else if (strcmp(req.method, "POST") == 0 && strcmp(req.path, "/generate") == 0) {
                handle_generate(&m, &cache, logits, &req);
            } else {
                const char *msg = "not found";
                http_write_response(fd, 404, "Not Found", "text/plain", msg, strlen(msg));
            }
        }
        close(fd);
    }

    return 0;
}
