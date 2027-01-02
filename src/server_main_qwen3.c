#include "gguf.h"
#include "model_qwen3.h"
#include "infer_qwen3.h"
#include "tokenizer_bpe.h"
#include "http.h"
#include "threadpool.h"
#include "sample.h"
#include "ops.h"
#include "applog.h"
#include "console_display.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <time.h>
#include <pthread.h>
#ifdef XLM_CONSOLE
#include "xsdk/kernel.h"
#include "xsdk/thread.h"
#endif

static void sleep_ms(unsigned ms) {
#ifdef XLM_CONSOLE
    xsdk_thread_sleep(ms);
#else
    usleep(ms * 1000);
#endif
}

static double now_secs(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

typedef struct {
    volatile int generating;
    volatile int tokens_done;
    volatile int tokens_total;
    volatile float tok_s;
    volatile int mem_free_mb;
} live_stats;

static live_stats g_stats = {0, 0, 0, 0.0f, 0};

/* Set by POST /stop, checked once a token in handle_generate's loop; cleared at the start of the next generate.
 * MAX_NEW_TOKENS already caps a reply, but at ~1 tok/s that's minutes someone may not want to wait out. */
static volatile int g_stop_requested = 0;

/* The current (or most recent) reply's text, grown token-by-token in
 * handle_generate and read by the HDMI console thread -- single writer,
 * occasional-reader, same benign-staleness tradeoff as live_stats above. */
#define LAST_OUTPUT_CAP 4096
static char g_last_output[LAST_OUTPUT_CAP];
static volatile size_t g_last_output_len = 0;

/* Shows as "unknown (open the page once)" on the HDMI screen until the first request's Host header fills it in --
 * see the comment by where that happens (main()'s accept loop). getsockname() doesn't work for this on this
 * network stack (neither on the listener nor on a connect()'d socket -- tried both), and xsdk exposes nothing
 * lower-level, so there's no way to know it before a browser has said so. */
static char g_local_ip[64] = "unknown (open the page once)";

static int query_mem_free_mb(void) {
#ifdef XLM_CONSOLE
    MM_QUERY_STATISTICS_RESULT st;
    st.size = sizeof(st);
    if (MmQueryStatistics(&st) == 0) {
        uint32_t page_kb = 4;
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
#define MAX_NEW_TOKENS 200 /* Q3_MAX_CTX=256 total, leaving headroom for the prompt */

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

        /* This thread has its own socket, so it keeps answering even while the main thread is deep inside a
         * (synchronous, single-request-at-a-time) /generate call -- the only way a Stop button can actually reach
         * the server while a reply is still being generated. */
        http_request req;
        if (http_read_request(fd, &req) == 0 && strcmp(req.method, "POST") == 0 && strcmp(req.path, "/stop") == 0) {
            g_stop_requested = 1;
            const char *msg = "stopping";
            char hdr[160];
            int hlen = snprintf(hdr, sizeof(hdr),
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: %d\r\n"
                "Access-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n", (int)strlen(msg));
            send(fd, hdr, (size_t)hlen, 0);
            send(fd, msg, strlen(msg), 0);
            close(fd);
            continue;
        }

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

/* Copies the last max_lines lines (or fewer, if the buffer holds less) of a nul-terminated string into out. */
static void tail_lines(const char *buf, int max_lines, char *out, size_t out_cap) {
    size_t len = strlen(buf);
    if (len == 0) { out[0] = '\0'; return; }
    size_t start = len;
    int lines = 0;
    while (start > 0) {
        start--;
        if (buf[start] == '\n') {
            lines++;
            if (lines > max_lines) { start++; break; }
        }
    }
    size_t n = len - start;
    if (n >= out_cap) { start = len - (out_cap - 1); n = out_cap - 1; }
    memcpy(out, buf + start, n);
    out[n] = '\0';
}

#define CONSOLE_UPDATE_MS 700
static const char *g_active_model_name = "Bonsai 2B / 1.7B (Q1_0)";

/* Redraws the HDMI text screen a few times a second with the version/build, the web UI's URL, the log's tail and
 * the current (or last) reply's tail -- the things asked for once we had a screen to put them on. */
static void *console_thread_main(void *arg) {
    (void)arg;
    if (console_display_init() != 0) return NULL;

        char version_line[112];
    snprintf(version_line, sizeof(version_line), "%s | xsdk, GCC %s | built %s %s",
             g_active_model_name, __VERSION__, __DATE__, __TIME__);

    char log_tail[2048];
    char out_tail[2048];
    char url_line[96];
    for (;;) {
        /* Rebuilt every tick, not once: the UDP-connect trick at startup can come back 0.0.0.0 before the network
         * stack has picked a route, and accept() on the HTTP port (main()) fills g_local_ip in for real the moment
         * a client connects -- so this keeps catching up until it's right. */
        snprintf(url_line, sizeof(url_line), "http://%s:8080", g_local_ip);
        tail_lines(applog_buffer(), 10, log_tail, sizeof(log_tail));

        size_t len = g_last_output_len;
        size_t show = sizeof(out_tail) - 1;
        size_t start = len > show ? len - show : 0;
        size_t n = len - start;
        memcpy(out_tail, g_last_output + start, n);
        out_tail[n] = '\0';

        console_display_update(version_line, url_line, log_tail, out_tail);
        sleep_ms(CONSOLE_UPDATE_MS);
    }
    return NULL;
}

static const char PAGE[] =
"<!doctype html><html><head><meta charset=utf-8>"
"<title>LlmBox360</title>"
"<link rel=icon href=\"data:image/svg+xml;base64,"
"PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA5MjAgMjIwIiByb2xlPSJpbWciIGFy"
"aWEtbGFiZWxsZWRieT0idGl0bGUgZGVzYyI+CiAgPHRpdGxlIGlkPSJ0aXRsZSI+UXdlbkJveDM2MCBoeWJyaWQgbG9nbzwvdGl0"
"bGU+CiAgPGRlc2MgaWQ9ImRlc2MiPkEgZ3JlZW4gYW5kIGNocm9tZSB0ZXJtaW5hbCBlbWJsZW0gd2l0aCBhIGxhdGUtMjAwMHMg"
"Y29uc29sZS1zdHlsZSBRd2VuQm94MzYwIHdvcmRtYXJrLjwvZGVzYz4KICA8ZGVmcz4KICAgIDxsaW5lYXJHcmFkaWVudCBpZD0i"
"cmluZ1JlZCIgeDE9IjAiIHkxPSIwIiB4Mj0iMSIgeTI9IjEiPgogICAgICA8c3RvcCBvZmZzZXQ9IjAiIHN0b3AtY29sb3I9IiNm"
"ZjdhNjciLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIuNDIiIHN0b3AtY29sb3I9IiNlMzI2MWIiLz4KICAgICAgPHN0b3Agb2Zmc2V0"
"PSIxIiBzdG9wLWNvbG9yPSIjOGUwODA0Ii8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGxpbmVhckdyYWRpZW50IGlkPSJy"
"aW5nQ2hyb21lIiB4MT0iMCIgeTE9IjAiIHgyPSIwIiB5Mj0iMSI+CiAgICAgIDxzdG9wIG9mZnNldD0iMCIgc3RvcC1jb2xvcj0i"
"I2ZmZmZmZiIvPgogICAgICA8c3RvcCBvZmZzZXQ9Ii4zNCIgc3RvcC1jb2xvcj0iIzlkYTNhNiIvPgogICAgICA8c3RvcCBvZmZz"
"ZXQ9Ii41MiIgc3RvcC1jb2xvcj0iI2Y1ZjZmNiIvPgogICAgICA8c3RvcCBvZmZzZXQ9IjEiIHN0b3AtY29sb3I9IiM1ZDYzNjYi"
"Lz4KICAgIDwvbGluZWFyR3JhZGllbnQ+CiAgICA8bGluZWFyR3JhZGllbnQgaWQ9IndvcmRDaHJvbWUiIHgxPSIwIiB5MT0iMCIg"
"eDI9IjAiIHkyPSIxIj4KICAgICAgPHN0b3Agb2Zmc2V0PSIwIiBzdG9wLWNvbG9yPSIjMjUyOTJiIi8+CiAgICAgIDxzdG9wIG9m"
"ZnNldD0iLjUiIHN0b3AtY29sb3I9IiM1ZjY2NjkiLz4KICAgICAgPHN0b3Agb2Zmc2V0PSIxIiBzdG9wLWNvbG9yPSIjMjAyNDI2"
"Ii8+CiAgICA8L2xpbmVhckdyYWRpZW50PgogICAgPGZpbHRlciBpZD0ic29mdFNoYWRvdyIgeD0iLTI1JSIgeT0iLTI1JSIgd2lk"
"dGg9IjE1MCUiIGhlaWdodD0iMTYwJSI+CiAgICAgIDxmZURyb3BTaGFkb3cgZHg9IjAiIGR5PSI1IiBzdGREZXZpYXRpb249IjUi"
"IGZsb29kLWNvbG9yPSIjMDAwMDAwIiBmbG9vZC1vcGFjaXR5PSIuMjgiLz4KICAgIDwvZmlsdGVyPgogICAgPGZpbHRlciBpZD0i"
"cmVkR2xvdyIgeD0iLTQwJSIgeT0iLTQwJSIgd2lkdGg9IjE4MCUiIGhlaWdodD0iMTgwJSI+CiAgICAgIDxmZUdhdXNzaWFuQmx1"
"ciBzdGREZXZpYXRpb249IjMuNSIgcmVzdWx0PSJibHVyIi8+CiAgICAgIDxmZU1lcmdlPjxmZU1lcmdlTm9kZSBpbj0iYmx1ciIv"
"PjxmZU1lcmdlTm9kZSBpbj0iU291cmNlR3JhcGhpYyIvPjwvZmVNZXJnZT4KICAgIDwvZmlsdGVyPgogIDwvZGVmcz4KCiAgPCEt"
"LSBGb3VyLXBhcnQgY29uc29sZSBwb3dlciByaW5nLiBUaHJlZSBpbGx1bWluYXRlZCBxdWFkcmFudHMgcmVmZXJlbmNlIHRoZSBS"
"Uk9ELiAtLT4KICA8ZyB0cmFuc2Zvcm09InRyYW5zbGF0ZSgyMiAyMikiIGZpbHRlcj0idXJsKCNzb2Z0U2hhZG93KSI+CiAgICA8"
"Y2lyY2xlIGN4PSI4OCIgY3k9Ijg4IiByPSI4MCIgZmlsbD0idXJsKCNyaW5nQ2hyb21lKSIvPgogICAgPGNpcmNsZSBjeD0iODgi"
"IGN5PSI4OCIgcj0iNjkiIGZpbGw9IiMyNTI5MmIiIHN0cm9rZT0iIzczNzk3YyIgc3Ryb2tlLXdpZHRoPSIzIi8+CgogICAgPCEt"
"LSBVbmxpdCB1cHBlci1yaWdodCBxdWFkcmFudCAtLT4KICAgIDxwYXRoIGQ9Ik05OCAyMGE2OSA2OSAwIDAgMSA1OCA1OCIgZmls"
"bD0ibm9uZSIgc3Ryb2tlPSIjM2U0NDQ3IiBzdHJva2Utd2lkdGg9IjEzIiBzdHJva2UtbGluZWNhcD0iYnV0dCIvPgogICAgPHBh"
"dGggZD0iTTEwMCAyM2E2NiA2NiAwIDAgMSA1MyA1MyIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjNzY3ZDgwIiBzdHJva2Utd2lkdGg9"
"IjIiIG9wYWNpdHk9Ii41NSIvPgoKICAgIDwhLS0gVGhyZWUgcmVkIGVycm9yIHF1YWRyYW50czogdXBwZXItbGVmdCwgbG93ZXIt"
"bGVmdCBhbmQgbG93ZXItcmlnaHQgLS0+CiAgICA8ZyBmaWxsPSJub25lIiBzdHJva2U9InVybCgjcmluZ1JlZCkiIHN0cm9rZS13"
"aWR0aD0iMTMiIHN0cm9rZS1saW5lY2FwPSJidXR0IiBmaWx0ZXI9InVybCgjcmVkR2xvdykiPgogICAgICA8cGF0aCBkPSJNNzgg"
"MjBhNjkgNjkgMCAwIDAtNTggNTgiLz4KICAgICAgPHBhdGggZD0iTTIwIDk4YTY5IDY5IDAgMCAwIDU4IDU4Ii8+CiAgICAgIDxw"
"YXRoIGQ9Ik05OCAxNTZhNjkgNjkgMCAwIDAgNTgtNTgiLz4KICAgIDwvZz4KICAgIDxnIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2Zm"
"YjBhNSIgc3Ryb2tlLXdpZHRoPSIyIiBvcGFjaXR5PSIuNjUiPgogICAgICA8cGF0aCBkPSJNNzYgMjRhNjUgNjUgMCAwIDAtNTIg"
"NTIiLz4KICAgICAgPHBhdGggZD0iTTI0IDEwMGE2NSA2NSAwIDAgMCA1MiA1MiIvPgogICAgICA8cGF0aCBkPSJNMTAwIDE1MmE2"
"NSA2NSAwIDAgMCA1Mi01MiIvPgogICAgPC9nPgoKICAgIDxjaXJjbGUgY3g9Ijg4IiBjeT0iODgiIHI9IjQ1IiBmaWxsPSIjMTUx"
"NzE4IiBzdHJva2U9IiNlZmYxZjEiIHN0cm9rZS13aWR0aD0iMyIvPgogICAgPGNpcmNsZSBjeD0iODgiIGN5PSI4OCIgcj0iMzki"
"IGZpbGw9Im5vbmUiIHN0cm9rZT0iIzQ1NGI0ZSIgc3Ryb2tlLXdpZHRoPSIyIi8+CiAgICA8cGF0aCBkPSJNNTcgNjJsMjcgMjUt"
"MjcgMjVNOTMgMTE0aDI3IiBmaWxsPSJub25lIiBzdHJva2U9IiNmMWYzZjMiIHN0cm9rZS13aWR0aD0iOSIgc3Ryb2tlLWxpbmVj"
"YXA9InJvdW5kIiBzdHJva2UtbGluZWpvaW49InJvdW5kIi8+CiAgICA8cGF0aCBkPSJNNTQgNTNjMTgtMTQgNTEtMTggNzQtNSIg"
"ZmlsbD0ibm9uZSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjQiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCIgb3BhY2l0eT0i"
"LjE4Ii8+CiAgPC9nPgoKICA8IS0tIFdpZGUsIGNsZWFuIHdvcmRtYXJrIG1vZGVsZWQgb24gbGF0ZS0yMDAwcyBjb25zb2xlIGJy"
"YW5kaW5nLiAtLT4KICA8ZyBmb250LWZhbWlseT0iVHJlYnVjaGV0IE1TLCBTZWdvZSBVSSwgQXJpYWwsIHNhbnMtc2VyaWYiPgog"
"ICAgPHRleHQgeD0iMjMwIiB5PSIxMTYiIGZpbGw9InVybCgjd29yZENocm9tZSkiIGZvbnQtc2l6ZT0iNzgiIGZvbnQtd2VpZ2h0"
"PSI2MDAiIGxldHRlci1zcGFjaW5nPSItNSI+CiAgICAgIFF3ZW5Cb3g8dHNwYW4gZHg9IjgiIGZpbGw9IiM2OWE5MTQiIGZvbnQt"
"d2VpZ2h0PSI3MDAiPjM2MDwvdHNwYW4+CiAgICA8L3RleHQ+CiAgICA8cGF0aCBkPSJNMjM2IDEzOGg2MjAiIHN0cm9rZT0iI2M0"
"YzdjOCIgc3Ryb2tlLXdpZHRoPSIyIi8+CiAgICA8cGF0aCBkPSJNMjM2IDEzOGgxNzciIHN0cm9rZT0iIzc4YjgyMCIgc3Ryb2tl"
"LXdpZHRoPSI0Ii8+CiAgICA8dGV4dCB4PSIyMzciIHk9IjE2OCIgZmlsbD0iIzczNzk3YyIgZm9udC1zaXplPSIxOCIgZm9udC13"
"ZWlnaHQ9IjcwMCIgbGV0dGVyLXNwYWNpbmc9IjUiPgogICAgICBRV0VOMyAwLjZCIMK3IE5BVElWRSBYQk9YIDM2MCBJTkZFUkVO"
"Q0UKICAgIDwvdGV4dD4KICA8L2c+Cjwvc3ZnPgo="
"\">"
"<style>body{font-family:sans-serif;max-width:640px;margin:2em auto;padding:0 1em}"
"textarea{width:100%;height:4em;font-size:1em}button{font-size:1em;padding:.5em 1em}"
"pre{white-space:pre-wrap;background:#eee;padding:1em;min-height:3em}"
"#stats{display:flex;gap:1.5em;font-family:monospace;background:#222;color:#0f0;"
"padding:.6em 1em;border-radius:4px;margin-top:1em}"
"#stats span{opacity:.5}#stats b{opacity:1}#stats.idle{color:#666}"
"#minilog{font-family:monospace;font-size:.8em;max-height:8em;overflow:auto}"
"footer{margin-top:2em;color:#888;font-size:.8em;line-height:1.6;border-top:1px solid #ddd;padding-top:.5em}"
"#logo{display:block;width:100%;max-width:440px;height:auto;margin:0 auto 1em}"
"</style>"
"</head><body>"
"<svg id='logo' xmlns='http://www.w3.org/2000/svg' viewBox='0 0 920 220' role='img' aria-labelledby='title desc'>"
"<title id='title'>QwenBox360 hybrid logo</title>"
"<desc id='desc'>A green and chrome terminal emblem with a late-2000s console-style QwenBox360 wordmark.</desc>"
"<defs>"
"<linearGradient id='ringRed' x1='0' y1='0' x2='1' y2='1'>"
"<stop offset='0' stop-color='#ff7a67'/>"
"<stop offset='.42' stop-color='#e3261b'/>"
"<stop offset='1' stop-color='#8e0804'/>"
"</linearGradient>"
"<linearGradient id='ringChrome' x1='0' y1='0' x2='0' y2='1'>"
"<stop offset='0' stop-color='#ffffff'/>"
"<stop offset='.34' stop-color='#9da3a6'/>"
"<stop offset='.52' stop-color='#f5f6f6'/>"
"<stop offset='1' stop-color='#5d6366'/>"
"</linearGradient>"
"<linearGradient id='wordChrome' x1='0' y1='0' x2='0' y2='1'>"
"<stop offset='0' stop-color='#25292b'/>"
"<stop offset='.5' stop-color='#5f6669'/>"
"<stop offset='1' stop-color='#202426'/>"
"</linearGradient>"
"<filter id='softShadow' x='-25%' y='-25%' width='150%' height='160%'>"
"<feDropShadow dx='0' dy='5' stdDeviation='5' flood-color='#000000' flood-opacity='.28'/>"
"</filter>"
"<filter id='redGlow' x='-40%' y='-40%' width='180%' height='180%'>"
"<feGaussianBlur stdDeviation='3.5' result='blur'/>"
"<feMerge><feMergeNode in='blur'/><feMergeNode in='SourceGraphic'/></feMerge>"
"</filter>"
"</defs>"
"<g transform='translate(22 22)' filter='url(#softShadow)'>"
"<circle cx='88' cy='88' r='80' fill='url(#ringChrome)'/>"
"<circle cx='88' cy='88' r='69' fill='#25292b' stroke='#73797c' stroke-width='3'/>"
"<path d='M98 20a69 69 0 0 1 58 58' fill='none' stroke='#3e4447' stroke-width='13' stroke-linecap='butt'/>"
"<path d='M100 23a66 66 0 0 1 53 53' fill='none' stroke='#767d80' stroke-width='2' opacity='.55'/>"
"<g fill='none' stroke='url(#ringRed)' stroke-width='13' stroke-linecap='butt' filter='url(#redGlow)'>"
"<path d='M78 20a69 69 0 0 0-58 58'/>"
"<path d='M20 98a69 69 0 0 0 58 58'/>"
"<path d='M98 156a69 69 0 0 0 58-58'/>"
"</g>"
"<g fill='none' stroke='#ffb0a5' stroke-width='2' opacity='.65'>"
"<path d='M76 24a65 65 0 0 0-52 52'/>"
"<path d='M24 100a65 65 0 0 0 52 52'/>"
"<path d='M100 152a65 65 0 0 0 52-52'/>"
"</g>"
"<circle cx='88' cy='88' r='45' fill='#151718' stroke='#eff1f1' stroke-width='3'/>"
"<circle cx='88' cy='88' r='39' fill='none' stroke='#454b4e' stroke-width='2'/>"
"<path d='M57 62l27 25-27 25M93 114h27' fill='none' stroke='#f1f3f3' stroke-width='9' stroke-linecap='round' stroke-linejoin='round'/>"
"<path d='M54 53c18-14 51-18 74-5' fill='none' stroke='#fff' stroke-width='4' stroke-linecap='round' opacity='.18'/>"
"</g>"
"<g font-family='Trebuchet MS, Segoe UI, Arial, sans-serif'>"
"<text x='230' y='116' fill='url(#wordChrome)' font-size='78' font-weight='600' letter-spacing='-5'>"
"QwenBox<tspan dx='8' fill='#69a914' font-weight='700'>360</tspan>"
"</text>"
"<path d='M236 138h620' stroke='#c4c7c8' stroke-width='2'/>"
"<path d='M236 138h177' stroke='#78b820' stroke-width='4'/>"
"<text x='237' y='168' fill='#73797c' font-size='18' font-weight='700' letter-spacing='5'>"
"BONSAI 2B / 1.7B (Q1_0 / Q2_0) \xc2\xb7 NATIVE XBOX 360 INFERENCE"
"</text>"
"</g>"
"</svg>"
"<textarea id=p>What is the capital of Austria?</textarea><br><br>"
"<button onclick=go()>Generate</button> "
"<button id=stopbtn onclick=stop() disabled>Stop</button>"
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
"Bonsai 2B / 1.7B (Q1_0 / Q2_0) / Qwen3 0.6B &middot; native inference, hand-written in C, no llama.cpp/ggml<br>"
"Toolchain: xsdk (https://github.com), GCC " __VERSION__ ", target powerpc-xsdk-elf (Xenon/VMX128)<br>"
"Built " __DATE__ " " __TIME__ "<br>"
"1-bit Q1_0 patch by zheka-360 &middot; Original directed by j0hann3sk"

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
"    document.getElementById('stopbtn').disabled=!j.generating;"
"    if(!j.generating && poller){clearInterval(poller); poller=null;}"
"  }catch(e){}"
"}"
"async function stop(){"
"  try{ await fetch('http://'+location.hostname+':8081/stop',{method:'POST'}); }catch(e){}"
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
"  document.getElementById('stopbtn').disabled=false;"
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

/* Qwen3's own special tokens (confirmed present in this GGUF's vocab):
 * <|im_start|> 151644, <|im_end|> 151645 (== eos_token_id), <think> 151667,
 * </think> 151668. Plain text completion (what this used to send) isn't
 * the format Qwen3 was tuned on, and left to its own devices as a
 * "thinking" checkpoint it free-associates through a reasoning block before
 * ever answering -- wandering quiz-style tangents instead of just saying
 * "Vienna". Wrapping the prompt in the real ChatML turn structure, *and*
 * pre-closing an empty <think></think> block before the assistant's reply
 * starts, is Qwen3's own documented way to skip the reasoning phase: the
 * model continues straight past the already-closed tag instead of opening
 * one itself. Built by hand (not through bpe_tokenize_encode) because these
 * four are literal control tokens, not text to run through BPE. */
#define QWEN_IM_START 151644
#define QWEN_IM_END   151645
#define QWEN_THINK_OPEN  151667
#define QWEN_THINK_CLOSE 151668

static int build_chat_prompt(const gguf_model *g, const char *user_text, int32_t *out_ids, int max_ids) {
    int n = 0;
    int32_t tmp[256];

#define PUT(id) do { if (n >= max_ids) return -1; out_ids[n++] = (id); } while (0)
#define PUT_TEXT(str) do { \
        int tn = bpe_tokenize_encode_raw(g, (str), tmp, 256); \
        if (tn < 0) return -1; \
        for (int i = 0; i < tn; i++) PUT(tmp[i]); \
    } while (0)

    PUT(QWEN_IM_START);
    PUT_TEXT("user\n");
    PUT_TEXT(user_text);
    PUT(QWEN_IM_END);
    PUT_TEXT("\n");
    PUT(QWEN_IM_START);
    PUT_TEXT("assistant\n");
    PUT(QWEN_THINK_OPEN);
    PUT_TEXT("\n\n");
    PUT(QWEN_THINK_CLOSE);
    PUT_TEXT("\n\n");

#undef PUT
#undef PUT_TEXT
    return n;
}

static void handle_generate(qwen3_model *m, qwen3_kv_cache *cache, float *logits, http_request *req) {
    char prompt[2048];
    size_t plen = req->body_len < sizeof(prompt) - 1 ? req->body_len : sizeof(prompt) - 1;
    memcpy(prompt, req->body, plen);
    prompt[plen] = '\0';

    http_begin_chunked_response(req->fd, 200, "OK", "text/plain; charset=utf-8");

    int32_t ids[256];
    int n_prompt = build_chat_prompt(&m->gguf, prompt, ids, 256);
    if (n_prompt < 0) {
        http_write_chunk(req->fd, "[prompt too long]", 17);
        http_end_chunked_response(req->fd);
        return;
    }

    g_stats.generating = 1;
    g_stats.tokens_done = 0;
    g_stats.tokens_total = MAX_NEW_TOKENS;
    g_stats.tok_s = 0.0f;
    g_last_output_len = 0;
    g_stop_requested = 0;

    double t_start = now_secs();
    int pos = 0;
    for (; pos < n_prompt; pos++) {
        qwen3_forward(m, cache, ids[pos], pos, logits);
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
    for (int step = 0; step < MAX_NEW_TOKENS && pos < Q3_MAX_CTX; step++, pos++) {
        int32_t next = sample_token(logits, m->n_vocab, m->gguf.token_types, m->gguf.eos_token_id,
                                     recent, n_recent, m->is_q1 ? 0.7f : 0.8f, m->is_q1 ? 1.25f : 1.3f, m->is_q1 ? 20 : 40);
        if (n_recent < 256) recent[n_recent++] = next;
        else { memmove(recent, recent + 1, sizeof(int32_t) * 255); recent[255] = next; }
        char piece[64];
        int plen2 = bpe_tokenize_decode_one(&m->gguf, next, piece, sizeof(piece));
        if (plen2 > 0) {
            http_write_chunk(req->fd, piece, (size_t)plen2);
            size_t room = LAST_OUTPUT_CAP - 1 - g_last_output_len;
            size_t copy = (size_t)plen2 < room ? (size_t)plen2 : room;
            memcpy(g_last_output + g_last_output_len, piece, copy);
            g_last_output_len += copy;
            g_last_output[g_last_output_len] = '\0';
        }
        n_generated++;
        g_stats.tokens_done = n_generated;
        g_stats.tok_s = (float)(n_generated / (now_secs() - t_prompt_done));
        g_stats.mem_free_mb = query_mem_free_mb();
        if (next == m->gguf.eos_token_id) break;
        if (g_stop_requested) {
            applog("generate: stopped by request after %d tokens\n", n_generated);
            break;
        }
        qwen3_forward(m, cache, next, pos, logits);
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
    const char *model_path = "game:\\qwen3-0.6b-q4_0.gguf";
    {
        static const struct {
            const char *path;
            const char *label;
        } candidates[] = {
            { "game:\\bonsai-2b-q1_0.gguf",   "Bonsai 2B Q1_0 (1-bit)" },
            { "game:\\bonsai-1.7b-q1_0.gguf", "Bonsai 1.7B Q1_0 (1-bit)" },
            { "game:\\qwen3-0.6b-q4_0.gguf",  "Qwen3 0.6B Q4_0 (4-bit)" },
        };
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            FILE *probe = fopen(candidates[i].path, "rb");
            if (probe) {
                fclose(probe);
                model_path = candidates[i].path;
                g_active_model_name = candidates[i].label;
                break;
            }
        }
    }
#else
    const char *model_path = "/root/models/qwen3-0.6b-ggmlorg-q4_0.gguf";
    g_active_model_name = "Qwen3 0.6B Q4_0 (host)";
#endif
	
    applog_init();
    applog("loading %s ...\n", model_path);
    if (gguf_load(model_path, &gg) != 0) { fprintf(stderr, "load failed\n"); return 1; }

    qwen3_model m;
    if (qwen3_from_gguf(&m, &gg) != 0) { fprintf(stderr, "model wiring failed\n"); return 1; }
    applog("model ready: n_layer=%d n_vocab=%d\n", m.n_layer, m.n_vocab);

    qwen3_kv_cache cache;
    if (qwen3_kv_cache_init(&cache, &m) != 0) { fprintf(stderr, "kv cache alloc failed\n"); return 1; }
    if (threadpool_init() != 0) { fprintf(stderr, "threadpool init failed\n"); return 1; }
    sampler_init();
    ops_simd_selftest();
    float *logits = (float *)malloc(sizeof(float) * (size_t)m.n_vocab);
    g_stats.mem_free_mb = query_mem_free_mb();

    pthread_t stats_tid;
    pthread_create(&stats_tid, NULL, stats_thread_main, NULL);
    pthread_t console_tid;
    pthread_create(&console_tid, NULL, console_thread_main, NULL);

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
            /* getsockname() turned out to be a dead end on this homebrew network stack -- both on the listening
             * socket (just echoes back INADDR_ANY) and on a connect()'d UDP one (never resolves a real address
             * either, apparently a stub here), and xsdk exposes no lower-level IP-config query at all. The Host
             * header is the actual answer: it's literally the address:port the browser used to reach us, sent on
             * every request, no socket-API guessing required. */
            if (req.host[0]) {
                char *colon = strchr(req.host, ':');
                size_t ip_len = colon ? (size_t)(colon - req.host) : strlen(req.host);
                if (ip_len >= sizeof(g_local_ip)) ip_len = sizeof(g_local_ip) - 1;
                memcpy(g_local_ip, req.host, ip_len);
                g_local_ip[ip_len] = '\0';
            }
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
