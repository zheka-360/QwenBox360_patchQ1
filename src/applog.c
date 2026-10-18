#include "applog.h"
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define APPLOG_CAP (128 * 1024)

static char g_buf[APPLOG_CAP];
static size_t g_len = 0;

void applog_init(void) {
    g_len = 0;
    g_buf[0] = '\0';
}

void applog(const char *fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    if (n < 0) return;
    size_t nlen = (size_t)n < sizeof(line) ? (size_t)n : sizeof(line) - 1;

    /* Mirror to stdout (the xsdk log file), unconditionally. */
    fwrite(line, 1, nlen, stdout);
    fflush(stdout);

    /* Append to the in-memory buffer; once full, just stop appending rather
     * than take on the complexity of a wraparound ring buffer -- the start
     * of the run (including every self-test line) is what matters most for
     * debugging, so keeping that over the newest lines is the right trade. */
    if (g_len + nlen < APPLOG_CAP) {
        memcpy(g_buf + g_len, line, nlen);
        g_len += nlen;
        g_buf[g_len] = '\0';
    } else if (g_len < APPLOG_CAP) {
        static const char marker[] = "\n[applog buffer full, later lines dropped]\n";
        size_t room = APPLOG_CAP - 1 - g_len;
        size_t mlen = sizeof(marker) - 1;
        if (mlen > room) mlen = room;
        memcpy(g_buf + g_len, marker, mlen);
        g_len += mlen;
        g_buf[g_len] = '\0';
    }
}

const char *applog_buffer(void) {
    return g_buf;
}

size_t applog_length(void) {
    return g_len;
}
