#include "http.h"
#include <ctype.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>

#define HTTP_IO_TIMEOUT_MS 10000

/* xsdk's XAM-backed sockets don't support SO_RCVTIMEO/SO_SNDTIMEO (only a
 * handful of SOL_SOCKET options are implemented at all), so a stalled peer
 * -- a browser's speculative preconnect that never sends a request being
 * the common case -- would otherwise block recv()/send() forever and wedge
 * this single-threaded server. poll() is supported and tested, so every
 * blocking call goes through it with an explicit timeout first. */
static int wait_ready(int fd, short events) {
    struct pollfd pfd = { .fd = fd, .events = events, .revents = 0 };
    int r = poll(&pfd, 1, HTTP_IO_TIMEOUT_MS);
    if (r <= 0) return -1; /* timeout or error */
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
    return 0;
}

static int send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        if (wait_ready(fd, POLLOUT) != 0) return -1;
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n <= 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

/* Reads from fd into buf until "\r\n\r\n" is seen or the buffer is full.
 * Returns the number of bytes in buf (header bytes, header terminator
 * included), or -1 on error. Leftover bytes already read past the header
 * (the start of the body, for POST) are left in buf too; *header_len is set
 * to where the body starts. */
static int read_until_headers_end(int fd, char *buf, size_t cap, size_t *total, size_t *header_len) {
    size_t n = 0;
    for (;;) {
        if (n >= cap - 1) return -1;
        if (wait_ready(fd, POLLIN) != 0) return -1;
        ssize_t r = recv(fd, buf + n, cap - 1 - n, 0);
        if (r <= 0) return -1;
        n += (size_t)r;
        buf[n] = '\0';
        char *end = strstr(buf, "\r\n\r\n");
        if (end) {
            *header_len = (size_t)(end - buf) + 4;
            *total = n;
            return 0;
        }
    }
}

/* Case-insensitive substring search; avoids relying on strcasestr, which
 * newlib doesn't declare without extra feature-test macros. */
static const char *ci_find(const char *haystack, const char *needle) {
    size_t nlen = strlen(needle);
    for (const char *p = haystack; *p; p++) {
        size_t i = 0;
        while (i < nlen && p[i] && tolower((unsigned char)p[i]) == tolower((unsigned char)needle[i])) i++;
        if (i == nlen) return p;
    }
    return NULL;
}

static long find_content_length(const char *headers) {
    const char *p = ci_find(headers, "content-length:");
    if (!p) return 0;
    p += 15;
    while (*p == ' ') p++;
    return strtol(p, NULL, 10);
}

static void find_host(const char *headers, char *out, size_t out_cap) {
    out[0] = '\0';
    const char *p = ci_find(headers, "\nhost:");
    if (!p) return;
    p += 6; /* "\nhost:" */
    while (*p == ' ') p++;
    size_t n = 0;
    while (p[n] && p[n] != '\r' && p[n] != '\n' && n < out_cap - 1) n++;
    memcpy(out, p, n);
    out[n] = '\0';
}

int http_read_request(int fd, http_request *req) {
    memset(req, 0, sizeof(*req));
    req->fd = fd;

    char buf[HTTP_MAX_REQUEST];
    size_t total = 0, header_len = 0;
    if (read_until_headers_end(fd, buf, sizeof(buf), &total, &header_len) != 0) return -1;

    /* Request line: "METHOD PATH HTTP/1.1" */
    char method[8] = {0}, path[256] = {0};
    if (sscanf(buf, "%7s %255s", method, path) != 2) return -1;
    strncpy(req->method, method, sizeof(req->method) - 1);
    strncpy(req->path, path, sizeof(req->path) - 1);
    find_host(buf, req->host, sizeof(req->host));

    long content_length = find_content_length(buf);
    if (content_length < 0) content_length = 0;
    if ((size_t)content_length >= sizeof(req->body)) content_length = (long)sizeof(req->body) - 1;

    size_t body_have = total - header_len;
    if (body_have > (size_t)content_length) body_have = (size_t)content_length;
    memcpy(req->body, buf + header_len, body_have);

    while (body_have < (size_t)content_length) {
        if (wait_ready(fd, POLLIN) != 0) break;
        ssize_t r = recv(fd, req->body + body_have, (size_t)content_length - body_have, 0);
        if (r <= 0) break;
        body_have += (size_t)r;
    }
    req->body[body_have] = '\0';
    req->body_len = body_have;
    return 0;
}

int http_begin_chunked_response(int fd, int code, const char *reason, const char *content_type) {
    char hdr[256];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n",
        code, reason, content_type);
    return send_all(fd, hdr, (size_t)n);
}

int http_write_chunk(int fd, const char *data, size_t len) {
    char sizeline[32];
    int n = snprintf(sizeline, sizeof(sizeline), "%zx\r\n", len);
    if (send_all(fd, sizeline, (size_t)n) != 0) return -1;
    if (len > 0 && send_all(fd, data, len) != 0) return -1;
    return send_all(fd, "\r\n", 2);
}

int http_end_chunked_response(int fd) {
    return send_all(fd, "0\r\n\r\n", 5);
}

int http_write_response(int fd, int code, const char *reason, const char *content_type,
                         const char *body, size_t body_len) {
    char hdr[256];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n",
        code, reason, content_type, body_len);
    if (send_all(fd, hdr, (size_t)n) != 0) return -1;
    return send_all(fd, body, body_len);
}
