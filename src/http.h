#ifndef XLM_HTTP_H
#define XLM_HTTP_H

#include <stddef.h>

#define HTTP_MAX_REQUEST 8192

typedef struct {
    int fd;
    char method[8];
    char path[256];
    /* The Host header's value (e.g. "192.168.1.50:8080"), empty if absent. This is literally the address/port the
     * client typed or was given, so it's a reliable way for the server to learn its own reachable address when
     * nothing lower-level (getsockname, with no real IP-config API on this homebrew network stack) can be trusted. */
    char host[128];
    char body[HTTP_MAX_REQUEST];
    size_t body_len;
} http_request;

/* Reads and parses one HTTP/1.1 request off an already-accepted socket fd.
 * Returns 0 on success, -1 on error/disconnect. Only GET and POST with a
 * Content-Length body are understood; anything else is still parsed enough
 * to get method+path (body_len 0). */
int http_read_request(int fd, http_request *req);

/* Writes "HTTP/1.1 <code> <reason>\r\nContent-Type: ...\r\n...\r\n\r\n" plus
 * Transfer-Encoding: chunked, ready for http_write_chunk calls to follow. */
int http_begin_chunked_response(int fd, int code, const char *reason, const char *content_type);

/* Writes one chunk of a chunked response. len==0 is NOT the terminator;
 * call http_end_chunked_response for that. */
int http_write_chunk(int fd, const char *data, size_t len);
int http_end_chunked_response(int fd);

/* Writes a complete, non-chunked response in one call. */
int http_write_response(int fd, int code, const char *reason, const char *content_type,
                         const char *body, size_t body_len);

#endif
