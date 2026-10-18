#ifndef XLM_APPLOG_H
#define XLM_APPLOG_H

#include <stddef.h>

/* An in-memory log buffer, readable over HTTP (GET /log), so the self-test
 * and per-request diagnostic lines can be checked without pulling the title
 * off the console and FTPing xsdk's own log file for every iteration.
 * Also mirrors everything to stdout (the xsdk log), so nothing is lost if
 * the title is inspected the old way too. */

void applog_init(void);
void applog(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
const char *applog_buffer(void);
size_t applog_length(void);

#endif
