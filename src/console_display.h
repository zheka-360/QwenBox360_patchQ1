#ifndef XLM_CONSOLE_DISPLAY_H
#define XLM_CONSOLE_DISPLAY_H

/* Direct HDMI text output on the console itself: no 3D pipeline, no shaders
 * -- the content is plain text, so the CPU writes pixels straight into a
 * front buffer (in the GPU's tiled layout) and xsdk_display_show() scans it
 * out directly. Only meaningful under XLM_CONSOLE; a no-op (returns -1 /
 * does nothing) on the native/host build, which has no screen to open. */

int console_display_init(void);

/* Redraws the whole screen from these four strings: version/build line, the
 * URL to reach the web UI at, the most recent lines of the in-memory log,
 * and the most recent model output (tail of either, if longer than fits). */
void console_display_update(const char *version_line, const char *url_line,
                             const char *log_tail, const char *output_tail);

void console_display_close(void);

#endif
