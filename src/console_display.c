#include "console_display.h"
#include "applog.h"
#include <string.h>
#include <stdint.h>

#ifdef XLM_CONSOLE

#include "font8x8.h"
#include "xsdk/kernel.h"
#include "xsdk/gpu.h"
#include "xsdk/present.h"

/* Margin keeps text off the bezel: old CRTs and some HDMI->component/upscaler chains overscan the edges of the
 * picture, cropping anything drawn flush to them -- exactly what cut text off at 640x480. Scale picks itself from
 * the mode actually opened: 2 (16px glyphs) at 720p, where there's room; 1 (8px) if it falls back to the kernel's
 * 640x480, so a full line still fits inside the margin instead of overflowing it. */
static int g_scale = 2;
#define GLYPH_W (8 * g_scale)
#define GLYPH_H (8 * g_scale)
#define MARGIN 24

static uint32_t g_width = 0, g_height = 0;
static int g_ready = 0;

/* Pixel index in 32x32 tiles -- libxenon:drivers/console/console.c:60-61 (public domain / BSD, see xsdk's
 * tests/tiled_index.h), the layout xsdk_display_show expects a front buffer written in. */
static uint32_t tiled_index(uint32_t x, uint32_t y, uint32_t width) {
    return ((y >> 5) * 32 * width + ((x >> 5) << 10) + (x & 3) + ((y & 1) << 2) + (((x & 31) >> 2) << 3) +
                (((y & 31) >> 1) << 6)) ^
        ((y & 8) << 2);
}

/* A resolve stores the colour's bytes B, G, R, A, as the display reads them -- same convention xsdk's own
 * test_present.c uses (as_stored()), so a plain CPU write here shows the colour meant. */
static uint32_t as_stored(uint32_t argb) { return __builtin_bswap32(argb); }

static void put_pixel(volatile uint32_t *buf, uint32_t width, uint32_t x, uint32_t y, uint32_t argb) {
    buf[tiled_index(x, y, width)] = as_stored(argb);
}

static void clear_screen(volatile uint32_t *buf, uint32_t width, uint32_t height, uint32_t argb) {
    uint32_t stored = as_stored(argb);
    uint32_t n = width * height;
    for (uint32_t i = 0; i < n; i++) buf[i] = stored;
}

static const unsigned char *get_glyph_bitmap(uint16_t code) {
    if (code < 128) {
        return font8x8_basic[code];
    }
    if (code >= 128 && code < 128 + 66) {
        return font8x8_cyrillic[code - 128];
    }
    return font8x8_basic['?'];
}

static uint16_t decode_utf8_next(const unsigned char **pp) {
    const unsigned char *p = *pp;
    unsigned char b0 = p[0];
    if (b0 < 0x80) {
        *pp = p + 1;
        return b0;
    }
    /* 2-байтовый UTF-8 (Кириллица D0/D1) */
    if ((b0 & 0xE0) == 0xC0 && (p[1] & 0xC0) == 0x80) {
        uint16_t cp = ((uint16_t)(b0 & 0x1F) << 6) | (uint16_t)(p[1] & 0x3F);
        *pp = p + 2;
        if (cp >= 0x0410 && cp <= 0x044F) return (uint16_t)(128 + (cp - 0x0410)); // А..Я, а..я
        if (cp == 0x0401) return 128 + 64; // Ё
        if (cp == 0x0451) return 128 + 65; // ё
        if (cp == 0x00AB || cp == 0x00BB) return '"'; // « »
        return '?';
    }
    /* 3-байтовый UTF-8 (тире —/–, кавычки “”, многоточие …) */
    if ((b0 & 0xF0) == 0xE0 && (p[1] & 0xC0) == 0x80 && (p[2] & 0xC0) == 0x80) {
        uint16_t cp = ((uint16_t)(b0 & 0x0F) << 12)
                    | ((uint16_t)(p[1] & 0x3F) << 6)
                    | (uint16_t)(p[2] & 0x3F);
        *pp = p + 3;
        if (cp == 0x2013 || cp == 0x2014) return '-';  // – —
        if (cp == 0x201C || cp == 0x201D || cp == 0x201E) return '"';
        if (cp == 0x2018 || cp == 0x2019) return '\'';
        if (cp == 0x2026) return '.';  // …
        return '?';
    }
    /* 4-байтовый UTF-8 (эмодзи и прочее) */
    if ((b0 & 0xF8) == 0xF0 && p[1] && p[2] && p[3]) {
        *pp = p + 4;
        return '?';
    }
    *pp = p + 1;
    return '?';
}

static void draw_glyph(volatile uint32_t *buf, uint32_t width, uint32_t height,
                       uint32_t x0, uint32_t y0, uint16_t code,
                       uint32_t fg, uint32_t bg) {
    const unsigned char *glyph = get_glyph_bitmap(code);
    for (int row = 0; row < 8; row++) {
        unsigned char bits = glyph[row];
        for (int col = 0; col < 8; col++) {
            uint32_t color = (bits >> col) & 1 ? fg : bg;
            for (int sy = 0; sy < g_scale; sy++) {
                uint32_t py = y0 + (uint32_t)(row * g_scale + sy);
                if (py >= height) continue;
                for (int sx = 0; sx < g_scale; sx++) {
                    uint32_t px = x0 + (uint32_t)(col * g_scale + sx);
                    if (px >= width) continue;
                    put_pixel(buf, width, px, py, color);
                }
            }
        }
    }
}

static uint32_t draw_wrapped(volatile uint32_t *buf, uint32_t width, uint32_t height,
                             uint32_t x0, uint32_t y0, uint32_t max_cols,
                             const char *str, uint32_t fg, uint32_t bg) {
    uint32_t x = x0;
    uint32_t y = y0;
    uint32_t col = 0;
    const unsigned char *p = (const unsigned char *)str;
    while (*p) {
        if (y + GLYPH_H > height && y >= height) break;
        uint16_t code = decode_utf8_next(&p);
        if (code == '\n' || col >= max_cols) {
            y += GLYPH_H;
            x = x0;
            col = 0;
            if (code == '\n') continue;
        }
        if (y + GLYPH_H > height) break;
        draw_glyph(buf, width, height, x, y, code, fg, bg);
        x += GLYPH_W;
        col++;
    }
    return y + GLYPH_H;
}

enum { PRESENT_BUFFERS = 2, SWAP_INTERVAL = 1, BEGIN_TIMEOUT_MS = 200 };

int console_display_init(void) {
    NTSTATUS st = xsdk_gpu_open();
    if (!NT_SUCCESS(st)) {
        applog("console: xsdk_gpu_open failed: 0x%08X\n", (unsigned)st);
        return -1;
    }
    /* xsdk_present_open, not the raw xsdk_display_open/xsdk_display_show this used at first: the raw API takes the
     * display away from XAM outright, with nothing to hand it back for, so the Guide (the Xbox-button menu) had
     * nowhere left to draw and stopped responding. present's swap chain registers a vblank interrupt callback that
     * keeps cooperating with XAM (docs/HARDWARE.md, "The Guide shows through VdSwap"; xsdk/tests/guide_check.c) --
     * the fix is which API this calls, not how often. */
    uint32_t w = 0, h = 0;
    st = xsdk_present_open(XSDK_DISPLAY_720P, PRESENT_BUFFERS, SWAP_INTERVAL, &w, &h);
    if (!NT_SUCCESS(st) || w != 1280 || h != 720) {
        applog("console: 720p not available (0x%08X, %ux%u), falling back to the kernel's mode\n",
               (unsigned)st, (unsigned)w, (unsigned)h);
        st = xsdk_present_open(XSDK_DISPLAY_KERNEL, PRESENT_BUFFERS, SWAP_INTERVAL, &w, &h);
        g_scale = 1;
    } else {
        g_scale = 2;
    }
    if (!NT_SUCCESS(st)) {
        applog("console: xsdk_present_open failed: 0x%08X\n", (unsigned)st);
        return -1;
    }
    g_width = w;
    g_height = h;
    g_ready = 1;
    applog("console: HDMI text display up at %ux%u (Guide-cooperative)\n", (unsigned)w, (unsigned)h);
    return 0;
}

/* A plain-ASCII stand-in for the web UI's QwenBox360 logo (its power-ring emblem and wordmark) -- this screen can
 * only draw the 8x8 font's glyphs, not an actual image, without pulling in the full GPU texture/shader pipeline
 * for a static picture. */
static const char ASCII_LOGO[] =
    "  .-----.\n"
    " ( () () )   QWENBOX360\n"
    "  '-----'    ------------------------------------\n"
    "             Qwen3 0.6B - native Xbox 360 inference";

void console_display_update(const char *version_line, const char *url_line, const char *log_tail,
                             const char *output_tail) {
    if (!g_ready) return;
    uint32_t address;
    if (!NT_SUCCESS(xsdk_present_begin(&address, BEGIN_TIMEOUT_MS))) return;
    volatile uint32_t *buf = xsdk_present_pixels(address);
    uint32_t width = g_width, height = g_height;
    /* A safety margin on every edge, and the usable area it leaves -- see the comment by MARGIN's definition. */
    uint32_t x0 = width > 2 * MARGIN ? MARGIN : 0;
    uint32_t avail_h = height > 2 * MARGIN ? height - MARGIN : height;
    uint32_t avail_w = width > 2 * MARGIN ? width - 2 * MARGIN : width;
    uint32_t max_cols = avail_w / GLYPH_W;

    const uint32_t WHITE = 0xFFFFFFFFu;
    const uint32_t GREEN = 0xFF40FF80u;
    const uint32_t GREY = 0xFFA0A0A0u;
    const uint32_t BLACK = 0xFF000000u;

    clear_screen(buf, width, height, BLACK);
    uint32_t y = x0; /* top margin equals the side margin */
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, ASCII_LOGO, GREEN, BLACK);
    y += GLYPH_H / 2;
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, version_line, GREEN, BLACK);
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, url_line, WHITE, BLACK);
    y += GLYPH_H / 2;
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, "log:", GREY, BLACK);
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, log_tail, GREY, BLACK);
    y += GLYPH_H / 2;
    y = draw_wrapped(buf, width, avail_h, x0, y, max_cols, "output:", GREY, BLACK);
    draw_wrapped(buf, width, avail_h, x0, y, max_cols, output_tail, WHITE, BLACK);

    xsdk_present_end();
}

void console_display_close(void) {
    if (!g_ready) return;
    xsdk_present_close();
    xsdk_gpu_close();
    g_ready = 0;
}

#else /* !XLM_CONSOLE: no screen to open on the native/host build */

int console_display_init(void) { return -1; }
void console_display_update(const char *version_line, const char *url_line, const char *log_tail,
                             const char *output_tail) {
    (void)version_line; (void)url_line; (void)log_tail; (void)output_tail;
}
void console_display_close(void) {}

#endif
