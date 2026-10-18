/* Unit test for the byte-swap primitives gguf.c uses for big-endian targets.
 * Writes known values in little-endian (file) byte order into a buffer, then
 * uses gguf.c's own rd_* readers (forced into big-endian mode) to decode them,
 * and checks the result matches the original value exactly. This is what a
 * real big-endian console would see reading a real (little-endian) GGUF file. */
#define XLM_FORCE_BIG_ENDIAN 1
#include <stdio.h>
#include <string.h>
#include <stdint.h>

/* Pull in gguf.c's static helpers by including it directly (test-only trick). */
#include "gguf.c"

static int failures = 0;
#define CHECK(cond, msg) do { if (!(cond)) { printf("FAIL: %s\n", msg); failures++; } else { printf("PASS: %s\n", msg); } } while (0)

    /* A big-endian host's raw memcpy of little-endian-on-disk bytes into an
     * integer register produces the byte-reversed value — that's what a real
     * Xbox 360 would see before our bswap corrects it. So: write the bytes a
     * real GGUF file would hold for a known value (x86_64 host = little-endian,
     * so this matches the real file format), then feed rd_u16/u32/... the
     * BYTE-REVERSED bits directly (simulating the BE host's raw read) and
     * check our bswap-enabled readers recover the original value. */
int main(void) {
    /* u16: file holds value 0x1234 (as little-endian bytes 0x34 0x12); a BE
     * host's raw read of those bytes gives 0x3412, so we feed rd_u16 0x3412
     * pre-swapped-looking bytes and expect it to correct back to 0x1234. */
    { uint16_t be_misread = 0x3412; /* what a BE host's raw memcpy would see */
      FILE *f = tmpfile(); fwrite(&be_misread, 1, 2, f); rewind(f);
      reader r = {f, 0};
      uint16_t got = rd_u16(&r);
      CHECK(got == 0x1234, "rd_u16 corrects a BE host's raw misread back to the file's value");
      fclose(f);
    }
    { uint32_t be_misread = 0xEFBEADDEu; /* file value 0xDEADBEEF, byte-reversed */
      FILE *f = tmpfile(); fwrite(&be_misread, 1, 4, f); rewind(f);
      reader r = {f, 0};
      uint32_t got = rd_u32(&r);
      CHECK(got == 0xDEADBEEFu, "rd_u32 corrects a BE host's raw misread back to the file's value");
      fclose(f);
    }
    { uint64_t be_misread = 0x0807060504030201ull; /* file value 0x0102030405060708 */
      FILE *f = tmpfile(); fwrite(&be_misread, 1, 8, f); rewind(f);
      reader r = {f, 0};
      uint64_t got = rd_u64(&r);
      CHECK(got == 0x0102030405060708ull, "rd_u64 corrects a BE host's raw misread back to the file's value");
      fclose(f);
    }
    /* f32: the known value 47.0 (as seen in output_norm.weight). Its LE file
     * bytes are 00 00 3C 42; a BE host's raw read sees bytes 42 3C 00 00. */
    { float orig = 47.0f; uint32_t le_bits; memcpy(&le_bits, &orig, 4);
      uint32_t be_misread = bswap32(le_bits);
      FILE *f = tmpfile(); fwrite(&be_misread, 1, 4, f); rewind(f);
      reader r = {f, 0};
      float got = rd_f32(&r);
      CHECK(got == orig, "rd_f32 corrects a BE host's raw misread back to 47.0");
      fclose(f);
    }
    /* string: the length prefix is a u64 and needs the same correction; the
     * string bytes themselves are an untouched byte array either way. */
    { const char *s = "hello gguf"; uint64_t n = strlen(s);
      uint64_t n_be_misread = bswap64(n);
      FILE *f = tmpfile();
      fwrite(&n_be_misread, 1, 8, f);
      fwrite(s, 1, n, f);
      rewind(f);
      reader r = {f, 0};
      char *got = rd_string(&r);
      CHECK(got && strcmp(got, s) == 0, "rd_string corrects its BE-misread length prefix");
      free(got);
      fclose(f);
    }
    /* Known-answer checks on the swap primitives themselves. */
    { CHECK(bswap16(0x1234) == 0x3412, "bswap16 known-answer"); }
    { CHECK(bswap32(0x12345678u) == 0x78563412u, "bswap32 known-answer"); }
    { CHECK(bswap64(0x0102030405060708ull) == 0x0807060504030201ull, "bswap64 known-answer"); }
    /* Q8_0 block swap: scale bytes swapped, 32 int8 values untouched */
    {
        uint8_t block[34];
        uint16_t scale_le = 0x10f2; /* the real scale_raw seen in token_embd block 0 */
        uint16_t scale_be_misread = bswap16(scale_le); /* what a BE host's raw read of the file's LE bytes would give */
        memcpy(block, &scale_be_misread, 2);
        int8_t ref_vals[32] = {-12,71,-57,-35,-20,48,8,-53,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        memcpy(block + 2, ref_vals, 32);

        gguf_tensor t; memset(&t, 0, sizeof(t));
        t.type = GGUF_TYPE_Q8_0;
        t.n_elements = 32;
        t.n_bytes = tensor_n_bytes(&t);
        FILE *f = tmpfile();
        fwrite(block, 1, 34, f);
        rewind(f);
        reader r = {f, 0};
        int rc = load_tensor_data(&r, &t);
        CHECK(rc == 0, "load_tensor_data succeeds for one Q8_0 block");
        uint16_t got_scale; memcpy(&got_scale, t.data, 2);
        CHECK(got_scale == scale_le, "Q8_0 scale byte-swapped back to original value");
        int8_t *got_vals = (int8_t *)((uint8_t *)t.data + 2);
        CHECK(memcmp(got_vals, ref_vals, 32) == 0, "Q8_0 int8 payload left untouched by swap");
        free(t.data);
        fclose(f);
    }

    printf("\n%s\n", failures == 0 ? "ALL PASS" : "SOME FAILED");
    return failures == 0 ? 0 : 1;
}
