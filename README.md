# QwenBox360

A from-scratch LLM inference engine that runs **natively on an Xbox 360** (jailbroken/RGH), with a web UI and a
live status screen over HDMI. No llama.cpp, no ggml, no emulation layer — a hand-written GGUF parser, PowerPC/VMX128
matmul and attention kernels, a GPT-2-style BPE tokenizer, and an HTTP server, all built against the
[xsdk](https://github.com/xenosworks/xsdk) homebrew SDK.

Two models are supported:

- **Gemma 3 270M IT** (Q8_0 GGUF) — `xlm_server.xex`
- **Qwen3 0.6B** (Q4_0 GGUF) — `qwen_server.xex`, the actively maintained one, with a chat-formatted prompt
  (ChatML + the "no-think" trick to skip Qwen3's reasoning phase) and a Stop button

Expect roughly 1–1.5 tokens/second on Qwen3 0.6B on real Xenon hardware. This is a curiosity project, not a
production inference server — the point was seeing how far a 2005-era triple-core PowerPC CPU with no GPU compute
support can be pushed on a modern small language model.

## What it does

- Runs entirely on the console's own 3 PowerPC cores (VMX128 SIMD matmul/attention, fp16 KV cache, RoPE caching,
  a thread pool pinned across hardware threads)
- Serves a small web UI (`:8080`) to type a prompt and stream the reply, with live tok/s and memory stats (`:8081`)
  and a Stop button to cut a reply short
- Draws a live status screen directly over **HDMI** — version/build info, the URL to reach it at, a log tail, and
  the model's current output — written straight into the GPU's front buffer as text (no 3D pipeline needed), using
  xsdk's Guide-cooperative `present.h` API so the Xbox Guide button still works while it's running
- Exposes an in-memory log over HTTP (`GET /log`) so you don't have to pull the title off the console and FTP a log
  file to see what it's doing

## Building

You need a [xsdk](https://github.com/xenosworks/xsdk) checkout with its cross-compiler and `libxsdk.a` already
built (see xsdk's own README/Makefile — `tools/toolchain/build.sh`, then `make`).

```bash
git clone https://github.com/xenosworks/xsdk ../xsdk
# build xsdk's toolchain and libxsdk.a per its own instructions, then:
make XSDK_DIR=../xsdk
```

This produces `build/xlm_server.xex`, `build/qwen_server.xex`, and CLI test titles `build/xlm_test.xex` /
`build/qwen_test.xex`. Copy the `.xex` you want onto the console (FTP to `game:\`, or via your usual homebrew
launcher) alongside the matching GGUF model file (see below).

There's also a native (host) build for iterating on the model/tokenizer logic off-console:

```bash
make native   # build/native/xlm_test, build/native/qwen_test
```

VMX128-specific code (`ops.c`) has a scalar fallback and self-tests itself at startup either way, so the native
build exercises the same math, just without the SIMD path.

## Models

Bring your own GGUF files (not included in this repo — they're hundreds of MB each):

- Gemma 3 270M IT, quantized to Q8_0
- Qwen3 0.6B, quantized to Q4_0

Convert with `llama.cpp`'s `convert_hf_to_gguf.py` + `llama-quantize`, or grab a pre-quantized GGUF. Place the file
at `game:\gemma-3-270m-Q8_0.gguf` / `game:\qwen3-0.6b-q4_0.gguf` on the console (see `model_path` in
`src/server_main.c` / `src/server_main_qwen3.c` if you want a different filename), or under `/root/models/` for the
native build.

## Project layout

```
src/
  gguf.c/.h              GGUF parser (byte-swapped for big-endian PowerPC)
  ops.c/.h                Core math: matmul, RMSNorm, RoPE, softmax, VMX128 kernels + scalar fallback
  model.c/.h, infer.c/.h              Gemma 3 model + forward pass
  model_qwen3.c/.h, infer_qwen3.c/.h  Qwen3 model + forward pass
  tokenizer.c/.h          Gemma's SentencePiece-style tokenizer
  tokenizer_bpe.c/.h      Qwen3's GPT-2-style byte-level BPE tokenizer
  sample.c/.h             Temperature/top-k/repetition-penalty sampling
  threadpool.c/.h         Thread pool pinned across the Xenon's hardware threads
  http.c/.h               Minimal HTTP/1.1 server
  applog.c/.h             In-memory log, exposed over HTTP
  console_display.c/.h    HDMI text display (xsdk present.h + an 8x8 bitmap font)
  server_main.c / server_main_qwen3.c   Web server + glue, one per model
  main_test.c / main_test_qwen3.c       CLI test drivers (console and native)
  font8x8.h               Public-domain 8x8 bitmap font (github.com/dhepper/font8x8)
```

## Credits

- [xsdk](https://github.com/xenosworks/xsdk) — the homebrew SDK this is built against
- [font8x8](https://github.com/dhepper/font8x8) — public-domain bitmap font used for the HDMI display
- Built with [Claude Code](https://claude.com/claude-code), directed by [j0hann3sk](https://github.com/j0hann3sk)

## License

MIT — see [LICENSE](LICENSE).
