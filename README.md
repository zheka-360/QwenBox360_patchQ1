<p align="center"><img src="docs/logo.svg" alt="QwenBox360" width="460"></p>

A from-scratch LLM inference engine that runs **natively on an Xbox 360** (jailbroken/RGH), with a web UI and a
live status screen over HDMI. No llama.cpp, no ggml, no emulation layer — a hand-written GGUF parser, PowerPC/VMX128
matmul and attention kernels, a GPT-2-style BPE tokenizer, and an HTTP server, all built against the
[xsdk](https://github.com/xenosworks/xsdk) homebrew SDK.

The main event is **Qwen3 0.6B** (Q4_0 GGUF) — `qwen_server.xex`, chat-formatted (ChatML + the "no-think" trick to
skip Qwen3's reasoning phase), with a Stop button to cut a reply short. There's also an earlier, less actively
maintained build for **Gemma 3 270M IT** (Q8_0 GGUF) — `xlm_server.xex` — kept around mostly as a reference; Qwen3
is where the current work is.

Expect roughly 1–1.5 tokens/second on Qwen3 0.6B on real Xenon hardware. This is a curiosity project, not a
production inference server — the point was seeing how far a 2005-era triple-core PowerPC CPU with no GPU compute
support can be pushed on a modern small language model.

## How to use

Don't want to build it yourself? There's a prebuilt `.xex`:

1. Download `qwen_server.xex` from the [Releases](../../releases) page.
2. Download the Qwen3 model — direct link in [MODELS.md](MODELS.md).
3. Copy both onto the console's internal drive (a USB stick or FTP both work; an internal **SSD is recommended**
   over an HDD for load times). The model file needs to sit where `src/server_main_qwen3.c`'s `model_path` expects
   it — `game:\qwen3-0.6b-q4_0.gguf` by default, next to the `.xex`.
4. Launch `qwen_server.xex` through your usual homebrew launcher (remember `sockpatch`, see Known limitations
   below, or the web UI won't be reachable).
5. Read the IP address and port straight off the HDMI screen, type `http://<that IP>:<that port>` into a browser
   on the same network, and have fun.

## Screenshots

<table>
  <tr>
    <td align="center" width="50%">
      <img src="docs/screenshot-web-ui.png" alt="Web UI" width="420"><br>
      <sub><b>Web UI</b> — prompt, streamed reply, live stats, Stop button</sub>
    </td>
    <td align="center" width="50%">
      <img src="docs/screenshot-hdmi.png" alt="HDMI status screen" width="420"><br>
      <sub><b>HDMI status screen</b> — version, URL, log tail, model output</sub>
    </td>
  </tr>
</table>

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

## Known limitations

- **RAM.** The Xbox 360 gives a title roughly 466–474 MB of usable memory, most of which goes to the model's
  weights and the KV cache. That's why context is capped (256 tokens for Qwen3, fp16 KV cache) and replies top out
  around 200 generated tokens — there just isn't room for more without dropping something else (a smaller/more
  quantized model, a shorter context, or swapping weights in and out, which was considered and ruled out as too
  slow to be worth it on this hardware).
- **No GPU compute.** Everything here runs on the CPU; the Xenos GPU is never touched for inference. In principle
  some of the matmul work could be offloaded to it for more speed, but that's a much bigger undertaking (the GPU's
  compute path isn't exposed anywhere near as directly as the CPU's VMX128 units are) and hasn't been attempted.
- **Networking needs `sockpatch` enabled.** This title needs outbound/LAN socket access (`NetDll_setsockopt`'s
  "mark insecure" option) to serve the web UI at all. If you're using DashLaunch, make sure **`sockpatch`** is
  turned on in your `launch.ini` / DashLaunch config, or the server simply won't be reachable on the network.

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

Bring your own GGUF files (not included in this repo — they're hundreds of MB each). Direct download links for the
exact quantizations this code expects are in **[MODELS.md](MODELS.md)**: Qwen3 0.6B Q4_0 (the main one) and
Gemma 3 270M IT Q8_0 (the earlier build). Place the file at `game:\qwen3-0.6b-q4_0.gguf` /
`game:\gemma-3-270m-Q8_0.gguf` on the console (see `model_path` in `src/server_main_qwen3.c` / `src/server_main.c`
if you want a different filename), or under `/root/models/` for the native build.

## Project layout

```
src/
  gguf.c/.h              GGUF parser (byte-swapped for big-endian PowerPC)
  ops.c/.h                Core math: matmul, RMSNorm, RoPE, softmax, VMX128 kernels + scalar fallback
  model_qwen3.c/.h, infer_qwen3.c/.h  Qwen3 model + forward pass
  tokenizer_bpe.c/.h      Qwen3's GPT-2-style byte-level BPE tokenizer
  model.c/.h, infer.c/.h              Gemma 3 model + forward pass
  tokenizer.c/.h          Gemma's SentencePiece-style tokenizer
  sample.c/.h             Temperature/top-k/repetition-penalty sampling
  threadpool.c/.h         Thread pool pinned across the Xenon's hardware threads
  http.c/.h               Minimal HTTP/1.1 server
  applog.c/.h             In-memory log, exposed over HTTP
  console_display.c/.h    HDMI text display (xsdk present.h + an 8x8 bitmap font)
  server_main_qwen3.c / server_main.c   Web server + glue, one per model
  main_test_qwen3.c / main_test.c       CLI test drivers (console and native)
  font8x8.h               Public-domain 8x8 bitmap font (github.com/dhepper/font8x8)
```

## Credits

- [xsdk](https://github.com/xenosworks/xsdk) — the homebrew SDK this is built against
- [font8x8](https://github.com/dhepper/font8x8) — public-domain bitmap font used for the HDMI display
- Built with [Claude Code](https://claude.com/claude-code), directed by [j0hann3sk](https://github.com/j0hann3sk)

## Trademarks

"Xbox" and "Xbox 360" are trademarks of Microsoft Corporation. "Qwen" is a trademark of Alibaba Cloud. "Gemma" is a
trademark of Google LLC. This is an independent, unofficial hobby project — it is not affiliated with, endorsed by,
or sponsored by Microsoft, Alibaba, or Google, and running it requires a console already modified by the owner
(jailbreak/RGH) outside of any official channel. All product names, logos, and brands are property of their
respective owners and are used here only to describe compatibility.

## License

MIT — see [LICENSE](LICENSE). The code is MIT-licensed; the trademark notice above still applies regardless, since
a license to the code isn't a license to anyone's trademarks.
