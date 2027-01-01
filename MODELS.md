# Model downloads

GGUF files aren't in this repo (hundreds of MB each, and already built by someone else). Direct links to the exact
quantizations this code expects, both from `ggml-org` (the llama.cpp project's own Hugging Face account):

- **Bonsai 1.7B, Q1_0 (1-bit, recommended for this patch)**:
  [Bonsai-1.7B-Q1_0.gguf](https://huggingface.co) — 237 MB
  — place at `game:\bonsai-1.7b-q1_0.gguf` on the console (automatically falls back to `game:\qwen3-0.6b-q4_0.gguf` if absent).

- **Qwen3 0.6B, Q4_0** (the main one — use this):
  [Qwen3-0.6B-Q4_0.gguf](https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_0.gguf) — 429 MB
  — place at `game:\qwen3-0.6b-q4_0.gguf` on the console, or `/root/models/qwen3-0.6b-ggmlorg-q4_0.gguf` for the
  native build (see `model_path` in `src/server_main_qwen3.c` to use a different filename)

- **Gemma 3 270M IT, Q8_0** (the earlier, less-maintained build):
  [gemma-3-270m-it-Q8_0.gguf](https://huggingface.co/ggml-org/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q8_0.gguf) — 273 MB
  — place at `game:\gemma-3-270m-Q8_0.gguf` on the console, or `/root/models/gemma-3-270m-Q8_0.gguf` for the native
  build (see `model_path` in `src/server_main.c` to use a different filename)

Either downloads straight with `wget`/`curl`, or from the Hugging Face page in a browser.
