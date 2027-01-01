# QwenBox360_patchQ1 (Bonsai-1.7B 1-Bit Edition)

Fork of **[QwenBox360](https://github.com)** by `j0hann3sk`, patched by **zheka-360** to add native **1-bit (`Q1_0`)** GGUF quantization support with **Xbox 360 Xenon VMX128 (AltiVec) SIMD** acceleration.

This patch breaks the previous **0.6B parameter limit** on the Xbox 360's 512 MB RAM, allowing full **1.7B parameter LLMs (PrismML Bonsai-1.7B)** to run locally on the console with twice the context window (**512 tokens**) and nearly **200 MB of free RAM** to spare.

---

## Record Comparison: Stock vs. 1-Bit Patch

| Feature | Stock QwenBox360 | QwenBox360_patchQ1 (`v0.1-alpha`) |
| :--- | :--- | :--- |
| **Max Model Size** | 0.6B parameters (`Qwen3-0.6B`) | **1.72B parameters (`Bonsai-1.7B`)** |
| **Quantization** | 4-bit (`Q4_0`, ~4.5 bits/weight) | **1-bit (`Q1_0`, 1.125 bits/weight)** |
| **Model File Size** | 429 MB | **236.8 MB** |
| **Context Window** | 256 tokens | **512 tokens** |
| **Free RAM Headroom** | ~23 MB | **~200 MB** |
| **Hardware Acceleration** | VMX128 (`Q8_0`) / Scalar (`Q4_0`) | **Full VMX128 SIMD (`Q1_0`) across all 6 Xenon threads** |

---

## Requirements & Compatibility

* **Console:** Modded Xbox 360 (**RGH 1.2 / RGH 3.0**, **JTAG**, **Freeboot**, or **ABadAvatar**).
* **Dashboard:** Aurora, Freestyle Dash, or XexMenu.
* **Emulator:** Also verified on **Xenia Canary** (`xenia_canary.exe qwen_server.xex`).

---

## Quick Start (Installation)

1. Download **`qwen_server.xex`** from the **[Releases](https://github.com)** section on the right.
2. Download **[Bonsai-1.7B-Q1_0.gguf](https://huggingface.co)** (237 MB) from Hugging Face and rename it to:
   ```text
   bonsai-1.7b-q1_0.gguf
   ```
   *(Note: If `bonsai-1.7b-q1_0.gguf` is not found, the title automatically falls back to `qwen3-0.6b-q4_0.gguf`).*
3. Copy both `qwen_server.xex` and `bonsai-1.7b-q1_0.gguf` into the same folder on your Xbox 360 HDD or USB drive.
4. Launch `qwen_server.xex` via Aurora or XexMenu.
5. Open **`http://<CONSOLE_IP>:8080`** in any browser on your phone or PC connected to the same local network.

---

## Credits & License

* **1-bit `Q1_0` Quantization & VMX128 Patch:** `zheka-360`
* **Original Engine (`QwenBox360`):** `j0hann3sk`
* **Homebrew SDK:** [`xenosworks/xsdk`](https://github.com)
* **License:** MIT License (see `LICENSE`).
