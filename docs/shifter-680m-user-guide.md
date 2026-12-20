# Shifter-680M User Guide (AMD Radeon 680M / RDNA2 Linux PCs)

A hardware-generic guide to building, installing, configuring, and running `shifter-680m` on Linux PCs and mini PCs equipped with an **AMD Radeon 680M (RDNA2, `gfx1035`, 12 CUs, no `VK_KHR_cooperative_matrix` / WMMA)** and Mesa RADV. Other `gfx103x` RDNA2 parts take the same code path; see the README's ["Other RDNA2 GPUs and APUs"](../README.md#other-rdna2-gpus-and-apus) section for what is expected versus what has actually been executed.

---

## 1. Prerequisites & Build

### System Requirements
- **GPU & Driver:** AMD Radeon 680M (or compatible RDNA2 APU/GPU) on Linux with **Mesa RADV** (`Vulkan ≥ 1.3`, tested with Mesa `26.0.8` / Vulkan `1.4.335`).
- **Compiler:** `g++` (C++20) and `make`.
- **Shader Compiler (`glslc`):** Requires `glslc` supporting `GL_EXT_integer_dot_product` (Vulkan SDK `≥ 1.4.x`, e.g. `1.4.363.1`). Older distro packages such as `glslc 2023.8` will fail to compile the integer dot-product shaders.
- **Python (for `serve.py`):** Python 3.10+ with a virtual environment containing `numpy`, `tokenizers`, `jinja2`, `pillow`, and `huggingface_hub`.
- **Do NOT enable `WITH_HSA=1`:** The optional HIP/HSA build path hardcodes `gfx1103` (RDNA3). Always use the default pure-Vulkan `make` build on RDNA2.

### Build from Source
```bash
git clone https://github.com/milkboyinchina/shifter-680m.git
cd shifter-680m

export PATH="$HOME/.local/opt/vulkan-sdk/1.4.363.1/x86_64/bin:$PATH"
make -j$(nproc)
```
This produces `build/engine` and compiles all SPIR-V shaders into `build/spv/` (including the RDNA2 `*_rdna2.spv` fallbacks). All RDNA2 work is gated on `!hasCoop`, so the RDNA3 (`780M`) execution path is not modified by this fork; RDNA3 users can also test the RDNA2 fallback path via `ENGINE_NO_WMMA=1`.

### Python Environment (for OpenAI-Compatible Server)
```bash
python3 -m venv .venv
.venv/bin/pip install numpy tokenizers jinja2 pillow huggingface_hub
```

---

## 2. Supported & Compatible Models

`shifter-680m` uses shifter-native quantized checkpoints (`EXL3`, `SHI4`, `SQ6`), not standard `llama.cpp` GGUFs (except for the SSD-backed engram `.gguf_file` and optional vision `mmproj` GGUF).

| Model | Format | Resident Size | Radeon 680M Status |
|---|---|---:|---|
| **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** + IQ4_NL engram | [EXL3 `3.17bpw`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) + [`IQ4_NL` engram](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | **~16.6 GiB** | **Verified (Recommended)** — 4K–131K text + MTP `K=4`; the default |
| **Qwen4 Vision (`--mmproj`)** | [`mmproj-F16.gguf`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | **+~889 MiB** | **Verified** (UI/OCR, charts, photos; prompts up to ~2K tokens) |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | [EXL3 `sc_3.10bpw`](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) | **~10.0 GiB** | **Verified** — 4K/32K smoke + 3-rep benchmark; `--capacity 32768 --chunk 512 --spec-k 0` |
| [Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | [EXL3 `mul1` 4.0bpw](https://huggingface.co/milkboyinchina/Ling-3.0-tiny-EXL3-4.0bpw-mul1) | **~4.1 GiB** | **Verified** — smoke to 131K + 3-rep benchmark; `--capacity 131072 --spec-k 0` |
| Qwen4-35B-A3B | EXL3 [`4.17bpw`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) | ~20.9 GiB | Smoke-verified at 4K (loads and answers); longer context/MTP untested, tight on 32 GB |
| Qwen4-35B-A3B | [`SHI4`](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF) | ~22.9 GiB | **RDNA3 only** — SHI4 prefill GEMMs are WMMA |
| Qwen4-35B-A3B | EXL3 `2.17bpw_h3` / `2.65bpw_h4` | ~13.1 GiB (est.) | **Not loadable** — 2-bit trellis has no kernel (see below) |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | [`SQ4`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF) | ~21.8 GiB | **RDNA3 only** — SQ4 prefill GEMMs are WMMA |
| [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | [`SHI4`](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF) + [DSpark](https://huggingface.co/intuit/Inkling-2-Mini-dspark) | ~16.7 GiB | **RDNA3 only** — SHI4 prefill GEMMs are WMMA; DSpark is WMMA-only and refused on RDNA2 |

**Format × GPU (important):** only **EXL3** (plus the `int8`/`bf16` dense paths) has RDNA2 kernels.
The SHI4 / SQ4 / SQ6 GEMMs are WMMA-only — `gemm*`/`gemm_sq128` pipelines are created inside
`if (hasCoop)` in `src/model.cpp`, so on a `cooperative matrix 0` device they do not exist and a
dispatch would throw. A SHI4 or SQ4 checkpoint therefore loads on **RDNA3 only**; on RDNA2 download
EXL3. Measured EXL3-vs-SHI4 numbers on a 780M live in [`qwen4.md`](qwen4.md).

**EXL3 bit widths:** only the **GPU-decoded** tensors are width-restricted — the routed expert stacks
(uniform per layer, taken from expert 0's trellis) and `lm_head` must be **3, 4 or 5 bits**
(`for (uint32_t b : {3u, 4u, 5u})` in `src/qwen4.cpp`; prefill GEMMs `{3u, 4u}`; the shader's decoder
branches on `BITS == 3 / 4 / 5`). Dense projections, the shared expert, HC mixers, PLE and MTP dense
weights are decoded on the CPU at load (`decode_exl3_matrix` is bit-generic) and accept any width —
6-bit or 8-bit *dense* is fine. The `<N>.<xx>bpw_h<H>` naming means *N-bit experts + H-bit head*, so
`3.17bpw_h4` = 3/4 and `4.17bpw_h5` = 4/5 work, while `2.17bpw_h3` / `2.65bpw_h4` (2-bit experts) and
any quant with a 6- or 8-bit head have **no pipeline to dispatch** and fail at the first MoE dispatch,
not gracefully. A new width is not a constant change: the trellis tile is `TILE_U32 = 8·BITS` words
per group, the lane→(row,col) map is derived from `bits`, and 5-bit already needs its own shared-memory
layout (`shared uint s_tile[4][160]`); 6- or 8-bit needs a new decoder. See the README for the 16 GB
survey (no current checkpoint fits).

---

## 3. Starting, Loading & Running on Demand

### Always Force the RADV Vulkan ICD
If `llvmpipe` (CPU software Vulkan) is installed, Vulkan may select the CPU renderer by default. Always export the AMD RADV ICD before launching:
```bash
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json
```
Confirm `AMD Radeon 680M (RADV REMBRANDT)` appears in the startup log.

### Start the OpenAI-Compatible Server (`serve.py`)
```bash
cd shifter-680m
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  .venv/bin/python serve.py \
    --model models/qwen4-exl3-3.17bpw \
    --engram /path/to/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
    --capacity 131072 \
    --spec-k 4 \
    --mtp-vocab 65536 \
    --host 127.0.0.1 \
    --port 8001
```
To enable **vision**, add `--mmproj /path/to/mmproj-F16.gguf` (recommended `--capacity 32768` or `65536` on 32 GB / 8 GB UMA machines; see §5).

- **Startup time:** ~45–52 s cold / ~15–20 s warm (OS page cache).
- **Endpoints:** `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE, non-streaming, tool calling, base64 `image_url` data URIs when `--mmproj` is loaded).
- **On-demand load/unload:** `serve.py` loads eagerly at startup and has no built-in idle-unload. For on-demand use, start `serve.py` (or a `systemd --user` unit) only when needed; `SIGTERM` / `Ctrl-C` exits in `<0.1 s` and immediately releases all GPU and system RAM.
- **Network security:** `serve.py` has **no built-in authentication** (no key-based auth option). Keep `--host 127.0.0.1` and use an SSH tunnel (`ssh -L 8001:127.0.0.1:8001 <host>`) or an authenticated reverse proxy for LAN access.

---

## 4. Recommended Configuration

| Flag | Recommended (32 GB / 680M) | Notes |
|---|---|---|
| `--capacity` | `131072` (text) / `32768`–`65536` (vision) | Sparse-paged KV (`~22 MiB` per 1K tokens); zero speed penalty vs `4096` at short context. |
| `--spec-k` | **`4`** (`3` for very short `<100`-tok prompts) | MTP speculative decoding; `--spec-k 5` silently clamps to `K=4` on Qwen4 (`max_verify == 5`). |
| `--mtp-vocab` | **`65536`** | Short-list vocab cuts MTP draft latency ~2.7×. |
| `ENGINE_SPEC_CONF` | Default (`0.40,0.15,0.25`) | Keep default; setting `0` disables early-exit and slows `K=4` down. |
| `--compaction` | `bg_mask` (long multi-turn) or `off` | Automatically masks older tool outputs past 24K tokens. |
| `--no-thinking` | Optional | Disables Qwen4 `<think>` reasoning block for direct coding/JSON tasks. |

*Note:* `serve.py` exposes `--chunk` (Inkling-2-Mini needs `512`) but not `--layers-per-submit`; defaults are `chunk=4096`, `layersPerSubmit=2`.

---

## 5. RAM, VRAM & UMA Requirements

| System RAM | BIOS UMA Carve | Recommended Max Context (Qwen4 EXL3 3.17bpw) | Notes |
|---|---|---|---|
| **16 GB** | any | **Not viable for Qwen4** (needs ~20.5 GiB GPU total); **Ling-3.0-tiny EXL3 fits** (≈4.9 GiB GPU at 131K) but is untested on a 16 GB box | The smallest Qwen4 EXL3 is 16.97 GiB before KV/batch. Ling-3.0-tiny is 4.10 GiB of weights; for other models use llama.cpp with a GGUF or a bigger machine. |
| **24 GB** | 8 GB | `4K`–`16K` (tight) | Expect swap pressure above 16K; a smaller carve cuts context further. |
| **32 GB** | **8 GB** | **Up to `131K` text** (~20.5 GiB GPU total, ~8 GiB OS free) / **`32K`–`64K` with `--mmproj`** | Verified on 32 GB LPDDR5 with 8 GB UMA; VRAM-first ordering keeps KV & hot weights in VRAM. |
| **64 GB** | 8–16 GB | **`131K`+ text & vision** | Ample headroom for 4.17bpw / SHI4 checkpoints as well. |

**How small can the carve be?** The carve is not where the weights have to live — they spill into GTT,
which is the same DRAM — but it *is* where the non-evictable working set has to live:

- the batch/scratch arena: **~2.5 GiB at `chunk=4096`** (scales roughly with `--chunk`; `serve.py` exposes `--chunk`, default `4096`);
- the sparse KV: **~22 MiB per 1K tokens of `--capacity`**, and it is a **device-local-only** allocation
  (`bind_sparse_slices` has no host fallback) — it fails hard rather than spilling.

| Carve | Verdict |
|---|---|
| **0.5–2 GB** | **Below the working set.** The batch alone is ~2.5 GiB, so it is forced into GTT — the exact condition the VRAM-first fix removed: 2.1–4.7 s submissions, `amdgpu` 2 s ring timeouts, `MODE2` reset risk, and a 7× slower GTT path afterwards. Not recommended. |
| **4 GB** | Fits the batch plus ~64K of KV, no margin; weights spill to GTT. Expect the 8 GB numbers to hold on a healthy boot (measured GTT copy ≈ 38.8 GB/s vs VRAM 33.5–45.6), with more exposure if a reset degrades GTT. |
| **8 GB** | The verified point (measured 7,968/8,192 MiB peak at 128K). |

Smaller carves are not "just slower": they reintroduce the timeout failure mode and cap the usable
context. Changing the carve is a BIOS operation and a reboot; it is also outside this workspace's
rules (the split is intentionally left at 8 GB).

- **Storage:** Reserve ~22 GB on fast NVMe SSD for the streamed `IQ4_NL` engram file plus ~17 GB for the EXL3 weights (and ~900 MB for `mmproj-F16.gguf` if using vision). Inkling-2-Mini EXL3 is ~11.1 GB and Ling-3.0-tiny EXL3 ~4.1 GB, both without an engram.

---

## 6. Troubleshooting

1. **Very slow / CPU execution:** Ensure `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json` is set so Vulkan selects RADV instead of `llvmpipe`.
2. **Sudden ~7× slowdown after a GPU timeout (`MODE2 reset`):** Check `journalctl -k -b | grep 'MODE2 reset'`. On Linux `amdgpu`, a `MODE2` GPU reset can leave GTT running ~7× slower until a **full reboot**.
3. **OpenAI API notes:** `response_format: json_object` is accepted but not grammar-enforced; MTP speculative decoding is **numerically lossless** (`maxKL ≤ 1.85e-05`), not guaranteed bit-exact over long horizons.
