# `shifter-680m` Performance — Measured RDNA2 Results

All numbers on this page were **measured** on the test machine described in §1. Nothing is
estimated or extrapolated. Where a number is a single-rep diagnostic (not a warmup + 3-rep
benchmark) it is labelled as such.

Upstream's RDNA3 numbers (Radeon 780M / Ryzen 7 8745HS) live in
[`../PERFORMANCE.md`](../PERFORMANCE.md) and are **not comparable** to these: different GPU
generation, different shader path (WMMA vs Wave32 FP32-FMA), different memory subsystem.

---

## 1. Test hardware and software

| Item | Value |
|---|---|
| Machine | GMKtec K16 mini PC |
| CPU/APU | AMD Ryzen 7 7735HS (Zen 3+ / Rembrandt, 8C/16T) |
| GPU | AMD **Radeon 680M**, `gfx1035`, RDNA2, 12 CUs, **`cooperative matrix 0`** |
| Memory | 32 GB **LPDDR5-6400**, 64-bit bus → **51.2 GB/s** wire maximum (`amdgpu_top` reports "Peak Memory Bandwidth 51") |
| UMA carve | **8 GB** VRAM carve-out (BIOS); Linux `free` sees ~23.7 GB |
| Driver | Mesa RADV **26.0.8**, Vulkan **1.4.335** (`RADV REMBRANDT`) |
| OS / power | Linux, CPU governor **`powersave`** with `amd_pstate=active` (deliberately not modified) |
| Model | Qwen4-35B-A3B, **EXL3 3.17bpw** (`3.17bpw_h4_ng8`) + `IQ4_NL` engram; other verified models: Inkling-2-Mini EXL3, Ling-3.0-tiny EXL3 (§10) |
| Runtime | this fork, pure-Vulkan build (`make`, no `WITH_HSA`), `chunk=4096`, `layersPerSubmit=2` |

**Caveats that apply to every table below:**

- **Single machine, single 680M.** There is no second RDNA2 box to cross-check against. These
  are one-box results; treat them as a well-documented data point, not a hardware-class
  guarantee.
- **One runtime at a time.** The production `llama.cpp` server is stopped before any
  `shifter-680m` run; the two do not share the GPU.
- **`powersave` governor is intentional.** The box was not tuned for benchmarks (no governor,
  DPM, BIOS or kernel-cmdline changes). Numbers are what a stock K16 does.
- **Single-boot state matters.** A `MODE2` GPU reset can leave GTT ~7× slower until reboot.
  Every run below was on a clean boot with `MODE2 = 0` and a healthy memory-copy probe.

---

## 2. Optimization progression (Qwen4 EXL3 3.17bpw, 3.5K prefill)

Batched prefill did not exist for RDNA2 at first: the initial port ran one token per step.

| Stage | `pp` (tok/s) | Reps | Notes |
|---|---:|---|---|
| Serial fallback (M1/M2 port) | **~14.4** @1K | diagnostic | one token per step, so prefill ran at roughly the 1-token decode rate |
| M3 Wave32 batched prefill (`19f8207`) | **144.9** (144.9–145.8) @3.5K `sk0`; 136.1 @1K | warmup + 3 | `dp4a`/FMA GEMMs + non-WMMA attention/GDN; 3.5K `sk3` still invalid (ring timeout) |
| Phase 1A VRAM-first fix (`c00eafb`) | **452.0** (449.6–452.1) @3.5K `sk3` | warmup + 3 | allocation ordering fix; removes the 3.5K `sk3` wedge |
| Phase 4 RDNA2 FlashAttention (`d79e268`) | **522.4** (519.7–522.7) @3.5K `sk3`; **528.6** @`sk0`; **433.9** @1K | warmup + 3 | dense + grouped sparse-QSA prefill FA; `attn.core` `1,631.9 → 618.6 ms` |

- **M3 → Phase 4 is `3.61×`** (`144.9 → 522.4 tok/s`, same 3.5K prompt). The Phase 4 gain over
  Phase 1A is **+15.6 %**. Versus the serial fallback the gain is ~36×, but that pair is not
  prompt-matched (serial was measured at 1K) — indicative only.
- Against the same box's best `llama.cpp` Vulkan profile for this model (142.2 `pp` at 3.5K),
  Phase 4 is **`3.67×`**.
- Validity for the Phase 4 reps: `stage_sum / prefill_s` in `[0.95, 1.05]`, exact argmax
  (`553` @3.5K, `369` @1K) in every rep, `rings = 0`, `MODE2 = 0`, page faults `0`.
- Peak memory, Phase 4 3.5K: **VRAM 7,968–7,970 MiB of 8,192**, GTT **9,110 MiB**; clocks
  `sclk 2,200 MHz`, `mclk 800 MHz`, `gpu_busy` 100 %.

### Decode (Gate 1, `--gen 256`, warmup + 3 reps)

| Prompt | Config | `tg` tok/s (range) | tok/round | accept | vs `llama.cpp` `15.46` |
|---|---|---:|---:|---:|---:|
| 1K | 1-token (`--spec-k 0`) | **14.60** (14.6–14.6) | 1 | — | 94 % |
| 1K | MTP `K=3`, vocab 65536 | **31.00** (31.0–31.2) | 3.49 | 84.3 % | 2.01× |
| 1K | MTP `K=4`, vocab 65536 | **34.00** (34.0–34.0) | 4.25 | 85.9 % | **2.20×** |
| 3.5K | MTP `K=3` | **29.30** (29.2–29.4) | 3.40 | 82.6 % | 1.90× |
| 3.5K | MTP `K=4` | **31.30** (31.2–31.5) | 4.05 | 80.0 % | 2.02× |
| 64 tok | MTP `K=3` | **29.30** (29.2–29.3) | 3.23 | 76.9 % | 1.90× |
| 64 tok | MTP `K=4` | **28.60** (28.6–28.7) | 3.49 | 66.4 % | 1.85× |

- Recommended serving config: **`--spec-k 4 --mtp-vocab 65536`** with default
  `ENGINE_SPEC_CONF`; **`K=3` for very short prompts**, where `K=4`'s acceptance collapses and
  it pays for a 5th-token verify.
- 1-token decode at **~36.5 GB/s** derived is DRAM-wire saturation (~71 % of 51.2 GB/s at
  ~2.5 GB/token), not an attention or compute limit — see §4.

---

## 3. `llama.cpp` vs `shifter-680m` head-to-head (3 reps per length)

Same machine, same base model, one shared OpenAI streaming client, `temperature 0`,
`max_tokens 256`, thinking off, unique leading nonce per rep, prefix cache disabled on both
sides (`cache_prompt: false` / cleared shifter cache), 1 warmup discarded + **3 measured reps**.
The two runtimes load different containers of the model: `llama.cpp` runs the
IQ3_XXS GGUF + Q8_0 ngram profile, `shifter-680m` runs EXL3 3.17bpw + IQ4_NL engram.

| Prompt | prompt tok | `pp` llama.cpp | `pp` shifter | **ratio** | `tg` llama.cpp | `tg` shifter | **ratio** |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1K | 1,077 | 129.4 | **437.8** | **3.38×** | 18.5 | **28.4** | **1.53×** |
| 4K | 4,173 | 153.0 | **495.4** | **3.24×** | 18.3 | **24.3** | **1.33×** |
| 27.5K | 28,193 | 125.6 | **440.8** | **3.51×** | 16.2 | **23.1** | **1.43×** |
| 64K | 65,689 | 97.8 | **364.8** | **3.73×** | 15.6 | **22.8** | **1.46×** |

TTFT (time to first token) and wall time, same runs:

| Prompt | TTFT llama | TTFT shifter | wall llama | wall shifter |
|---|---:|---:|---:|---:|
| 1K | 9.09 s | **2.82 s** | 22.1 s | **11.5 s** |
| 4K | 28.22 s | **9.14 s** | 40.9 s | **18.7 s** |
| 27.5K | 226.0 s | **64.2 s** | 240.7 s | **75.2 s** |
| 64K | 673.2 s | **181.0 s** | 689.1 s | **191.6 s** |

- `shifter-680m` wins every length on prefill, decode, TTFT and wall. The prefill advantage is
  largest at 64K (**3.73×**, 181 s vs 673 s TTFT) — the long-context daily-driver case.
- Memory envelopes differ. `llama.cpp` pins VRAM at **8,179–8,183 MiB of 8,192** at every
  length (131K `q8_0` KV preallocation) and GTT grows 8,793 → 9,888 MiB. `shifter-680m` peaks
  at **7,594–7,830 MiB** VRAM with GTT 9,822 → 11,142 MiB, `free` available never below
  8,674 MiB, swap peak 360–422 MiB (no thrash).
- **The comparison is "best daily-driver config for each runtime", not equal algorithms.**
  `llama.cpp` runs MTP depth 1 (`--spec-draft-n-max 1`, p-min 0.5, accept ≈ 0.90); `shifter-680m`
  runs `--spec-k 4` (2.75–3.56 tok/round). Both are each engine's recommended setting.
- These 256-token streaming summary numbers are **not** the Gate 1 `--gen 256` probe numbers
  in §2 (different prompt shape and cache state); compare within a table, not across tables.
- 16/16 requests HTTP 200 on both runtimes, zero errors.

---

## 4. 128K context ladder and the bandwidth ceiling

Single-rep diagnostic ladder (not a benchmark), `--capacity 131072`, greedy `--gen 128`,
MTP `K=4`, fresh process per rung, 4K → 128K natural-text corpus:

| Context | `pp` tok/s | `tg` tok/s | accept | TTFT | peak VRAM | peak GTT | min `free` avail |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4K | 483.9 | 23.7 | 64 % | 8.6 s | 7,563 MiB | 9,822 MiB | 10,025 MiB |
| 16K | 449.3 | 23.6 | 59 % | 36.6 s | 7,868 MiB | 9,822 MiB | 10,428 MiB |
| 32K | 428.9 | 21.6 | 53 % | 76.5 s | 7,663 MiB | 10,438 MiB | 10,142 MiB |
| 64K | 364.5 | 23.4 | 67 % | 179.9 s | 7,773 MiB | 11,142 MiB | 9,390 MiB |
| **128K** | **293.0** | **20.9** | 62 % | 436.9 s | **7,987 / 8,192** | **12,484 MiB** | 8,003 MiB |

- `pp` decays **−39 %** from 4K to 128K while `tg` stays **20.9–23.7 tok/s**: decode is
  context-insensitive, prefill pays the growing sparse-QSA/attention cost.
- 128K completed in 437 s prefill with **~8.0 GB `free` headroom**, `rings = 0`, `MODE2 = 0`,
  no OOM, no swap thrash.

### Where the time goes

A separate single-rep `--timing` stage profile (4K vs 128K, derived bandwidth — the K16 APU
exposes **no hardware DRAM-bandwidth counter**, so every GB/s figure is
`engine-resident tensor bytes ÷ measured stage time`):

| Finding | Measurement |
|---|---|
| Prefill is **not** DRAM-bound | weight-streaming stages run at **0.2–7 GB/s** during prefill (4096-token chunks amortise the weight read; `head` is the exception at ~40 GB/s on its single per-call GEMM); `pp` `486.3 → 303.3 tok/s` from 4K → 128K |
| Prefill slowdown is **attention** | `attn.core` grows `+1.412 ms/token` (8 % → 48 % of prefill time) = **114 %** of the measured wall slowdown; every other stage is flat within ±0.05 ms/token |
| T=1 decode **is** DRAM-bound | every weight stage runs at **61–91 % of 51.2 GB/s** at both contexts; aggregate **37.4 GB/s (73 %)** at 4K and **35.8 GB/s (70 %)** at 128K |
| Attention is not the decode limiter | `attn.core` is only 2 % of the T=1 budget at 4K and 6 % at 128K |

K16 memory ceilings used for those percentages: **51.2 GB/s** wire max (64-bit LPDDR5-6400),
same-session probe copy **34.7–34.8 GB/s**, write **42.1 GB/s**, read→host 17.4 GB/s.

The practical consequence: **prefill is the lever** (it is compute/attention-latency-bound, and
the RDNA2 FlashAttention work is what moved 145 → 522 tok/s), while **decode is at the platform's
memory wall** and cannot be pushed much further on this box without faster memory.

---

## 5. Vision (`--mmproj`) verification

Single-rep validation, not a benchmark. `mmproj-F16.gguf` (889 MB), `--capacity 131072`,
`temperature 0`, `--no-thinking`, OpenAI `image_url` base64 data URIs.

| Image | vis tokens | prompt tok | prefill | result |
|---|---:|---:|---:|---|
| 1024×1024 UI screenshot | 1,024 | 1,063 | 5.56 s | menus correct; exact title bar `"K16 SETTINGS"` on the follow-up probe |
| 1280×960 bar chart | 1,200 | 1,246 | 6.75 s | values `12 / 27 / 41 / 8` and "Wednesday (Wed) 41" correct |
| 1920×1080 photo (resized to 1088) | 2,040 | 2,087 | 13.70 s | scene description complete and accurate |

- **5/5 requests HTTP 200**, coherent output, clean shutdown.
- Vision shader health: `vit_gemm_f16_rdna2` and `vit_attn_rdna2` at `sg=32`, **0 spills,
  `Scratch = 0`**, LDS 14.0 / 29.0 KiB within 32 KiB.
- Image-encode wall time (differential, measured): **3.47 s** (1,024 vis tokens),
  **4.37 s** (1,200), **9.50 s** (2,040). No submission came near the 2,000 ms `amdgpu`
  timeout (`rings = 0`, `MODE2 = 0`).
- Memory: VRAM peak **7,910 MiB of 8,192**, GTT **11,185 MiB**, swap peak 113 MiB.
- **Long-context + vision is unproven.** Largest tested prompt is ~2,090 tokens. A full 131K
  prompt *with* the 889 MB vision arena would very likely exceed the carve; use
  `--capacity 32768`–`65536` for vision until measured.

---

## 6. Reproducing these numbers

### 6.1 Build and model files

```sh
export PATH="$HOME/.local/opt/vulkan-sdk/1.4.363.1/x86_64/bin:$PATH"   # glslc ≥ 1.4.x
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json        # RADV, not llvmpipe
make -j"$(nproc)"                                                      # NO WITH_HSA on RDNA2

# EXL3 3.17bpw weights
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 3.17bpw_h4_ng8 --local-dir models/qwen4-exl3-3.17bpw
# IQ4_NL engram (streamed from SSD) and optional vision projector
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir models/qwen4
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

Confirm the startup log says `AMD Radeon 680M (RADV REMBRANDT)`, `cooperative matrix 0`.

### 6.2 Prefill (`pp`) — Gate 2 shape

1 warmup (discarded) + **3 measured reps, fresh process per rep**. `--ids` takes a
comma-separated token-id list; keep the 3,584-token list in a file and expand it.

```sh
./build/engine --model models/qwen4-exl3-3.17bpw \
  --engram models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --capacity 4096 --chunk 4096 --layers-per-submit 2 --timing \
  --prefill --gen 1 --ids "$(cat ids-3584.txt)" \
  --spec-k 3 --mtp-vocab 65536
```

Report the engine's own `prefill N tokens S s (X tok/s)` line per rep; discard the warmup;
report median and range. Swap `--spec-k 3 --mtp-vocab 65536` for `--spec-k 0` to reproduce the
528.6 tok/s `sk0` number.

### 6.3 Decode (`tg`) — Gate 1 shape

Same protocol with `--prefill --gen 256` and the prompt length you want (`--ids` truncated to
1,024 / 3,584 / 64 tokens). Fresh process per rep, 300 s watchdog.

```sh
./build/engine --model models/qwen4-exl3-3.17bpw \
  --engram models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --capacity 4096 --chunk 4096 --layers-per-submit 2 \
  --prefill --gen 256 --ids "$(cat ids-1024.txt)" \
  --spec-k 4 --mtp-vocab 65536
```

### 6.4 Server head-to-head (1K / 4K / 27.5K / 64K)

```sh
.venv/bin/python serve.py --model models/qwen4-exl3-3.17bpw \
  --engram models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --capacity 131072 --spec-k 4 --mtp-vocab 65536 \
  --host 127.0.0.1 --port 8001 --no-thinking
```

Then drive both runtimes with the same OpenAI streaming client:
`temperature 0`, `max_tokens 256`, `stream: true`, `stream_options.include_usage`,
`cache_prompt: false` on the `llama.cpp` side, and a fresh shifter cache dir plus a unique
leading nonce (`[RUN-ID-<uuid>]`) per rep. Report **server-side timings**
(`prompt_per_second` / `predicted_per_second` from `llama.cpp`, the `serve.py` per-request
`chat: … (… prefilled, … miss)` line for `shifter-680m`) plus client TTFT/wall as context.

### 6.5 131K ladder caveat

`--ids` cannot carry 16K+ prompts on the command line (`MAX_ARG_STRLEN` = 131,072 bytes; the
128K id string is ~573 KB). The ladder therefore drives `build/engine --serve` over its stdio
protocol (`{"op":"feed","ids":[…]}` then `{"op":"next_spec","max":N}`), which calls the same
`Model::prefill()` as `--prefill`. Serve mode uses engine defaults `chunk=4096`,
`layersPerSubmit=2`.

### 6.6 Health checks around every run

```sh
# GPU reset / fault counters must be 0 before and after
journalctl -k -b | grep -c 'MODE2 reset'
journalctl -k -b | grep -ci 'ring timeout\|gfxhub'

# Memory envelope (MiB), sample at ~0.1–0.25 s
cat /sys/class/drm/card*/device/mem_info_vram_used
cat /sys/class/drm/card*/device/mem_info_gtt_used

# Host headroom
free -m; swapon --show
```

If a `MODE2 reset` is seen, **reboot before trusting any throughput number**: GTT can stay
~7× slower (e.g. 5.6 vs 38.8 GB/s copy) until a full reboot, which looks exactly like a code
regression.

---

## 7. What these numbers are not

- Not an apples-to-apples algorithm comparison: `llama.cpp` MTP depth 1 vs `shifter-680m`
  `--spec-k 4`; both are each engine's recommended production config.
- Not multi-machine. One K16, one 680M.
- **Not a survey of RDNA2 parts.** The per-part table in the README's
  ["Other RDNA2 GPUs and APUs"](../README.md#other-rdna2-gpus-and-apus) section is a proportional
  model anchored to these 680M numbers **for the Qwen4-35B-A3B EXL3 3.17 bpw checkpoint only**; it is
  labelled as an estimate and is not a measurement.
- Not a tuned platform: `powersave` governor, stock DPM, stock 8 GB UMA carve.
- Not the RDNA3 path. For 780M/RDNA3 numbers see [`../PERFORMANCE.md`](../PERFORMANCE.md).
- Not a long-context + vision result (unproven; see §5).
- Single-rep diagnostics are labelled as such; only warmup + 3-rep tables support the headline
  ratios.

## 8. Real agent-harness demo — Pi vs llama.cpp (2026-12-13)

The same byte-exact binary-star three.js prompt was run through Pi 1.8.0 against shifter-680m
and llama.cpp, with both first turns cold (`cacheRead = 0`). Shifter measured **384.6 tok/s**
prefill / **27.31 tok/s** decode vs llama.cpp **155.0** / **17.81** on the deployed stacks.
The two HTML outputs, screenshots, telemetry and the full caveat (quantization differs; this is
not a pure engine A/B) are in
[`../results/2026-12-13-binary-star-pi/`](../results/2026-12-13-binary-star-pi/).

## 9. How close to the ceiling?

Measured against the hardware limits, these numbers are within roughly **10–15 %** of what the
680M can do: decode sits at 73 % of the 51.2 GB/s wire (37.4 GB/s, every weight stage 61–91 %),
prefill at 79–86 % of the practical roofline. The per-axis table, the reasons the wall is where it
is, and the open problems worth beating are in the README's
["Ceiling on the 680M"](../README.md#ceiling-on-the-680m--how-much-is-left) section.

## 10. Other verified models (EXL3, 2026-12-18/20)

Qwen4 remains the default, but Inkling-2-Mini and Ling-3.0-tiny also run on this 680M through
their EXL3 paths. These are **different models, tokenizers, quantizations and context caps**
than Qwen4 (which uses MTP `K=4`), so they are not an equal-algorithm A/B against it.

| Model | Cap / flags | Prompt | `pp` tok/s | `tg` tok/s | Peak GTT / VRAM |
|---|---|---:|---:|---:|---:|
| Inkling-2-Mini `sc_3.10bpw` | `--capacity 32768 --chunk 512 --spec-k 0` | 1K | 158.68 (157.88–158.68) | 12.6 | 2,899 / 8,111 MB |
| | | 3.5K | 112.84 (112.77–112.90) | 12.2 | |
| Ling-3.0-tiny `mul1` 4.0bpw | `--capacity 131072 --spec-k 0` | 1K | 529.95 (529.47–529.95) | 40.9 (40.7–41.0) | 81 / 4,855 MB |
| | | 3.5K | 408.8 (408.8–408.9) | 39.0 (38.9–39.0) | |

- Protocol: 1 warmup + 3 reps, unique leading nonce, `temperature 0`, `max_tokens 256`,
  `cache=miss`, timings from `serve.py` stderr `chat:` lines.
- The Inkling row is `model-expand/inkling2 @ f5fdff5` (now merged into `master`); the Ling row
  is `model-expand/ling-perf @ 134b917` (P1 shared-KV MLA + P3 native 4-bit EXL3 dense, all
  defaults). The public `da33d19` Ling baseline was 447.8 / 31.9 at 1K and 249.3 / 24.3 at
  3.5K with 5,061 MB VRAM. The deployed K16 engine is still `680m-prefill-perf @ d79e268`,
  which predates both, so these numbers belong to the staged builds.
- Ling DFlash speculative decoding was measured and parked: `K=0` was fastest on the K16
  (31.9 / 24.3 tok/s vs 24.6 / 17.9 at `K=4`, worse at `K=6/8/12`), so serve Ling with
  `--spec-k 0`.
- Against `llama.cpp` Q5_K_M on the same box, the final Ling build wins 3 of 4 throughput
  metrics (+8.0 % 1K `pp`, +2.8 % 1K `tg`, +0.8 % 3.5K `tg`; −29.3 % 3.5K `pp`) at ~30 % less
  GPU memory. Not an equal-quant A/B.
