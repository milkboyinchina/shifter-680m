# shifter-680m

A fork of **[`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)** that ports
Shifter's pure-Vulkan engine to **AMD RDNA2** GPUs, headlined by the **Radeon 680M (`gfx1035`,
Rembrandt, 12 CUs)**. RDNA2 has no `VK_KHR_cooperative_matrix`, so this fork adds Wave32 fallback shaders
for prefill, attention, EXL3 GEMM, and the ViT vision path, gated behind
`cooperativeMatrix == false` so the upstream RDNA3/WMMA code paths are left untouched.

All credit for the engine, the quantization formats, and the RDNA3/WMMA implementation goes
upstream. Upstream's 780M README is preserved as
**[`README.upstream-780m.md`](README.upstream-780m.md)** (refreshed from `upstream/master @ 61a7e16`,
2026-12-20; includes the 32 Python-serving/docs commits since `33bc2bd` with no `src/` or shader
changes; its text still says `gfx1033` where it means the 680M — Rembrandt is
`gfx1035`, and `gfx1033` is Van Gogh), and the full RDNA2 port — Wave32
prefill GEMMs, FlashAttention, MTP verify and ViT vision — was **merged upstream as
[PR #29](https://github.com/busterwood/shifter-780m/pull/29)** on 2026-12-16 (merge commit
`f40b67d`; it supersedes the earlier, narrower PR #11, which is closed). Upstream
`busterwood/shifter-780m:master` carries the 680M path plus later serving/docs work; this fork
`master` (published `e9266fd` 2026-12-21) keeps the 680M-specific docs, performance notes,
model-expansion work (Inkling-2-Mini and Ling-3.0-tiny EXL3) and results that were
deliberately excluded from the PR. `master` merges upstream `61a7e16` (including the
`shifter_serve/` package split) with all 9 local server hooks preserved; host + K16 smoke
checks passed 2026-12-21 (Qwen4 text/vision, Inkling-2-Mini, Ling-3.0-tiny), and `e9266fd` is
**deployed on the K16** since 2026-12-21 (engine build md5
`f58351e71b1c751b1865d2908477def0`, 128 SPIR-V; the prior `d79e268` engine/build is kept in the
K16 backup `~/shifter-680m.bak-d79e268-20261221-0241.tar.gz`).

- **Architecture (what this fork adds):** [`docs/shifter-680m-architecture.md`](docs/shifter-680m-architecture.md)
- **Performance (measured 680M numbers):** [`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md)
- **Real agent-harness demo (Pi vs llama.cpp, same task):** [`results/2026-12-13-binary-star-pi/`](results/2026-12-13-binary-star-pi/)
- **User guide (build, run, memory, troubleshooting):** [`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md)

> [!IMPORTANT]
> Tested on **one** machine: a GMKtec K16 (Ryzen 7 7735HS, Radeon 680M, 32 GB LPDDR5-6400,
> 8 GB UMA carve). Numbers are specific to that box and that memory subsystem; see the
> performance page for the full test conditions and caveats.

**Scope: this is an APU engine.** It is designed, measured and tuned around **RDNA2 APUs with one
unified DRAM pool** (one 8 GB VRAM carve inside the same 32 GB, the remainder addressable as GTT),
where overflowing VRAM into GTT costs nothing extra. **On RDNA2 only EXL3 checkpoints load** —
SHI4 / SQ4 / SQ6 GEMMs are WMMA-only (see "checkpoint format" below). `gfx103x`
dGPUs take the same code path — the gate is a capability, not a device class — but they pay PCIe for
every spilled expert and have never been executed here. See
[Other RDNA2 GPUs and APUs](#other-rdna2-gpus-and-apus).

## Upstream vs This Fork

| | Upstream `shifter-780m` | This fork `shifter-680m` |
|---|---|---|
| Target GPU | Radeon 780M / `gfx1103` (**RDNA3**, WMMA) | Radeon 680M / `gfx1035` (**RDNA2**, no cooperative matrix) |
| Compute path | `VK_KHR_cooperative_matrix` WMMA shaders | Wave32 `dp4a`/FP32-FMA `*_rdna2.comp` fallbacks |
| Prefill attention | transposed WMMA FlashAttention | dense + grouped sparse-QSA FlashAttention, `BM=16`/`BN=64`, `D=256` |
| EXL3 / INT8 / BF16 GEMM | WMMA tiles | Wave32 GEMMs (`exl3_gemm_rdna2`, `gemm_i8_rdna2`, `gemm_bf16_rdna2`, HC up-mix) |
| Vision (`--mmproj`) | WMMA ViT | `vit_gemm_f16_rdna2` + `vit_attn_rdna2` (0 spills) |
| VRAM allocation | upstream order | VRAM-first KV/QSA commit on `!hasCoop` (avoids the 2 s `amdgpu` ring-timeout / `MODE2` wedge) |
| Verified model | Qwen4-35B-A3B (SHI4, EXL3 4.17bpw), Qwen3.6, Inkling-2 | **Qwen4-35B-A3B EXL3 3.17bpw + IQ4_NL engram** (default; text 4K–131K, MTP, vision), **Inkling-2-Mini EXL3** (32K cap, plain decode) and **Ling-3.0-tiny EXL3** (131K cap, plain decode); **EXL3 is the only loadable format on RDNA2** |
| RDNA3 code paths | reference | **not modified by the RDNA2 port** — the port made 0 `Makefile` edits; on current `master` 15/19 WMMA shaders present at `27a9eda` are byte-identical and the other 4 changed only in upstream #19 (Q8 KV cache, guarded off on RDNA2). Static audit; no 780M silicon was available here |
| HSA/HIP add-in | optional `WITH_HSA=1` | **not supported on RDNA2** (hardcodes `gfx1103`); pure-Vulkan build only |

## Headline 680M results

Qwen4-35B-A3B, EXL3 3.17bpw + `IQ4_NL` engram, MTP speculative decoding, `temperature 0`.

| Workload | `shifter-680m` | `llama.cpp` Vulkan (same box) | Ratio |
|---|---:|---:|---:|
| prefill 3.5K (`--spec-k 3`) | **522.4 tok/s** | 142.2 tok/s | **3.67×** |
| prefill 3.5K (`--spec-k 0`) | **528.6 tok/s** | — | — |
| prefill 1K | **433.9 tok/s** | — | — |
| decode 1-token, 1K | **14.60 tok/s** | 15.46 tok/s | 0.94× |
| decode MTP `K=4`, 1K | **34.00 tok/s** | 15.46 tok/s (1-token) | **2.20×** |
| prefill 1K / 4K / 27.5K / 64K | **437.8 / 495.4 / 440.8 / 364.8** | 129.4 / 153.0 / 125.6 / 97.8 | **3.24–3.73×** |
| decode 1K / 4K / 27.5K / 64K | **28.4 / 24.3 / 23.1 / 22.8** | 18.5 / 18.3 / 16.2 / 15.6 | **1.33–1.53×** |
| 128K context (single-rep ladder) | **293.0 tok/s** prefill, **20.9 tok/s** decode, VRAM **7,987 / 8,192 MiB** | — | — |
| vision (`--mmproj`) | 1,024–2,040 vis tokens, 3.5–9.5 s encode, VRAM peak 7,910 / 8,192 MiB | — | — |

**Test box:** GMKtec K16, Ryzen 7 7735HS, Radeon 680M `gfx1035` (RDNA2, 12 CUs),
32 GB LPDDR5-6400 (51.2 GB/s wire max), 8 GB UMA carve, Mesa RADV 26.0.8, `powersave`
governor. Warmup discarded + 3 measured reps, medians; streaming head-to-head with thinking
off, prefix cache disabled on both sides, unique leading nonce per rep. `llama.cpp` runs its
recommended MTP depth-1 IQ3_XXS GGUF profile and `shifter-680m` its recommended `--spec-k 4`
EXL3 3.17bpw profile, so the decode
comparison is "best daily-driver config each", not an equal-algorithm benchmark. Full tables,
ranges, memory envelopes and reproduction commands:
[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md).

**Other EXL3 families verified since** (separate models, not comparable to the Qwen4 rows
above): Inkling-2-Mini (`sc_3.10bpw`, 32K cap, plain decode) measures **158.7 pp / 12.6 tg**
at 1K and **112.8 / 12.2** at 3.5K; Ling-3.0-tiny (`mul1` 4.0bpw, 131K cap, plain decode)
measures **530.0 / 40.9** at 1K and **408.8 / 39.0** at 3.5K on the current branch (published
baseline **447.8 / 31.9** and **249.3 / 24.3**). Both ran on isolated staging builds that are
now merged into `master`; `master @ e9266fd` is deployed on the K16 since 2026-12-21 (prior
`d79e268` engine kept as rollback backup). Conditions and caveats:
[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md) §10.

## Ceiling on the 680M — how much is left?

Measured against the hardware limits, this engine is within roughly **10–15 %** of what a Radeon
680M can do on this box. The remaining headroom is not in tuning flags:

| axis | measured | physical ceiling | left |
|---|---|---|---:|
| Decode, 1-token | 14.60 tok/s, **37.4 GB/s = 73 %** of the 51.2 GB/s LPDDR5-6400 wire | ~41 GB/s practical (~80 % wire) ≈ 16.5 tok/s | **~+10–13 %** |
| Decode, MTP `K=4` | 34.00 tok/s (85.9 % accept, 2.33×) | ≈ 38 tok/s at the same acceptance | **~+11 %** |
| Prefill, 3.5K | 522.4 tok/s, **79–86 %** of practical roofline; FlashAttention at 2.20 TFLOPS useful | ~600 tok/s | **~+10–20 %** |
| Prefill, 128K | 293.0 tok/s | attention-bound (`attn.core` 8 % → 48 % of prefill) | tuning target |
| Memory | 7.97 / 8 GiB VRAM + 9.1–11.1 GiB GTT at 131K | 32 GB box, 8 GB carve (intentionally fixed) | none |
| Context | 131K verified | larger needs more VRAM than the carve | blocked by BIOS split |

Why the wall is where it is:

- **Decode is DRAM-bound.** Every weight stage already runs at 61–91 % of the 51.2 GB/s wire, and the
  wire itself is the platform's 64-bit LPDDR5-6400 limit. The governor, power profile and UMA split
  are deliberately left stock here.
- **Prefill is compute-bound on 12 CUs with no cooperative matrix.** RDNA2 (`gfx1035`) cannot run
  WMMA, so the RDNA3 cooperative-matrix shaders are off the table; Wave32 `dp4a` / FP32-FMA is the
  ISA ceiling, and 2.20 TFLOPS useful is 65 % of the 3.38 TFLOPS FP32 peak.
- **The two ideas that look like big levers do not pay here**: MoE hot-expert tiering can only touch
  the 20.5 % of per-token traffic that is routed experts, and on an APU "VRAM → GTT → host" is one
  DRAM pool; dGPU spill is PCIe-bound and unverified.

### Where I stop — and where you can take it further

I'm stopping the 680M tuning here, and I'd be glad if someone picks it up. The engine is within
~10–15 % of what this hardware can do, and what remains is not a tuning flag: decode sits at the
DRAM wire, prefill at the FP32 roofline, and the host side is deliberately left stock (a 22 GB engram
that never fits 32 GB RAM, 360–422 MiB swap at 131K, a `powersave` governor and a fixed 8 GB carve).
Whether the next gain comes from an engine-side idea or from tuning the host, it belongs in a PR —
there is no "finished" sign on this path.

Everything needed to beat these numbers is already here: the measured baseline, the per-axis ceiling
table above, the validation protocol in
[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md) §6 (warmup + 3 reps, unique
nonce, `cache_prompt: false`, `rings = 0`, `MODE2 = 0`), and the open problems listed right below.
This project could only test a 680M with 32 GB RAM — a 780M, a 16 GB APU, a `gfx10` dGPU, another
quantisation, or a smaller Qwen4 model are all places where a contribution is worth more than
another 2 % on this box. Try it, measure it, open an issue or a PR with the raw numbers; if a change
is reproducible and leaves the RDNA3 path untouched, it belongs in this fork and upstream.

### What would actually move it — six concrete openings

Roughly in order of expected value:

1. **Find the `3.65bpw_h5` decode bug.** It loads (18.08 GiB, 15.3 s) and outputs incoherent text on
   every prompt, while its files hash-match HF exactly; it is the only checkpoint combining 3-bit
   experts with a 5-bit head. A layer-wise hidden-state diff or an exllamav3 cross-check would
   attribute it. See `results/20261214-2105-shifter-680m-exl3-365-vs-417-loadtest.md` in the tuning
   workspace.
2. **Port a smaller Qwen4 model** (backlog E14): `Theunixroot/Qwen4-9B-A3B` has the same geometry but
   48 experts; it needs an EXL3 quant, relaxing `experts == 256`, and a bounds mask in `topk.comp`.
   That is the only realistic 16 GB path and would be roughly twice as fast as the 35B on 32 GB.
3. **Add 2-bit expert kernels** (`exl3_gemv_2` / `exl3_gemm_2`): unlocks the 10–14 GiB community
   quants and 16 GB boxes, but needs a new trellis tile geometry (`TILE_U32 = 8·BITS` is fixed for
   3/4/5).
4. **Long-context prefill** at 64K–128K, where `attn.core` grows to 48 % of the time — the one place
   with double-digit headroom left.
5. **dGPU measurements** for the `gfx10` parts: the validated traffic model predicts ≈72 tok/s
   1-token / ≈158 MTP on a 16 GB card, but nothing has run on one.
6. **Verify on RDNA3** (780M): the RDNA3 path is statically invariant (the port made 0 `Makefile`
   edits; 15/19 WMMA shaders from `27a9eda` are byte-identical, the other 4 changed only in
   upstream #19) and `ENGINE_NO_WMMA=1` lets a 780M owner exercise the RDNA2 path, but no
   RDNA3 silicon was available here.

Already tried and measured — please don't re-spend the time: Phase 2 EXL3 GEMM tiling (`−2.7 %`
`moe.gateup+down`, reverted), hot-expert tiering (bounded by 20.5 %), SHI4/SQ4 on RDNA2 (prefill
GEMMs are WMMA-only).

## Models

**Verified running here (Radeon 680M, measured):**

| Model | Checkpoint | Resident | Evidence |
|---|---|---:|---|
| **Qwen4-35B-A3B** ([base](https://huggingface.co/Qwen/Qwen4-35B-A3B)) | [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) `3.17bpw_h4_ng8` + `IQ4_NL` engram from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | ~16.6 GiB | text 4K–131K, MTP `K=4`, 3-rep `pp`/`tg` gates, `--check-decode` / `--check-verify` |
| **Qwen4-35B-A3B + vision** | the above + `mmproj-F16.gguf` ([same repo](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)) | +~889 MiB | UI/OCR, chart, photo; prompts up to ~2K tokens, 5/5 HTTP 200 |
| **Inkling-2-Mini** ([base](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) | [`turboderp/Inkling-2-Mini-exl3`](https://huggingface.co/turboderp/Inkling-2-Mini-exl3) `sc_3.10bpw` | ~10.0 GiB weights (+ KV) | text 4K–32K, plain decode; `--capacity 32768 --chunk 512 --spec-k 0`, 3-rep `pp`/`tg` |
| **Ling-3.0-tiny** ([base](https://huggingface.co/inclusionAI/Ling-3.0-tiny)) | [`milkboyinchina/Ling-3.0-tiny-EXL3-4.0bpw-mul1`](https://huggingface.co/milkboyinchina/Ling-3.0-tiny-EXL3-4.0bpw-mul1) | ~4.1 GiB weights (+ KV) | text up to 131K, plain decode; `--capacity 131072 --spec-k 0`, 3-rep `pp`/`tg` |

**Loadable, smoke-tested, not benchmarked on the 680M:**

| Model | Checkpoint | Resident | Why it should work |
|---|---|---:|---|
| Qwen4-35B-A3B | [`turboderp`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) `4.17bpw_h5_ng8` | ~20.9 GiB | 4-bit experts + 5-bit head; **loads and answers correctly on the 680M** (2026-12-14 smoke: `LOADED`, `Paris`), long context untested |

**`3.65bpw_h5_ng8` loads but is broken — do not use it.** On 2026-12-14 it loaded cleanly
(18.08 GiB resident, 15.3 s) and then produced incoherent text on 4/4 prompts, while its files
hash-match HF's LFS objects exactly. It is structurally `3.17` with a 5-bit head, and `4.17` with
3-bit experts — the combination "3-bit experts + 5-bit head" is the suspect. Measurements:
`results/20261214-2105-shifter-680m-exl3-365-vs-417-loadtest.md` in the tuning workspace.

**24 GB budget (8 GB carve + ~18 GB GTT):** `3.17bpw_h4` (16.97 GiB) and `4.17bpw_h5` (≈20.9 GiB
resident; measured 19.95 GiB at 4K) fit, leaving room for KV and batch. Nothing larger does:
`5.13bpw_h6` (~24 GiB) and
`6.08bpw_h6` (~29 GiB) ship a 6-bit `lm_head`, and every community "24 GB" quant checked fails the
same way — `Mia-AiLab/…-EXL3-24GB` (head 8), `Mia-AiLab/Cyber-Frost-…-24GB` (head 6),
`SolsticeAI/…-True4bit` (head 6), `ProCreations/…-4.5bpw` (head 8, experts 4/5/6),
`Kryzern/Ember-4-35B-A3B` (2-bit experts). Also note every `turboderp` revision carries a ~19.4 GiB
`ngram_embedding.safetensors` that the loader **skips** (`src/exl3_loader.cpp`) — supply
`--engram` from [unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) or PLE is off.

**Not loadable on RDNA2:**

- [chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF](https://huggingface.co/chrisjaustin/Qwen4-35B-A3B-SHI4-GGUF),
  [hif1000/Qwen3.6-35B-A3B-SQ4-GGUF](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF),
  [chrisjaustin/Inkling-2-Mini-SHI4-GGUF](https://huggingface.co/chrisjaustin/Inkling-2-Mini-SHI4-GGUF)
  (+ [`intuit/Inkling-2-Mini-dspark`](https://huggingface.co/intuit/Inkling-2-Mini-dspark) drafter) —
  the SQ/SHI **prefill** GEMMs are WMMA-only, so these are RDNA3 checkpoints.
- EXL3 `2.17bpw_h3` / `2.65bpw_h4` — 2-bit trellis, no kernel (3/4/5 only). Same
  [`turboderp`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3) repo, other branches.
- **Mixed-bit and 2-bit EXL3 quants.** Only the **GPU-decoded** tensors are width-restricted: the
  routed expert stacks (one width per layer, from expert 0's trellis) and `lm_head` must be **3/4/5**.
  Everything else — dense projections, shared expert, HC mixers, PLE, MTP dense — is decoded to
  int8/bf16 on the CPU at load and accepts any integer width, so 6- or 8-bit *dense* is fine.
  `Mia-AiLab/Cyber-Frost-35B-EXL3-16GB` and `Mia-AiLab/Qwen4-35B-A3B-EXL3-16GB` fail on **2-bit
  gate/up experts** plus a **6-bit `lm_head`**, despite an otherwise exact Qwen4-MoE geometry
  (40 layers, 256 experts, hidden 2048, hc 4/256). Architecture: supported. Quant: not.

**16 GB boxes: nothing on HF loads today.** With 16 GiB total, weights must be ≲14 GiB after the OS,
batch (2.5 GiB at `chunk=4096`, 0.6 GiB at `chunk=1024`) and KV. Every sub-17 GiB Qwen4-EXL3
checkpoint found so far gets there by mixing unsupported widths: `Mia-AiLab/…-EXL3-16GB` (10.4 GiB,
2-bit gate/up experts + 6-bit head), `Mia-AiLab/…-EXL3-12GB` (2-bit experts + 6-bit head),
`toriset/…-2.0bpw-v2` (2-bit), and `tekosML/…-EXL3-16GB` (14.1 GiB — **all experts 3-bit ✓, but a
6-bit `lm_head`**). The stock `3.17bpw_h4_ng8` is 16.97 GiB, already over budget. The nearest
loadable-ish candidate is the tekosML checkpoint once its single head tensor is re-quantized to
4-bit; until then, no Qwen4 checkpoint fits 16 GB. (Outside the Qwen4 family, Ling-3.0-tiny EXL3
at 4.10 GiB does fit; see the [user guide §5](docs/shifter-680m-user-guide.md).)

**The real 16 GB unlock would be a smaller Qwen4-family model.**
[`Theunixroot/Qwen4-9B-A3B`](https://huggingface.co/Theunixroot/Qwen4-9B-A3B) is a Qwen4-MoE text
model with the *same* 40 layers, hidden 2048, head_dim 256 and hc 4/256 — only its **48 experts**
differ from the 256 the engine assumes. At 3–4 bpw it would weigh ≈4.5 GiB, which fits a 16 GB box
with room to spare. Two things stand between it and running: no EXL3 conversion exists yet (BF16
safetensors + a GGUF do), and the engine asserts `experts == 256` while `topk.comp` reads a fixed
8 × 32 = 256 logits with no bounds check. Both are small, well-scoped changes — see backlog E14.

**Anything else** — Llama, MiniCPM, Gemma, … — has no loader at all: the graph code is per family
(`qwen4.cpp`, the Qwen3.6 path in `model.cpp`, `inkling.cpp`). Porting an architecture is a code
project (loader + quant path + kernels + numerics gates), not a download.

### Model expansion (ongoing)

Qwen4 is the default family, but it is no longer the only one verified on the 680M: Inkling-2-Mini
and Ling-3.0-tiny now load and run through their EXL3 paths too. Candidates are tracked in a
curated, evidence-backed catalog that marks each one launchable, blocked or broken, so nothing is
presented as an option before it has evidence. As of 2026-12-20:

| Candidate | State | Notes |
|---|---|---|
| **Inkling-2-Mini** (EXL3 `sc_3.10bpw`; 3-bit experts, 5-bit head) | **benchmarked** | 32K cap (`--chunk 512`), plain decode: pp 158.7 / tg 12.6 at 1K, pp 112.8 / tg 12.2 at 3.5K. The SHI4 + DSpark path remains RDNA3-only (WMMA). |
| **Ling-3.0-tiny** (EXL3 `mul1` 4.0bpw) | **benchmarked** | 131K cap, plain decode: pp 530.0 / tg 40.9 at 1K, pp 408.8 / tg 39.0 at 3.5K on the current branch (published baseline 447.8 / 31.9 and 249.3 / 24.3). DFlash speculative decoding was tried and parked — `K=0` is fastest on the K16. |
| **MiniCPM5-15B-A2.5B** (EXL3) | deferred | no `minicpm5_moe` graph; upstream ExLlamaV3 lacks it too, so quantization is blocked upstream. |
| **LFM2.5-8B-A1B** | deferred | dropped by user decision in favor of Ling-3.0-tiny; no `lfm2_moe` graph. |
| **ZAYA1.5-8B-Diffusion** | deferred | non-autoregressive block diffusion with no EXL3 asset. |

New families are text-only base decode first; vision, MTP and draft heads for them come later.
Promotion stays strictly gated: numeric parity against a CPU reference, then a K16 load smoke,
then a 3-rep benchmark only on an explicit "go" — anything short of that stays non-launchable in
the catalog. Qwen4 remains the default profile.

## Quick Start (Radeon 680M)

Prerequisites: Linux with **Mesa RADV**, `g++` (C++20), `glslc` ≥ 1.4.x (Vulkan SDK), Python
3.10+ with [`uv`](https://docs.astral.sh/uv/), **32 GB RAM total, of which 8 GB is carved out for the GPU** (≈24 GB left for Linux), and
~40 GB of fast SSD (≈17 GB weights + ≈22 GB
engram + ≈0.9 GB vision projector). Do **not** build with `WITH_HSA=1` on RDNA2.

> [!WARNING]
> **Only EXL3 checkpoints run on RDNA2, and only their 3/4/5-bit revisions.** The engine instantiates
> EXL3 pipelines for `bits ∈ {3,4,5}` (`src/qwen4.cpp`), so the `2.17bpw_h3_ng8` and
> `2.65bpw_h4_ng8` revisions — which contain **2-bit** trellis tensors — have no pipeline to dispatch.
> The SHI4 GGUF that upstream's README recommends is WMMA-only and equally unloadable on a 680M.
> Use `3.17bpw_h4_ng8` (verified) or `4.17bpw_h5_ng8`.

### 1. Build

```sh
git clone https://github.com/milkboyinchina/shifter-680m.git
cd shifter-680m

export PATH="$HOME/.local/opt/vulkan-sdk/1.4.363.1/x86_64/bin:$PATH"   # glslc with integer-dot-product
make -j"$(nproc)"                                    # builds build/engine + SPIR-V shaders
uv sync
```

`make` builds `build/engine` and compiles every SPIR-V shader, including the RDNA2
`*_rdna2.spv` fallbacks.

### 2. Download Qwen4-35B-A3B (EXL3 3.17bpw + engram)

```sh
# weights (~17 GB, direct safetensors load, no conversion)
.venv/bin/hf download turboderp/Qwen4-35B-A3B-exl3 \
  --revision 3.17bpw_h4_ng8 --local-dir models/qwen4-exl3-3.17bpw

# SSD-backed engram table (~22 GB, streamed from NVMe)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file --local-dir models/qwen4

# optional: vision projector (~899 MB)
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  mmproj-F16.gguf --local-dir models/qwen4
```

### 3. Serve

```sh
VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json \
  .venv/bin/python serve.py \
    --model models/qwen4-exl3-3.17bpw \
    --engram models/qwen4/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
    --capacity 131072 \
    --spec-k 4 --mtp-vocab 65536 \
    --host 127.0.0.1 --port 8001
```

Add `--mmproj models/qwen4/mmproj-F16.gguf` for images (use `--capacity 32768`–`65536` when
vision is enabled; 131K + vision is unproven on 8 GB of VRAM). `serve.py` has **no built-in
authentication** — keep it on loopback or put it behind an authenticated proxy.

For the other verified families, drop the engram/vision/MTP flags: Inkling-2-Mini needs
`--capacity 32768 --chunk 512 --spec-k 0`, and Ling-3.0-tiny `--capacity 131072 --spec-k 0`.
See the [user guide §2](docs/shifter-680m-user-guide.md) for the per-model limits.

### 4. Test

```sh
curl -s http://127.0.0.1:8001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Explain why unified memory helps local MoE inference in two sentences."}],
    "enable_thinking": false,
    "max_tokens": 128,
    "temperature": 0
  }'
```

Recommended flags, memory limits, `MODE2`-reset troubleshooting and the on-demand
load/unload pattern are in [`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md).

## Other RDNA2 GPUs and APUs

Nothing in this fork keys off the 680M. The RDNA2 path is chosen by a **capability**, `hasCoop =
gpu_.info().cooperativeMatrix` (`src/vk.cpp`, `src/model.cpp`, `src/qwen4.cpp`), which every
`*_rdna2.comp` dispatch follows. There is no `gfx1035` string, no device-ID and no `REMBRANDT`
check in the engine or the shaders, so the rest of the `gfx103x` family falls into the same code
path automatically.

**Only the 680M has actually executed this code.** Everything below is a capability audit plus a
proportional estimate — useful for deciding whether a part is worth trying, not a result.

### 1. The capability gate (why the rest of RDNA2 qualifies)

| Requirement | Where it is used | `gfx103x` status |
|---|---|---|
| `VK_KHR_cooperative_matrix` **absent** | picks `*_rdna2` GEMM / FlashAttention / ViT pipelines over the WMMA ones | Mesa RADV enables cooperative matrix only on **GFX11+** (`radv_cooperative_matrix_enabled()`), so *all* RDNA1/RDNA2 (`gfx101x`/`gfx103x`) land on the RDNA2 path by construction |
| `minSubgroupSize = 32` **and** `COMPUTE` in `requiredSubgroupSizeStages` | every compute pipeline is created with `requiredSubgroupSize = 32` + `REQUIRE_FULL_SUBGROUPS` (`src/vk.cpp`) | RADV: `minSubgroupSize = 32` for `gfx_level >= GFX10`. gfx9/Vega is 64-only with no required-size stages → **Vega and older cannot run this code** |
| `VK_EXT_subgroup_size_control` + Vulkan 1.3 device features (`synchronization2`, `maintenance4`, `scalarBlockLayout`, `vulkanMemoryModel`, …) | device creation | present on all `gfx103x` |
| `shaderInt64`, `bufferDeviceAddress`, `shaderInt8`, `shaderFloat16`, `storageBuffer8BitAccess`, `shaderFloat64` | `buffer_reference` addressing in `common.glsl`, quantized kernels | present on all `gfx103x` |
| `VK_KHR_shader_integer_dot_product` (4×8 packed, signed) | `dp4a` EXL3 / SHI / INT8 GEMMs | present on all `gfx103x` (`integerDotProduct4x8BitPackedSignedAccelerated = 1`) |
| **checkpoint format** | RDNA2 kernels exist for **EXL3** (plus `int8`/`bf16` dense); the SHI4/SQ4/SQ6 GEMMs are created only under `if (hasCoop)` in `src/model.cpp` | **EXL3 only** on `gfx103x`. A SHI4/SQ4/SQ6 checkpoint has no pipelines to dispatch and loads on RDNA3 only |
| sparse buffer residency *(optional)* | sparse-paged KV; falls back to dense KV when missing | present on all `gfx103x` |
| ~20 GB of GPU-visible memory | weights + KV + batch for the verified checkpoint | **not** device-generic — see the fit column below |

Scope notes: this assumes **Mesa RADV**. A driver that advertised cooperative matrix on `gfx103x`
would send the engine down the WMMA path, which RADV/ACO cannot assemble on these chips at all.
RDNA1 (`gfx101x`) meets the same gates on paper; it is untested and the `dp4a` kernels were never
exercised there.

### 2. Estimated throughput — **not measured**

**Scope:** Qwen4-35B-A3B, EXL3 3.17 bpw + `IQ4_NL` engram only (the verified checkpoint),
`--capacity 4096`, `temperature 0`, default `ENGINE_SPEC_CONF`; `pp` = 3,584-token prefill,
`tg` = 1K-prompt `--gen 256` (commands: [performance page](docs/shifter-680m-performance.md) §6).
Other checkpoints need their own anchor — bytes/token track bpw, ALU/token tracks active params.

**Derivation.** The 680M's measured profile (performance §4) says prefill is compute-bound and
decode is DRAM-bound, so each estimate scales by the resource that binds it:

| Term | Formula | 680M check |
|---|---|---|
| `pp` | `522.4 × (CU/12) × (GHz/2.2)` — compute-bound; weights stream at only 0.2–7 GB/s | 522 |
| `tg` DRAM | `14.60 × (BW/51.2 GB/s)` — 73 % of wire, 2.56 GB read per token | 14.6 |
| `tg` ALU | `≈ 3.3 × CU × GHz` — 6.5 G weights/token × ~3 ops ÷ (CU × 64 lanes × GHz) | 87 |
| `tg` | `min(DRAM, ALU)` | 14.6 |
| `tg` MTP `K=4` | ×2.33 when DRAM-bound, ×1.5–2 when ALU-bound | 34.0 |

The ALU row is what keeps the 2-CU entry honest: at 3.17 bpw decode touches ~6.5 G weights/token and
EXL3 trellis + `dp4a` costs ~3 ALU ops each, so 2 CU @ 2.2 GHz caps near 14 tok/s however fast its
memory is.

**All rows: same checkpoint; `pp` = 3.5K-token prefill, `tg` = 1K-prompt `--gen 256`; APU memory is treated as uniform (VRAM + GTT are the same DRAM).**

| GPU | Class | gfx | CUs | boost | mem BW | est. `pp` 3.5K | est. `tg` 1-tok | est. `tg` MTP `K=4` | Verified checkpoint fits? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Radeon 680M** | iGPU | `gfx1035` | 12 | 2.2 GHz | 51.2 GB/s | **522** *(measured)* | **14.6** *(measured)* | **34.0** *(measured)* | **Yes** — verified: **32 GB total, 8 GB carved out** (≈24 GB left for Linux) |
| Radeon 660M | iGPU | `gfx1035` | 6 | 1.9 GHz | 38.4 GB/s | ≈ 226 | ≈ 11 | ≈ 26 | Only a 32 GB laptop with an 8 GB carve (4 GB = short context only; 0.5–2 GB won't fit the working set); most 660M boxes are 16 GB → no |
| Radeon 610M (Ryzen 7000 desktop) | iGPU | `gfx1036` | 2 | 2.2 GHz | 89.6 GB/s | ≈ 87 | ≈ 5–10 ‡ | ≈ 10–20 ‡ | Yes on a 32–64 GB desktop (large carve possible), but very slow |
| Van Gogh / Steam Deck | iGPU | `gfx1033` | 8 | 1.6 GHz | 88 GB/s | ≈ 253 | ≈ 25 † | ≈ 58 † | No — 16 GB shared, weights alone are ~16.6 GiB |

**dGPUs (`gfx1030`/`31`/`32`/`34`): code-compatible, unverified.** The same capability gate applies
(§1), and the existing Tier-1-first placement already keeps the always-read ~80 % of per-token traffic
in VRAM — so a 16 GB card should hold ~70 % of the expert weights and land near **70–80 tok/s**
1-token (~150 with MTP), while 8–12 GB cards spill most experts and fall to ~20–50. Those are
estimates from the measured traffic split (§2), not measurements: nothing on this fork has executed on
a dGPU. The checkpoint crosses PCIe once at load. A smaller checkpoint would change the arithmetic,
and no GPU here has been tested with one.

† Van Gogh: bandwidth term only; sustained clocks sit under the 1.6 GHz boost.
‡ 610M: ALU-bound (see the derivation) — the 25.5 tok/s bandwidth term is unreachable, and `pp` is
optimistic too since per-layer submission overhead matters at 2 CUs.

Expect ±25 % on `pp`, ±30 % on `tg`. Cross-check: the model predicts ≈640 tok/s of Wave32 prefill at
780M clocks, and upstream measures 1,005–1,205 tok/s with WMMA.

### 3. When the checkpoint does not fit

There is **no expert cache and no CPU compute path**. `qwen4_upload_weights` splits once at load:
always-read tensors (attention/GDN/HC/shared/router/head) claim device-local 1 GiB arenas first,
routed `moe.experts.*` cores after. `Gpu::alloc()` falls back to `HOST_VISIBLE`, so overflow stays
resident and the shaders read it in place through buffer device addresses — all 256 experts per layer
remain addressable, with no LRU, hot-set tracking, prefetch or promotion. On an **APU** that memory is
the same DRAM, so overflow costs little; on a **dGPU** it is system RAM behind PCIe, which is why the
verdict above is "unverified". The PLE **engram** (SSD → CPU ring cache → per-token GPU region)
is the only streamer, and it streams an embedding table, not weights.

### 4. Choosing the device and validating a new part

```sh
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/radeon_icd.json   # RADV, not llvmpipe
MESA_VK_DEVICE_SELECT=list vulkaninfo                             # PCI ids, if you have >1 GPU
MESA_VK_DEVICE_SELECT=1002:1681 vulkaninfo --summary              # then pin the one you want
```

The engine has no device-index flag: it takes the first integrated-or-discrete Vulkan device, so on
a laptop with an APU plus a dGPU you must pin the device with `MESA_VK_DEVICE_SELECT`.
`ENGINE_GPU_QUEUE=gfx` switches the engine off the async-compute queue if a part exposes one.

First run on a new `gfx103x` part, in this order:

1. The startup line must read `cooperative matrix 0` and `int8 dot accelerated 1`, e.g.
   `vk: AMD Radeon 680M (RADV REMBRANDT), device-local 8.00 GiB …, int8 dot accelerated 1,
   cooperative matrix 0, sparse 1, push 256, …`.
2. `SHIFTER_DUMP_STATS=1 ./build/engine …` — every pipeline must report `sg=32`, `Scratch = 0` and
   no SGPR/VGPR spills beyond the two flagged FlashAttention kernels.
3. `--check-decode` / `--check-verify` for numerics before any throughput claim.
4. Only then benchmark, with the protocol in
   [`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md) §6 (warmup + 3 reps,
   unique nonce, `rings = 0`, `MODE2 = 0`) and report it as a new data point — the estimates above
   are exactly what a real measurement should replace.

## Radeon 780M / RDNA3 users

This fork's `master` contains **both** paths. The RDNA2 port itself did not modify the RDNA3
path: it made 0 `Makefile` edits, and on current `master` 15 of the 19 WMMA shaders present at
`27a9eda` are still byte-identical — the 4 that differ were changed by upstream #19 (Q8 KV
cache), a feature guarded off on RDNA2. Static audit only; no 780M silicon was available here.
Upstream remains the tested 780M target — read
[`README.upstream-780m.md`](README.upstream-780m.md),
[`ARCHITECTURE.md`](ARCHITECTURE.md), and [`PERFORMANCE.md`](PERFORMANCE.md). 780M maintainers
can exercise the RDNA2 fallbacks on real hardware with `ENGINE_NO_WMMA=1`.

## Documentation

- **[`docs/shifter-680m-user-guide.md`](docs/shifter-680m-user-guide.md)** — hardware-agnostic
  680M/RDNA2 build, install, serving, memory budget, and troubleshooting guide.
- **[`docs/shifter-680m-architecture.md`](docs/shifter-680m-architecture.md)** — exactly what
  this fork adds versus upstream, the capability gate, VRAM-first allocation, correctness
  gates, and the RDNA3 invariance guarantee.
- **[`docs/shifter-680m-performance.md`](docs/shifter-680m-performance.md)** — measured 680M
  results, test conditions, bandwidth analysis, and reproduction commands.
- **[`results/2026-12-13-binary-star-pi/`](results/2026-12-13-binary-star-pi/)** — the same
  byte-exact three.js coding task run end-to-end through Pi 1.8.0 against this fork and
  against `llama.cpp` on the same box: both unmodified HTML outputs, screenshots, per-call
  telemetry, and [`analysis.md`](results/2026-12-13-binary-star-pi/analysis.md) with the
  verdict and caveats (deployed-stack comparison, not a same-weights engine A/B).
- **[`SERVING.md`](SERVING.md)** — full `serve.py` / `build/engine` CLI reference, SSE
  extensions, tool calling, and OpenCode configuration.
- **[`BRANCHES.md`](BRANCHES.md)** — every branch in this fork and upstream, which PR each
  one feeds, and the upstream PRs that touch the same files.
- **[`docs/qwen4.md`](docs/qwen4.md)**, [`docs/inkling2.md`](docs/inkling2.md),
  [`docs/qwen36.md`](docs/qwen36.md) — upstream per-model technical details (780M-oriented;
  680M status for Qwen4, Inkling-2-Mini and Ling-3.0-tiny is in the user guide §2).
- **Upstream 780M docs:** [`README.upstream-780m.md`](README.upstream-780m.md),
  [`ARCHITECTURE.md`](ARCHITECTURE.md), [`PERFORMANCE.md`](PERFORMANCE.md),
  [`INT4.md`](INT4.md).

## Acknowledgments & License

- **busterwood** for [`shifter-780m`](https://github.com/busterwood/shifter-780m), the upstream
  pure-Vulkan engine this fork is based on.
- **Yufeng Huang** ([`@yufenghuang`](https://github.com/yufenghuang) / [`hif1000`](https://huggingface.co/hif1000))
  for [Shifter](https://github.com/yufenghuang/shifter), the SQ4/SHI native-integer
  quantization format ([arXiv:2611.33080](https://arxiv.org/abs/2611.33080)), and
  [`hif1000/Qwen3.6-35B-A3B-SQ4-GGUF`](https://huggingface.co/hif1000/Qwen3.6-35B-A3B-SQ4-GGUF).
- **turboderp** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) for EXL3
  trellis quantization and [`turboderp/Qwen4-35B-A3B-exl3`](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3).
- **Qwen Team** for [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B).
- **Unsloth** for the Qwen4 engram & `mmproj-F16.gguf` companion weights in
  [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
- **Ashley Hart** ([`ashhart/TensorFold`](https://github.com/ashhart/TensorFold)) for RDNA3
  transposed register-softmax FlashAttention and Vulkan sparse virtual paged KV inspiration.

Apache License 2.0 — see [`LICENSE`](LICENSE). Third-party `third_party/nlohmann/json.hpp` is
MIT-licensed.
