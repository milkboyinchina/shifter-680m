# `shifter-680m` Architecture — RDNA2 Additions on Top of the RDNA3 Engine

This document describes **what this fork (`milkboyinchina/shifter-680m`) adds** to
[`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m) so the engine runs on
AMD **RDNA2** GPUs that lack `VK_KHR_cooperative_matrix` (the reference target is the **Radeon
680M**, `gfx1035`, 12 CUs, in a 32 GB LPDDR5 mini PC with an 8 GB UMA carve).

Upstream's original engine documentation is preserved unchanged:

- [`../ARCHITECTURE.md`](../ARCHITECTURE.md) — shared RDNA3/WMMA engine architecture (780M).
- [`../PERFORMANCE.md`](../PERFORMANCE.md) — upstream 780M/Ryzen 7 8745HS results.
- [`../README.upstream-780m.md`](../README.upstream-780m.md) — upstream 780M README.

Everything in those files remains the ground truth for the **RDNA3 path**. This page is the
680M/RDNA2 companion.

---

## 1. The capability gate

RDNA2 APUs and GPUs expose no cooperative-matrix (`VK_KHR_cooperative_matrix`) extension, so every
upstream WMMA shader — 256-thread `128×128` INT8 / SQ4/5/6 / EXL3 GEMMs, transposed WMMA
FlashAttention, WMMA GDN block inversion, WMMA ViT attention — cannot be created on `gfx103x`.
RADV/ACO rejects the WMMA SPIR-V for those targets at pipeline creation.

The fork therefore makes `hasCoop = gpu_.info().cooperativeMatrix` the single switch:

| `cooperativeMatrix` | Path | Pipelines used |
|---|---|---|
| `true` (Radeon 780M / RDNA3) | upstream | WMMA shaders, unchanged |
| `false` (Radeon 680M / RDNA2) | this fork | `*_rdna2.comp` Wave32 fallbacks |

`ENGINE_NO_WMMA=1` (`src/vk.cpp`) forcibly reports `cooperativeMatrix = false` on hardware that
*does* expose the extension, so 780M maintainers can exercise the RDNA2 fallbacks without a
680M. It is **default unset** and has no effect on normal runs.

The gate is a **capability, not a device**: no source file or shader tests for `gfx1035`,
Rembrandt, a PCI id, or "680M". Mesa RADV exposes `VK_KHR_cooperative_matrix` only on GFX11+
(`radv_cooperative_matrix_enabled()`), so every RDNA1/RDNA2 part (`gfx101x`/`gfx103x`) reaches the
`false` branch — not just the 680M. The other gates are `minSubgroupSize = 32` with `COMPUTE` in
`requiredSubgroupSizeStages` (RADV: GFX10+; gfx9/Vega is 64-only and cannot run this code),
`bufferDeviceAddress`/`shaderInt64`, `shaderFloat16`/`shaderInt8`, and accelerated 4×8 `dp4a`,
all of which `gfx103x` advertises. What is *not* portable is the memory budget: the Qwen4
checkpoint wants ~20 GB of GPU-visible memory (Inkling-2-Mini and Ling-3.0-tiny need much less;
see §6). Compatibility on other parts is therefore an
**audit, not a test result** — see the README's
[Other RDNA2 GPUs and APUs](../README.md#other-rdna2-gpus-and-apus) section for the
per-part estimate table and the validation order.

> Do **not** build with `make WITH_HSA=1` on RDNA2: the optional HIP/HSA add-in path hardcodes
> `gfx1103` (RDNA3) and is not part of this fork's RDNA2 support.

---

## 2. Fork-modified and fork-added files

List from the original port (diff against upstream `master @ 27a9eda`, as merged in PR #29).
Later model-expansion work added more `*_rdna2.comp` shaders (Ling, Inkling EXL3), so this is
not the complete current tree:

| File | Status | Role in the RDNA2 path |
|---|---|---|
| `src/shaders/gemm_i8_rdna2.comp` | **new** | Wave32 dense INT8 GEMM (`dp4a`/FMA tiles) used for attention/GDN input projections when `!hasCoop`. |
| `src/shaders/exl3_gemm_rdna2.comp` | **new** | Wave32 on-the-fly EXL3 `mul1` trellis GEMM for routed experts (prefill/decode). |
| `src/shaders/gemm_bf16_rdna2.comp` | **new** | Wave32 BF16 projection GEMM (replaces the WMMA BF16 path). |
| `src/shaders/qwen4_hc_up_mix_gemm_rdna2.comp` | **new** | Wave32 fused HC up-mix GEMM. |
| `src/shaders/attn_fa_rdna2.comp` | **new** | Dense prefill FlashAttention: Wave32 FP32-FMA, `BM=16` queries × `G=8` GQA heads, `BN=64` keys, `D=256`, `S^T = K Q^T` tiling with online softmax. Interface-compatible with `attn_fa.comp` (80 B `FaPush`, `OUT_FP16`/`SPLIT`), so `attn_fa_merge.comp` and `bench_fa` work unmodified. |
| `src/shaders/qwen4_qsa_fa_rdna2.comp` | **new** | Grouped masked **sparse QSA** prefill FlashAttention: 16-pool (64-key) blocks, double-buffered pool ids/masks, exact per-pool 16-bit query mask, exact ≤19-key tail pass. Consumes `qwen4_qsa_union.comp` output directly. |
| `src/shaders/vit_gemm_f16_rdna2.comp` | **new** | ViT vision encoder GEMM (F16) for `--mmproj`. |
| `src/shaders/vit_attn_rdna2.comp` | **new** | ViT vision attention for `--mmproj`. |
| `src/shaders/attn_merge.comp` | modified | Adds `layout(constant_id = 0) const uint OUT_FP16 = 0` so it can merge RDNA2 FP16 partials. **Never overridden**, so the RDNA3 F32 store is unchanged. |
| `src/qwen4.cpp` | modified | `!hasCoop` pipeline selection (`gemm_i8_rdna2`, `exl3_gemm_rdna2`, `gemm_bf16_rdna2`, `qwen4_hc_up_mix_gemm_rdna2`, `attn_fa_rdna2`, `qwen4_qsa_fa_rdna2`, `vit_*_rdna2`), the VRAM-first allocation order (§3), and the RDNA2 grouped sparse-QSA prefill dispatch. |
| `src/model.cpp`, `src/prefill.cpp`, `src/inkling.cpp`, `src/spec.cpp`, `src/vision.cpp`, `src/dspark.cpp` | modified | Per-pipeline `hasCoop` gating; RDNA2 serial-prefill fallback for the non-Qwen4 paths; verify/decode branch selection; ViT pipeline choice; `--draft` (DSpark) is refused on `!hasCoop` because its kernels are WMMA-only. |
| `src/vk.cpp`, `src/vk.hpp` | modified | `ENGINE_NO_WMMA` override; `dispatch()` / `dispatch_indirect()` throw on a null pipeline instead of silently binding `VK_NULL_HANDLE` (RDNA2 safety net, inert on RDNA3). |
| `bench/bench_gemm_vk.cpp` | modified | Bench harness acceptance of the RDNA2 GEMM variants. |
| `README.md`, `docs/shifter-680m-user-guide.md` | modified/added | Fork front door and generic 680M user guide (this docs set). |

Eight new shaders, one modified shader, eight modified engine C++ sources plus `vk.hpp`, and a
bench-harness change at the port commit. No `Makefile` change from the port (see §5). The full
port-era diff was 26 files: the 21 in the
table above (code, build/bench harness, and the port's own docs) plus 5 documentation-only files
added by the docs overhaul (`README.upstream-780m.md`, `docs/shifter-680m-architecture.md`,
`docs/shifter-680m-performance.md`, and the 2-line scope banners in `ARCHITECTURE.md` /
`PERFORMANCE.md`).

### Scope of the RDNA2 batched-prefill work

Batched (chunked) prefill on `!hasCoop` is implemented on the **Qwen4 path**
(`qwen4_prefill`), and on the EXL3 paths for **Inkling-2-Mini** (`inkling_prefill`)
and **Ling-3.0-tiny** (`ling_prefill`). The generic/Qwen3.6 prefill path keeps its
existing one-token-per-step fallback when cooperative matrix is unavailable.
SHI4/SQ4 checkpoints remain RDNA3-only; see
[`shifter-680m-user-guide.md`](shifter-680m-user-guide.md) §2.

---

## 3. VRAM-first allocation (the `MODE2` / 2 s-timeout fix)

On a 32 GB APU with an 8 GB UMA carve, VRAM (`mem_info_vram_used`) is the binding constraint,
and the Linux `amdgpu` driver defaults to a **2,000 ms** ring timeout. The earlier RDNA2 code
uploaded weights before committing the sparse KV/QSA slabs; on 3.5K `sk3` prefill the submission
budget was exceeded (bracketed at 2.12–4.74 s per submit), tripping a ring timeout and, on some
boots, a `MODE2 reset` that persisted until reboot.

`qwen4.cpp` now order-allocates on `!hasCoop` only:

1. `ensure_kv(min(capacity, 4096))` — pre-commit the initial sparse KV/QSA slabs while VRAM is
   still free,
2. then `qwen4_upload_weights()` — hot tensors first,
3. then the optional ViT `mmproj` arena,

and splits the prefill submit (`submit_wait()` + re-begin) before the MTP KV step when a chunk
exceeds 2,048 tokens, as tail-submission insurance.

The result keeps `batch_` / `kv_` / `state_` resident instead of evicting KV under pressure.
The effect is visible in the peak-VRAM numbers: Phase 4 prefill peaks at ~7,968 MiB of the
8,192 MiB carve, versus ~8,131 MiB (under the wall) for the pre-fix build.

Operational consequence: a `MODE2` reset does not only lose the run. It can leave GTT running
**~7× slower** (e.g. 5.6 vs 38.8 GB/s copy) until the machine is fully rebooted. Treat that
symptom as a boot-state problem, not a code regression — see the user guide's troubleshooting
section.

- `ENGINE_SERIAL_PREFILL=1` remains available to force one-token-per-step prefill (pre-existing
  debug switch; now also honoured inside `qwen4_prefill`).
- `serve.py` exposes `--chunk` (default `4096`; Inkling-2-Mini needs `512`) but not
  `--layers-per-submit`; serve mode uses the engine defaults `chunk = 4096`, `layersPerSubmit = 2`,
  which is the configuration the 680M gates measured unless overridden.

---

## 4. Correctness gates on RDNA2

Measured on the 680M with Qwen4-35B-A3B EXL3 3.17bpw, 16K/32K-token natural-text prefixes:

| Check | Result |
|---|---|
| `--check-decode` (16K) | KL(prefill ‖ decode) `4.786e-07`, argmax `3775/3775` |
| `--check-decode` (32K) | KL `2.386e-05`, argmax `18/18` |
| `--check-verify` (16K) | maxKL `3.74e-04` (T=2), `1.98e-03` (T=3..5); 100 % argmax, rollback nextKL OK |
| `--check-verify` (32K) | maxKL `8.74e-07` (T=2..4), `2.56e-06` (T=5); 100 % argmax, rollback nextKL OK |
| Greedy MTP `K=0` ≡ `K=3` ≡ `K=4` | 256/256 identical at 1K and 3.5K; at a 64-token prompt `K=3` ≡ `K=4` but both diverge from `K=0` at output index 121 (verify-path FP numerics, `K`-independent) |

MTP on RDNA2 is therefore **numerically lossless in practice but not guaranteed bit-exact over
long horizons** on tie-prone prompts. The 16K `--check-verify` KL of `1.98e-03` is an outlier
(~8× the 3.5K figure) at one position, with 100 % argmax agreement; it is flagged, not hidden.

Pipeline health (`SHIFTER_DUMP_STATS=1`) on the RDNA2 builds: all pipelines at `sg=32`,
0 SGPR/VGPR spills for the compute and ViT shaders, `Scratch = 0`, ViT LDS 14.0 / 29.0 KiB
within the 32 KiB limit. The two long-context FlashAttention shaders report 1–2 cold VGPR
spills with 1,024 B scratch — deliberately accepted to protect the measured FP32-FMA
throughput (documented in §6).

---

## 5. RDNA3 invariance guarantee

The fork is **additive**: every RDNA2 code path is gated on `!hasCoop`, and the shared files
were edited so the `hasCoop == true` behaviour is identical to upstream `27a9eda`.

| Check | Result |
|---|---|
| `git diff 27a9eda..HEAD -- Makefile` | **0 lines** from the RDNA2 port itself; current `master` differs only through merged upstream PRs (13 lines), not from this fork's RDNA2 work |
| WMMA shaders (`#extension GL_KHR_cooperative_matrix` at `27a9eda`) | **19**: 15 byte-identical on current `master`; the other 4 changed only in upstream PR #19 (Q8 KV cache), which is guarded off on RDNA2 |
| New `*_rdna2.comp` declaring the cooperative-matrix extension | **0** |
| Removed lines without verbatim re-add (port commit) | 125 removed → 93 re-added verbatim under `hasCoop`/`!hasCoop`; 32 classified rewrites (all `&& cooperativeMatrix` refinements, `coopGdn` aliases, `const`-only changes, or default-off opt-ins) |

The invariance audit was done on the port branch. `master` has since absorbed
upstream's merged engine (PR #29 plus 14 other contributor PRs + the #33 docs
commit) and the model-expansion work; the fork-side RDNA2 branches remain
`!hasCoop`-gated. Upstream has since advanced to `61a7e16` (Python-serving/docs
only, 0 `src/`/shader changes). The post-merge re-audit lives in the tuning
workspace's `.agents/plans/archive/shifter-680m-upstream-merge-2026-12-16.md`.

Additive, **default-inert** surfaces (recorded so maintainers know the RDNA3 path is not
exposed to them):

1. `ENGINE_NO_WMMA=1` — default unset, forces the fallback path only when requested.
2. `attn_merge.comp` `OUT_FP16` constant — never overridden, so the F32 store is unchanged.
3. `ENGINE_SERIAL_PREFILL` — pre-existing, default unset.
4. Null-pipeline `throw` in `dispatch()` / `dispatch_indirect()` — RDNA2-only keys can reach
   it; inert on RDNA3.

Caveat, stated rather than assumed: **no RDNA3 silicon was available** to this fork for an
execution check. The invariance claim is a static audit (diff, byte identity, dispatch-site
inspection) plus the default-inert list above — not a 780M benchmark run.

---

## 6. Known limits on RDNA2

- **Wave32 FP32-FMA is not WMMA.** Dense prefill FlashAttention measures **2.20 TFLOPS**
  useful on the 680M; the RDNA3 WMMA equivalent in the upstream docs is 7.29–7.84 TFLOPS on a
  different chip. Do not carry 780M throughput expectations across.
- **Spills accepted:** `attn_fa_rdna2` and `qwen4_qsa_fa_rdna2` keep **1–2 cold VGPR spills**
  and `Scratch = 1,024 B`. Removing them cost more than the spill; `attn.core` still improved
  `1,631.9 → 618.6 ms` in Phase 4.
- **Vision at long context is unproven.** `--mmproj` was verified with prompts up to ~2,090
  tokens. A full 131K-token prompt *with* the 889 MB vision arena would very likely exceed the
  8,192 MiB carve; use `--capacity 32768`–`65536` for vision until measured.
- **Verified on the 680M (EXL3 only):** Qwen4-35B-A3B 3.17bpw + IQ4_NL engram (default; 131K,
  MTP, vision), Qwen4 4.17bpw (4K smoke), Inkling-2-Mini `sc_3.10bpw` (32K cap, plain decode)
  and Ling-3.0-tiny `mul1` 4.0bpw (131K, plain decode). SHI4/SQ4/SQ6 checkpoints and Qwen3.6 are
  untested there (their GEMMs are WMMA-only on RDNA2).
- **No HSA/HIP add-in.** RDNA2 uses the pure-Vulkan build only.
- **No expert cache and no CPU compute path.** What looks like "offloading" is static tiering at
  load: Tier-1 tensors claim device-local arenas first, cold routed `moe.experts.*` cores spill to
  `HOST_VISIBLE` memory, and the shaders read them in place through buffer device addresses. All
  256 experts per layer stay resident and addressable; there is no capacity-bounded cache, no LRU or
  hot-set tracking, no promotion on reuse, no prefetch, and no CPU-side GEMM. On an APU the spilled
  memory is the same DRAM; on a dGPU it is system RAM behind PCIe, paid on every token, which is why
  the README treats dGPUs as code-compatible but unverified (see its dGPU verdict). The only streamer
  in the engine is the PLE engram (SSD → CPU ring cache
  → small GPU region per token), which is I/O prefetch of an embedding table, not weights.
- Decode is DRAM-bandwidth-bound and shares the platform's LPDDR5 wire limit with every other
  client; see [`shifter-680m-performance.md`](shifter-680m-performance.md) §4.
