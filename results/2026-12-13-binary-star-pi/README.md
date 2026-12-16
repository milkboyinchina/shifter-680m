# Binary-star HTML task — Pi agent harness on shifter-680m vs llama.cpp

**Date:** 2026-12-13
**Engine under test:** `shifter-680m` (RDNA2 680M, pure Vulkan)
**Comparison:** `llama.cpp` on the same K16
**Harness:** Pi 1.8.0, same system prompt/tools and the same byte-exact prompt

This directory is a small, self-contained demo: the two HTML files are the actual
unmodified output of the same coding-agent task run against both runtimes, plus the
telemetry and screenshots used to judge them. Raw harness logs stay out of this public
tree; the full archive lives in the tuning workspace.

## Result

| metric | shifter-680m | llama.cpp `daslab` |
|---|---:|---:|
| model | Qwen4-35B-A3B EXL3 3.17bpw + IQ4_NL engram | Qwen4-35B-A3B IQ3_XXS + ngram Q8_0 |
| wall time | **556.9 s** | 974.7 s |
| first prompt / cold prefill | **2,173 tok / 5.65 s** | 2,176 tok / 14.035 s |
| cold prefill `pp` | **384.6 tok/s** | 155.0 tok/s |
| decode `tg` | **27.31 tok/s** | 17.81 tok/s |
| visible output | 14,941 tok | 16,734 tok |
| reasoning | 5,193 tok | 0 tok |
| HTML | **21,315 B** | 22,246 B |
| HUD energy drift | +0.0023 % | 0.0000 % |
| peak GTT / VRAM | 9,822 / 8,026 MB | 8,905 / 8,183 MB |

On this deployed stack shifter-680m measured **2.48× faster prefill, 1.53× faster
decode, and 1.75× faster wall time**.

## What this is, and what it is not

- It is a **real agent-harness** run: Pi 1.8.0 with its normal coding tools, not a
  synthetic HTTP client. Both engines received the same prompt bytes and the same
  system prompt/tools.
- It is a **deployed-stack** comparison: EXL3 3.17bpw + IQ4_NL engram vs IQ3_XXS +
  Q8_0 ngram. It is **not** a pure engine A/B at identical weights, and it does not
  claim that the Vulkan engine would beat llama.cpp at the same quantization.
- It is **one generation per engine** (n=1) for HTML quality. Throughput comes from
  the per-call server timings (`telemetry.json`), not from a dedicated 3-rep sweep.

## Method

### Hardware / software

- GMKtec K16: Ryzen 7 7735HS, Radeon 680M (RDNA2, `gfx1035`), 32 GB shared LPDDR5.
- Mesa RADV 26.0.8, Vulkan 1.4.335.
- shifter-680m engine: `680m-prefill-perf @ d79e268`, `cooperative matrix 0`.
- llama.cpp build 12970, `1.1.0-dev` (`2d4f84836`).
- CPU governor `powersave`, stock UMA split; no platform tuning.

### Prompt

`prompt.txt` is the canonical task prompt (10,569 B). Each run used a byte-identical
copy except for the final output-location token:

- shifter copy: 10,595 B
- llama.cpp copy: 10,599 B

The telemetry records the exact run-copy MD5 and the delivered user-message MD5; both
matched. The prompt was passed as a single argument so no trailing padding was trimmed.

### Fresh load / no cache advantage

- shifter: the persisted prompt-cache files (the shifter KV-cache directory) were moved
  aside before the run and restored afterward. First turn: **2,173 fresh tokens,
  `cacheRead = 0`**, server line marked `miss`.
- llama.cpp: the router was restarted **after** the Pi provider smoke test, then the
  model was preloaded with a 24-token request. First turn: **2,176 fresh tokens,
  `cacheRead = 0`**.

A first llama.cpp attempt that reused a 1,392-token system-prompt prefix was discarded;
it is not part of this directory.

### Harness and sampling

- Pi 1.8.0, `--print --mode json --thinking high`.
- `--no-mcp --no-extensions --no-skills --no-context-files`, so both engines saw the
  same built-in system prompt and tools.
- Normalized sampling: `temperature 0.6`, `top_p 0.95`, `top_k 20`.
- Deployed defaults for context only: shifter temp 0.6; llama.cpp profile temp 1.0
  (not used here).
- shifter flags: `--capacity 131072 --spec-k 4 --mtp-vocab 65536`.
- llama.cpp profile: ctx 131072, batch/ubatch 512/512, KV `q8_0`,
  `spec-draft-mtp` depth 1, `draft-p-min 0.5`, `--models-max 1`.

## Quality

Both files render a full-window three.js scene with a binary star, a 200-body
`InstancedMesh` disk, bloom, starfield, HUD, pause/speed controls and a comet.
Both use a fixed `dt = 1/120` velocity-Verlet integrator with an accumulator, force
softening, escape/respawn guards, recycled trail arrays, `devicePixelRatio` capped at 2,
and resize handling. Neither uses a physics library. The exact pinned import map is
present in both.

Two shared deviations from the literal prompt:

- Plain drag is reserved for `OrbitControls`; comet launch is **shift-drag** (llama.cpp
  also supports right-drag). The prompt says “click-drag on empty space”.
- The shifter file is 556 lines; the llama.cpp file is 591 lines and writes more
  explanatory HUD text.

### Evaluator note

The stock headless evaluator passes the shifter file directly. The llama.cpp file’s HUD
says **“2 massive + 200 disk”**, updates every 0.2 s, and does not count comets in its
body total. At 5 FPS under SwiftShader that produces false negatives for
`bodies_ok`, `space_changes_hud` and `shift_drag_spawned` in `eval.json`.

`llamacpp/manual-control-check.txt` is a separate Playwright check that focuses the
canvas before each key press:

- SPACE → `PAUSED`
- SPACE again → `running`
- `+` → `1.50x`
- `-` → `1.00x`

`screenshot-after-comet.png` shows the comet that the shift-drag spawned. The raw eval
JSON is kept for transparency; the manual check is the control result.

### Beauty

Subjective, from the screenshots: shifter is cleaner and more restrained (smaller
particles, compact HUD, darker sky); llama.cpp is brighter and denser with a larger
halo. Both are coherent and attractive. Neither is a clear win.

## Confounds

- **Quantization differs** (EXL3 3.17bpw + IQ4_NL vs IQ3_XXS + Q8_0). This is a
  deployed-stack result.
- llama.cpp took 8 turns and produced 12 % more visible output than shifter’s 5 turns;
  some quality difference may come from turn count, not the engine.
- Sampling was normalized to 0.6/0.95/20; llama.cpp’s deployed default is 1.0.
- MTP/speculative settings differ by engine (`--spec-k 4` vs draft-MTP depth 1); both
  are each engine’s recommended serving configuration.
- One generation per engine for HTML quality.
- FPS in `eval.json` is headless SwiftShader (~5 fps) and is not a real-GPU framerate.

## Verdict

On this deployed stack shifter-680m is **2.48× faster at prefill, 1.53× faster at
decode, and 1.75× faster wall** than llama.cpp for the same byte-exact task, with
comparable working HTML and very low energy drift. The result supports shifter as the
faster serving stack for this workload, but it is **not** a pure engine A/B:
quantizations differ, llama.cpp produced more output over more turns, and this is one
generation per engine. A same-quantization, multi-rep run is still needed before
claiming an engine-level win. Neither HTML is clearly better visually.

Full per-call tables, evaluator caveat and confounds: [`analysis.md`](analysis.md).

## Reproduce (shape)

1. Start shifter-680m with the flags above and no persisted prompt cache; verify
   `/v1/models`.
2. Point Pi at an OpenAI-compatible provider for shifter, run `prompt.txt` with
   `--thinking high`, the sampling above, and the same no-MCP/no-skills flags.
3. Stop shifter. Start llama.cpp with the `daslab-qwen4-35b-mtp` profile, preload it,
   restart the router after any provider smoke test, and run the same prompt.
4. Run the headless evaluator on both `response.html` files and keep the raw JSON.
5. For the llama.cpp HUD, use `manual-control-check.txt` rather than the stock
   body-count/comet checks.

Concrete service commands and model paths are intentionally omitted from this public
demo. The tuning workspace has the full, reproducible run archive.

## Artifacts

```
README.md, analysis.md
prompt.txt, prompt.sha256
shifter/response.html
shifter/screenshot-initial.png
shifter/screenshot-anim-1.png
shifter/screenshot-after-comet.png
shifter/telemetry.json
shifter/eval.json
llamacpp/response.html
llamacpp/screenshot-initial.png
llamacpp/screenshot-anim-1.png
llamacpp/screenshot-after-comet.png
llamacpp/telemetry.json
llamacpp/eval.json
llamacpp/manual-control-check.txt
```

**License / provenance:** the two HTML files are unmodified model output, not
maintained source code. They import three.js 0.160.0 from jsDelivr at runtime. No model
weights, API keys, session logs or host addresses are included.
