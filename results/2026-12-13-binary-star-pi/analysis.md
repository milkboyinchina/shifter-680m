# Analysis — Pi binary-star A/B (shifter-680m vs llama.cpp)

Detailed analysis for the demo in this folder. The short version is in `README.md`;
the raw per-run data is in `shifter/telemetry.json` and `llamacpp/telemetry.json`.

## Scope

- Same byte-exact binary-star three.js prompt, run through Pi 1.8.0 with the same
  system prompt/tools, `--thinking high`, no MCP/extensions/skills/context files.
- Both engines' first turns were genuinely cold (`cacheRead = 0`).
- Normalized sampling: `temperature 0.6 / top_p 0.95 / top_k 20`.
- This is a **deployed-stack** comparison: shifter EXL3 3.17bpw + IQ4_NL engram vs
  llama.cpp IQ3_XXS + Q8_0 ngram. It is not a pure engine A/B at identical weights.

## Result table

| metric | shifter-680m | llama.cpp daslab |
|---|---:|---:|
| wall | **556.9 s (9m17s)** | 974.7 s (16m15s) |
| turns | 5 | 8 |
| first prompt / prefill | **2,173 tok / 5.65 s** | 2,176 tok / 14.035 s |
| cold prefill `pp` | **384.6 tok/s** | 155.0 tok/s |
| decode `tg` | **27.31 tok/s** | 17.81 tok/s |
| visible output | 14,941 | 16,734 |
| reasoning | 5,193 | 0 |
| first-turn `cacheRead` | **0** | **0** |
| peak GTT / VRAM | 9,822 / 8,026 MB | 8,905 / 8,183 MB |
| HTML | 21,315 B | 22,246 B |
| energy drift | +0.0023 % | 0.0000 % |

Ratios: shifter **2.48× pp**, **1.53× tg**, **1.75× wall**.

## Shifter server timings

| call | prompt | prefilled | prefill s | cache | pp | out | decode s | tg |
|---:|---:|---:|---:|---|---:|---:|---:|---:|
| 1 | 2,173 | 2,173 | 5.65 | `miss` | **384.6** | 4,868 | 220.34 | 22.1 |
| 2 | 7,056 | 15 | 0.58 | live | 25.9 | 7,966 | 253.52 | 31.4 |
| 3 | 15,077 | 55 | 0.75 | live | 73.3 | 1,270 | 38.96 | 32.6 |
| 4 | 16,408 | 61 | 0.74 | live | 82.4 | 202 | 7.36 | 27.5 |
| 5 | 16,625 | 15 | 0.49 | live | 30.6 | 635 | 26.85 | 23.6 |
| **total** | | | | | | **14,941** | **547.03** | **27.31** |

## llama.cpp server timings

| call | prompt | prompt eval ms | pp | out | eval ms | tg | acceptance |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2,176 | 14,035.06 | **155.0** | 2,770 | 172,049.81 | 16.10 | 0.823 |
| 2 | 14 | 656.60 | 21.3 | 7,450 | 399,477.15 | 18.65 | 0.965 |
| 3 | 57 | 1,079.82 | 52.8 | 1,245 | 67,924.70 | 18.33 | 0.968 |
| 4 | 204 | 2,391.72 | 85.3 | 1,193 | 63,661.76 | 18.74 | 0.995 |
| 5 | 391 | 3,539.07 | 110.5 | 1,959 | 116,488.88 | 16.82 | 0.912 |
| 6 | 251 | 2,558.58 | 98.1 | 1,441 | 79,187.80 | 18.20 | 0.978 |
| 7 | 63 | 1,142.22 | 55.2 | 265 | 15,627.86 | 16.96 | 0.915 |
| 8 | 431 | 4,390.04 | 98.2 | 411 | 25,148.29 | 16.34 | 0.854 |
| **total** | | | | **16,734** | **939,566.25** | **17.81** | — |

## HTML quality

| check | shifter | llama.cpp |
|---|---|---|
| canvas / three.js | yes | yes |
| animation / playable | yes | yes |
| bodies | 202 → 204 | HUD “2 massive + 200 disk” (202) |
| SPACE pause | pass | stock eval `false`; manual check **PAUSED / running** |
| `+` / `-` speed | pass | stock eval `false`; manual check **1.50× / 1.00×** |
| plain drag comet | no (OrbitControls) | no (OrbitControls) |
| shift-drag comet | pass (+1 body) | comet visible in `screenshot-after-comet.png`; HUD does not count comets |
| energy drift | +0.0023 % (`small_drift=true`) | 0.0000 % (`small_drift=true`) |
| console / page / request errors | 1 favicon 404 / 0 / 0 | 1 favicon 404 / 0 / 0 |
| HTML size / lines | 21,315 B / 556 | 22,246 B / 591 |

**Evaluator caveat:** the llama.cpp HUD updates every 0.2 s and reports
“2 massive + 200 disk”; the stock evaluator’s 500 ms Space read and body-count regex
therefore produce false negatives for `bodies_ok`, `space_changes_hud` and
`shift_drag_spawned`. `llamacpp/manual-control-check.txt` focuses the canvas before
each key press and confirms pause/resume and speed changes; the screenshot shows the
comet. The raw `eval.json` is kept unchanged for transparency.

Both files implement the required core: exact pinned import map, only three.js imports,
`InstancedMesh` for 200 disk bodies, `DT = 1/120` with accumulator and frame clamp,
velocity-Verlet, softening, escape/respawn guards, DPR cap 2, resize handling,
ACESFilmic + sRGB + bloom + fog + starfield, and recycled trail arrays. Neither uses a
physics library. Both reserve plain drag for orbit and launch comets with shift/right
drag, which is a shared deviation from the literal prompt.

## Confounds

- **Quantization differs**: EXL3 3.17bpw + IQ4_NL vs IQ3_XXS + Q8_0.
- llama.cpp took 8 turns and produced 12 % more visible output than shifter’s 5 turns.
- Sampling normalized to 0.6/0.95/20; llama.cpp’s deployed default is 1.0.
- MTP/speculative settings differ (`--spec-k 4` vs draft-MTP depth 1); each is the
  engine’s recommended serving config.
- One generation per engine for HTML quality; FPS is headless SwiftShader (~5 fps).

## Verdict

On this deployed stack shifter-680m is **2.48× faster at prefill, 1.53× faster at
decode, and 1.75× faster wall** with comparable working HTML and very low energy drift.
The result supports shifter as the faster serving stack for this workload, but it is
**not** a pure engine A/B: quantizations differ, llama.cpp produced more output over
more turns, and the sample is one generation per engine. A same-quantization,
multi-rep run is still needed before claiming an engine-level win. Neither HTML is
clearly better visually.

## Artifacts

- `prompt.txt`, `prompt.sha256`
- `shifter/response.html`, `shifter/telemetry.json`, `shifter/eval.json`,
  `shifter/screenshot-*.png`
- `llamacpp/response.html`, `llamacpp/telemetry.json`, `llamacpp/eval.json`,
  `llamacpp/manual-control-check.txt`, `llamacpp/screenshot-*.png`
