# Branches — `shifter-680m` and its upstream

**Last verified:** 2026-12-21 (`git fetch --all --prune`, local refs + `git ls-remote --heads origin`)
**Upstream:** [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
**Fork:** [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)

The fork is **not** a GitHub network fork (no `parent`), so PRs to upstream were
`isCrossRepository: true` from `milkboyinchina:shifter-680m`. Upstream PR numbers are shared
across the whole upstream repository, which is why the port PR was **#29**, not #2.

**2026-12-16 headline: the RDNA2 port is merged upstream.** PR #29 was merged by
`@busterwood` as `f40b67d`, in the same batch as **14 other contributor PRs** (plus the #33 docs
commit `33bc2bd`). The fork has since merged the upstream engine plus its model-expansion work
(Inkling-2-Mini, Ling-3.0-tiny, Ling DFlash/perf) into its own `master`, published at
**`e9266fd`** (2026-12-21, which also merges upstream `61a7e16` and the `shifter_serve/` package
split). Upstream `master` is at **`61a7e16`** (32 commits, Python-serving/docs only; 0
`src/`/shader changes), now an ancestor of fork `master`. `master @ e9266fd` passed host + K16
smoke checks on 2026-12-21 and is **deployed on the K16** (engine build md5
`f58351e71b1c751b1865d2908477def0`, 128 SPIR-V). See §3 for the current relationship.

---

## 1. Upstream repo

| | |
|---|---|
| Repo | `busterwood/shifter-780m` |
| Branches | `master` only |
| `master` tip | **`61a7e16`** (upstream has advanced 32 commits since the fork last merged it at `33bc2bd`) |
| Fork base | `27a9eda` (the commit the fork's RDNA2 branch was cut from, 2026-12-09) |
| Merge commit for our port | **`f40b67d`** — `Merge pull request #29 from milkboyinchina/680m-upstream-pr` (2026-12-16 11:29:57 UTC) |
| Local remote configured? | **yes** — `upstream` (fetch only; push URL is `no_push`) |
| Fetch refspecs | `+refs/heads/*:refs/remotes/upstream/*` and `+refs/pull/*/head:refs/remotes/upstream/pr/*` |

Set up with:

```bash
git remote add upstream https://github.com/busterwood/shifter-780m.git
git config --add remote.upstream.fetch '+refs/pull/*/head:refs/remotes/upstream/pr/*'
git remote set-url --push upstream no_push    # structurally cannot push upstream
git fetch upstream --prune
```

`upstream/pr/N` is then a plain local ref for any PR, which is what the watch and test
scripts below use.

### Upstream PRs from this fork

| PR | State | Head branch | Base | Size | Note |
|---|---|---|---|---:|---|
| [#29](https://github.com/busterwood/shifter-780m/pull/29) | **MERGED** 2026-12-16 11:29 UTC | `milkboyinchina:680m-upstream-pr` @ `95f62bc` | `master` | 9 commits, 19 files, +2400/−128 | The whole RDNA2 port. Code only — no fork docs. Merge commit `f40b67d`; `95f62bc` is an ancestor of `upstream/master`. |
| [#11](https://github.com/busterwood/shifter-780m/pull/11) | **CLOSED** 2026-12-13 | `milkboyinchina:680m-support` @ `2a1fdbe` | `master` | 3 commits, 8 files, +209/−86 | Superseded by #29; its 3 commits are contained verbatim in the merged branch. |

Upstream added a maintainer docs commit on top (`38e1a7a docs: document RDNA2 / Radeon 680M
support and credit @milkboyinchina (#29)`, +5/−2 in `README.md` and `SERVING.md`). The fork's
own 680M front door (`README.md` rewrite, `README.upstream-780m.md`, `docs/shifter-680m-*.md`)
remains fork-only on purpose.

### The 2026-12-16 merge batch (was: conflict watch)

The 2026-12-15 conflict table is now history. **All 14 other contributor PRs plus #29 merged in
one maintainer batch (git merge commits 11:03:52–11:26:03 UTC)**, so there is nothing left to
adopt one at a time:

| PR | State | PR | State |
|---|---|---|---|
| #10 `fix-sparse-gtt-fallback` | **MERGED** | #25 `fix/vit-submit-split` | **MERGED** |
| #12 `perf-gemv-i8-ilp` | **MERGED** | #26 `mtp-vocab-file` | **MERGED** |
| #13 `perf-dense-sq-decode` | **MERGED** | #27 `fix/abort-cache-preemption` | **MERGED** |
| #17 `fix/gpu-worker-recovery` | **MERGED** | #28 `feat/qwen4-reasoning-budget` | **MERGED** |
| #19 `perf-kv-q8` | **MERGED** | #29 `680m-upstream-pr` (ours) | **MERGED** |
| #20 `fix-tool-string-args` | **MERGED** | #30 `fix/qwen4-qsa-topk` | **MERGED** |
| #22 `perf-mtp-verify` | **MERGED** | #31 `perf/exl3-load-speed` | **MERGED** |
| #23 `serve-sessions` | **MERGED** | #32 `vision-layer-submissions` | **CLOSED** unmerged |
| #35 `fix/pin-tokenizers-lt-1` (uv) | **MERGED** `877746f` (2026-12-17) | | |

**After the batch:** upstream advanced 32 commits to **`61a7e16`** (2026-12-20):
#35 (uv) `877746f`, #36 (`serve.py` → `shifter_serve/` package) `1ec41e0`, #37/#38 tokenizer/docs,
#40 `max_tokens` `e2f56d2`, #41 `94c6db4`, #42 `20561e2`/`61a7e16`. **No `src/` or shader
changes** in that range; conflicts with local `master` are only `README.md` and `serve.py`
(`P1-T6` assessment: `results/20261220-p1t6-upstream-drift-assessment.md`). Deferred by
`D5 = (a)` to a separate follow-up plan; resolved by merging into `master` at **`e9266fd`**
(host + K16 smoke PASS 2026-12-21; deployed on K16; plan archived at
`.agents/plans/archive/shifter-680m-upstream-61a7e16-merge-2026-12-20.md`).

What this means for the 680M:

- **#19 Q8 KV** merged but is **guarded off on RDNA2** — `ENGINE_KV_Q8=1` on
  `!cooperativeMatrix` warns and falls back to FP16, so the 272 B vs 512 B FA-row hazard is
  closed by refusing the feature. An RDNA2 Q8 row port is a separate future task.
- **#13 dense SQ** merged **unconditionally**: a 32 MiB `dqexp` region plus a one-time
  `gpu_.fill_zero(batch_)` at load, not `hasCoop`-gated. On the 680M that comes out of the
  ~205 MiB VRAM headroom at 128K.
- **#25 ViT split** merged and composes with our `!hasCoop` per-layer split
  (`layersPerSubmit_` / `ENGINE_VIT_LAYERS_PER_SUBMIT`).
- **#10 GTT fallback** now logs `device-local heap full, slab of N MiB bound from host-visible
  (GTT) memory` — treat that line as a failed memory gate, not a warning to ignore.
- **#12 / #22 / #30** touch shared decode/verify/prefill shaders, so the merged tree needs a
  rebuild and the full numeric gates (`--check-decode`, `--check-verify`, `--ppl`).

Full per-PR verdicts (written pre-merge): `.agents/prs/upstream-overlap-review-2026-12-14.md`
(original) and `.agents/prs/upstream-overlap-review-2026-12-15.md` (#31/#27 delta).
Post-merge work (completed/archived): `.agents/plans/archive/shifter-680m-upstream-merge-2026-12-16.md`. Regenerate the
open-PR table with `scripts/upstream-watch.sh`.

---

## 2. Fork remote (`origin` = `milkboyinchina/shifter-680m`)

Default branch: **`master`**.

| Branch | Tip | Status |
|---|---|---|
| `master` | `e9266fd` | published (2026-12-21), **current fork default** (`origin/master @ e9266fd`); merges upstream `61a7e16` (`shifter_serve/`) + local docs; **deployed on K16 2026-12-21** |
| `dev` | `ee9cf2b` | published, 107 commits behind `master` |
| `680m-upstream-pr` | `95f62bc` | published, **merged PR #29 head** (code only) |
| `680m-vision-rdna2` | `d98afb1` | published, ancestor of `master` |
| `680m-prefill-perf` | `d79e268` | published, ancestor of `master` — previous K16 deployed engine (backup `~/shifter-680m.bak-d79e268-20261221-0241.tar.gz`) |
| `680m-support` | `2a1fdbe` | published, **PR #11 head (closed)** — kept for reference, do not delete |
| `model-expand/ling-tiny` | `da33d19` | published (2026-12-19), ancestor of `master`; Ling-3.0-tiny EXL3 baseline |
| `model-expand/inkling2` | `f5fdff5` | **local only**, merged into `master` 2026-12-20 |
| `model-expand/ling-dflash` | `fdf8826` | **local only**, merged into `master` 2026-12-20 (DFlash parked) |
| `model-expand/ling-perf` | `134b917` | **local only**, merged into `master` 2026-12-20; checked out in `.worktrees/shifter-680m-ling` |
| `680m-prefill-rdna2` | `c00eafb` | **local only** (never pushed) |
| `sync/upstream-2026-12-16` | `5a9f638` | **local only**; upstream-tracking line, now an ancestor of `master` |
| `merge/upstream-61a7e16` | `e9266fd` | **local only** (ancestor of `master` `e9266fd`); validated follow-up merge of upstream `61a7e16` (K3 smoke PASS 2026-12-21); deployed via `master` |

---

## 3. Local branches

The sync line has since been merged into the fork line, so `master` now contains everything:

1. the **fork line** (`27a9eda → … → 85c15f0`) — the port and docs history;
2. the **sync line** (`upstream/master @ 33bc2bd` + one docs commit, `5a9f638`), merged in
   through the model-expansion branches; and
3. the **model-expansion line** (`model-expand/*`), merged into `master` on 2026-12-20.

`master` is **no longer linear**: the 2026-12-20 merges added merge commits. The long port
chain below is still linear up to the docs tail; the newer branches are listed in the table.

```
27a9eda  ← old upstream base (fork cut point)
   71fd0a1   rdna2: gate WMMA pipelines on cooperativeMatrix + serial prefill fallback
   34f646a   rdna2: zero-shader MTP speculative decode fallbacks
   2a1fdbe   rdna2: same per-token decode attention for Qwen3.6 spec verify      ◀ 680m-support (PR #11, closed)
   19f8207   rdna2: Wave32 dp4a/FMA Qwen4 EXL3 batched prefill fallbacks
   c00eafb   rdna2: VRAM-first allocation order on 680M                          ◀ 680m-prefill-rdna2 (local only)
   5039ed6   rdna2: dense Wave32 FP32-FMA FlashAttention (attn_fa_rdna2)
   d79e268   rdna2: sparse QSA FlashAttention + dense FA polish                  ◀ 680m-prefill-perf (deployed K16 build)
   e21143c   rdna2: Wave32 FP32-FMA ViT vision fallbacks
   95f62bc   rdna2: bound ViT submissions and defer vision allocation            ◀ 680m-upstream-pr (PR #29 head, MERGED)
   d98afb1   docs: add generic Radeon 680M / RDNA2 user guide                    ◀ 680m-vision-rdna2
   1fa0a4c   docs: point clone instructions at dev branch
   66f6fc6   docs: add Radeon 680M section at top of README
   b9f9ae8   docs: make the fork a 680M/RDNA2 front door
   e46ec68   results: add Pi binary-star demo
   ee9cf2b   results: add full binary-star analysis and verdict                  ◀ dev, origin/dev
   …         29 docs/script/comment-only commits (BRANCHES, review scripts, docs)
   ba32cb5   docs: reframe the stop note as an invitation to take it further     ◀ old origin/master
   …         docs / results / review-script commits
   5a9f638   sync/upstream-2026-12-16 (upstream @ 33bc2bd + fork docs)            ◀ merged into master
   …         model-expand/* work (Inkling-2, Ling-3.0-tiny, DFlash, perf)        ◀ merged 2026-12-20
   85c15f0   Merge branch 'model-expand/inkling2' into master                    ◀ old origin/master
   10e9d7f   Merge upstream/master 61a7e16 into merge/upstream-61a7e16           ◀ shifter_serve/ package split
   91b37b5   docs: refresh upstream README snapshot to 61a7e16
   e9266fd   docs: record upstream 61a7e16 merge validation and uv setup         ◀ origin/master, master (deployed K16)
```

| Branch | Tip | Tracks | Ahead of `27a9eda` | Behind `origin/master` | Purpose / state |
|---|---|---|---:|---:|---|
| `master` | `e9266fd` (published 2026-12-21) | `origin/master` | 161 | — | Default branch; fork front door + RDNA2 port + upstream engine + model expansion + upstream `61a7e16` (`shifter_serve/`); **deployed on K16 2026-12-21**. |
| `dev` | `ee9cf2b` | `origin/dev` | 15 | 107 | Older integration copy; the user guide's clone step still points here. Fast-forward to `master` only when asked. |
| `680m-upstream-pr` | `95f62bc` | `origin/680m-upstream-pr` | 9 | 113 | **Merged PR #29 head.** Code only, branched from `27a9eda`; never put fork docs on it. Now redundant with upstream `master`; keep for history. |
| `680m-vision-rdna2` | `d98afb1` | `origin/680m-vision-rdna2` | 10 | 112 | Historical: vision + user guide. Content is in `master`; reference only. |
| `680m-prefill-perf` | `d79e268` | `origin/680m-prefill-perf` | 7 | 115 | Historical: FlashAttention milestone. Previous K16 deployed engine (replaced by `master @ e9266fd` on 2026-12-21; backup on K16). Reference only as source. |
| `680m-prefill-rdna2` | `c00eafb` | — (**local only**) | 5 | 117 | Historical: M3 prefill + hang fix. Reference only; push only if you want it public. |
| `680m-support` | `2a1fdbe` | `origin/680m-support` | 3 | 119 | **PR #11 head, closed 2026-12-13.** Keep — do not delete; it is the link target in #11's history. |
| `model-expand/ling-tiny` | `da33d19` | `origin/model-expand/ling-tiny` | 68 | 54 | Published 2026-12-19. Ling-3.0-tiny EXL3 baseline (447.8 / 31.9 @1K, 249.3 / 24.3 @3.5K). Merged into `master`. |
| `model-expand/inkling2` | `f5fdff5` | — (**local only**) | 66 | 56 | Inkling-2-Mini EXL3 (32K cap). Merged into `master` 2026-12-20. |
| `model-expand/ling-dflash` | `fdf8826` | — (**local only**) | 71 | 51 | Ling DFlash speculative decoding; **parked** (`K=0` fastest). Merged into `master` 2026-12-20. |
| `model-expand/ling-perf` | `134b917` | — (**local only**) | 73 | 49 | Ling perf (shared-KV MLA + native 4-bit EXL3 dense). Merged into `master` 2026-12-20; checked out in `.worktrees/shifter-680m-ling`. |
| `sync/upstream-2026-12-16` | `5a9f638` | — (**local only**) | 64 | 58 | `upstream/master @ 33bc2bd` + one docs commit (27 files, docs-only diff). **Now an ancestor of `master`** through the model-expansion branches; not a separate deploy candidate. |
| `merge/upstream-61a7e16` | `e9266fd` | (**local only**, merged into `master`) | 160 | 0 | Follow-up D5 merge of `upstream/master @ 61a7e16` on `master @ b00a4ae`: `serve.py` → `shifter_serve/` with 9 local hooks preserved, `README.md` resolved, `SERVING.md` auto-merged. Host + K16 K3 smoke PASS 2026-12-21; merged into `master @ e9266fd` and deployed on K16. |

"Ahead of `27a9eda`" = `git rev-list --count 27a9eda..<branch>`; "behind" is measured against
the **published** `origin/master` so local branches do not make the table churn.

**Fork vs merged upstream:** `git rev-list --left-right --count origin/master...upstream/master`
is **66 / 0** at `origin/master` (`upstream/master @ 61a7e16` is now an ancestor of fork
`master @ e9266fd`). The fork-only side is the docs/results tail, post-merge docs and the
model-expansion work. Decision **D1** (locked 2026-12-16) resolved the split with the
**`sync/upstream-2026-12-16`** branch cut from `upstream/master` + the fork docs re-applied,
not a rebase of published `master`; that line is now merged into `master`. **D3** (locked
2026-12-16: deploy after gates) + **D4 = (a)** (2026-12-20: gate `master @ 85c15f0`) and
**D5 = (a)** (track `61a7e16` separately) are recorded in the archived plan
`.agents/plans/archive/shifter-680m-upstream-merge-2026-12-16.md`; `P1-T6`, `P2-T11` and the
2026-12-20/21 K16 GPU gate window PASS (`P2-T3` PASS with a 3.5K KL caveat; optional `P2-T7`
A/B later executed and PASS no regression; artifacts
`results/20261221-p2-gpu-window-master-85c15f0.md` +
`results/20261221-p2t7-pp-tg-ab-master-85c15f0.md`). **D5 follow-up merged & deployed:** upstream
`61a7e16` merged into `master @ e9266fd` (`shifter_serve/` package; 9 local hooks preserved),
host + K3 K16 smoke PASS 2026-12-21 (Qwen4 text/vision + Inkling + Ling; smoke only, no
benchmark), and `master @ e9266fd` is now **deployed on the K16** (engine build md5
`f58351e71b1c751b1865d2908477def0`, 128 SPIR-V; previous `d79e268` binary backed up at
`~/shifter-680m.bak-d79e268-20261221-0241.tar.gz`). Plan archived:
`.agents/plans/archive/shifter-680m-upstream-61a7e16-merge-2026-12-20.md`.

---

## 4. Rules that keep this table sane

1. **Never commit M3/`*_rdna2.comp` work onto `680m-support`** — it is PR #11's head and is
   closed; it is now a frozen historical branch.
2. **Never put fork docs on `680m-upstream-pr`** — `README.md` rewrite,
   `README.upstream-780m.md`, `docs/shifter-680m-*.md`, the `ARCHITECTURE.md` /
   `PERFORMANCE.md` NOTE stubs and `results/` stay on `master`/`dev`. The exclusion table and
   rationale live in the archived tuning-workspace plan
   (`.agents/plans/archive/shifter-680m-rdna2-port-2026-12-10.md`, §6.8), not in this repo.
3. **`master` mirrors the fork's public state, not upstream.** Keeping it equal to upstream
   `27a9eda` was the original intent but is long gone; the fork made the RDNA2 work its front
   door on purpose, and upstream merged the port. `master` now also carries the upstream engine
   from `33bc2bd`, the model-expansion work, and upstream `61a7e16` (`shifter_serve/`), so it
   contains current upstream `master` as of 2026-12-21 (`e9266fd`, deployed on K16).
4. **Pushing needs an explicit instruction** naming the branch. This repository has no
   auto-push, no force-push, and no tag pushes. Never rebase published `master`.
5. **Do not delete `680m-support`** while #11 is referenced from #29's description and prior
   notes. Same for `680m-upstream-pr` until the merge plan closes.
6. **`exp/*` never leaves this machine.** Those branches are other people's work checked out
   for review; never push them, never open a PR from them, and never merge them into
   `master`/`dev` without a fresh explicit instruction.
7. **`sync/*` is the upstream-tracking line, not a fork branch.** It is cut from
   `upstream/master` and carries only documentation commits. Do not push it upstream and do not
   rebase `master` onto it. It is now an ancestor of `master` through the model-expansion
   branches; keep it as a reference. The K16 now serves **`master @ e9266fd`** (merged
   upstream `61a7e16`; deployed 2026-12-21); prior `d79e268` is kept as the rollback backup.

---

## 6. Experimental PR testing (`exp/*`)

Other contributors' upstream PRs were checked out locally as **`exp/pr-<number>`** so they
could be reviewed, built and A/B-tested without touching `master`, `dev` or
`680m-upstream-pr`. **Every PR in that namespace merged upstream on 2026-12-16** and the 14
local branches were **deleted the same day** (decision `D2`); the namespace is now empty.

| | |
|---|---|
| Namespace | `exp/pr-<N>` = upstream PR #N head. Local only, **never pushed**, safe to reset or delete. |
| Current | **0 branches.** 14 existed (`exp/pr-{10,12,13,17,19,20,22,23,25,26,27,28,30,31}`), deleted 2026-12-16 after their PRs merged; the old tips are recorded in the tuning workspace's `results/20261216-2048-upstream-merge-static-reconciliation.md`, and `refs/remotes/upstream/pr/N` still resolves |
| Adoption namespace | `exp/adopt-<N>` + `exp/integration-2026-12-15` from the archived `upstream-pr-adoption-2026-12-15.md` — **never created** (0/28 tasks) |
| Create/refresh | `scripts/upstream-pr-test.sh N` |
| Integration check | `scripts/upstream-pr-test.sh N --with-680m` — tries `exp/pr-N` + our port; reports conflicts and aborts the merge so the tree stays usable |
| Compile only (no tests) | `scripts/upstream-pr-test.sh N --build` |
| Watch | `scripts/upstream-watch.sh` — open PRs, files, overlap with our surface, mergeability, whether an `exp/` branch exists |

Nothing under `exp/*` is ever pushed or turned into a PR from this fork.

```bash
# review loop (for any future upstream PR)
scripts/upstream-watch.sh                       # what is open and what overlaps
scripts/upstream-pr-test.sh 35                  # check out exp/pr-35
git diff upstream/master...exp/pr-35            # read the patch
scripts/upstream-pr-test.sh 35 --with-680m      # does it still work next to our port?
git checkout master                             # done
```

For the merged tree the useful comparison is now direct:

```bash
git diff 95f62bc..upstream/master -- src bench Makefile   # what the batch added on top of our port
```

---

## 7. Refresh this document

```bash
cd shifter-680m
git fetch --all --prune
scripts/upstream-watch.sh                        # live PR table
git branch -vv                                   # local tips + tracking + ahead/behind
git branch --list 'exp/*'                        # experimental checkouts
git log --oneline --graph 27a9eda..master        # fork ancestry (should stay linear)
git rev-list --left-right --count master...upstream/master   # fork-only vs upstream-only
git ls-remote --heads origin                     # fork branches on GitHub
git ls-remote --heads https://github.com/busterwood/shifter-780m.git   # upstream branches
gh pr list --repo busterwood/shifter-780m --state all --limit 40
```

If the numbers above stop matching, update this file in the same session — it is a snapshot,
not a live view.
