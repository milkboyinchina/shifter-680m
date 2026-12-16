# Branches — `shifter-680m` and its upstream

**Last verified:** 2026-12-16 (live `git fetch --all --prune` + `gh pr list`)
**Upstream:** [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
**Fork:** [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)

The fork is **not** a GitHub network fork (no `parent`), so PRs to upstream were
`isCrossRepository: true` from `milkboyinchina:shifter-680m`. Upstream PR numbers are shared
across the whole upstream repository, which is why the port PR was **#29**, not #2.

**2026-12-16 headline: the RDNA2 port is merged upstream.** PR #29 was merged by
`@busterwood` as `f40b67d`, in the same batch as 13 other contributor PRs. Upstream `master`
is now `33bc2bd` and carries the full 680M path. The fork's `master` still has the docs/results
tail that was never part of the PR, so it is **not** an ancestor of upstream — see §3.

---

## 1. Upstream repo

| | |
|---|---|
| Repo | `busterwood/shifter-780m` |
| Branches | `master` only |
| `master` tip | **`33bc2bd`** (`docs: link community Swift-Qwen4-35B-A3B SHI4 checkpoint (#33)`) |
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

The 2026-12-15 conflict table is now history. **All 14 candidate PRs merged in one maintainer
batch, 11:08–11:29 UTC**, so there is nothing left to adopt one at a time:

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
| #35 `fix/pin-tokenizers-lt-1` (uv) | **OPEN** | | |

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
Post-merge work: `.agents/plans/shifter-680m-upstream-merge-2026-12-16.md`. Regenerate the
open-PR table with `scripts/upstream-watch.sh`.

---

## 2. Fork remote (`origin` = `milkboyinchina/shifter-680m`)

Default branch: **`master`**.

| Branch | Tip | Status |
|---|---|---|
| `master` | `ba32cb5` on `origin/master` (+ unpushed docs commits) | published, **current fork default**; the local docs tail is unlisted and drifts — check `git status` |
| `dev` | `ee9cf2b` | published, 29 commits behind `master` |
| `680m-upstream-pr` | `95f62bc` | published, **merged PR #29 head** (code only) |
| `680m-vision-rdna2` | `d98afb1` | published, ancestor of `master` |
| `680m-prefill-perf` | `d79e268` | published, ancestor of `master` — **the currently deployed K16 engine** |
| `680m-support` | `2a1fdbe` | published, **PR #11 head (closed)** — kept for reference, do not delete |

`680m-prefill-rdna2` exists **locally only** (never pushed). `sync/upstream-2026-12-16` is
**local only** — see §3.

---

## 3. Local branches

Two lines of history now exist:

1. the **fork line** (`27a9eda → … → master`), linear, docs-and-port history that ends with the
   680M front door; and
2. the **sync line** (`upstream/master @ 33bc2bd` + one docs commit), which is upstream's merged
   engine plus this fork's documentation, and is the line to build and deploy.

The **fork** history is **linear — no merge commits** (upstream now has merge commits from this
batch; the fork chain does not). Every branch is a pointer on one chain, and all seven
non-`exp/*` branches are contained in `master`:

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
   ba32cb5   docs: reframe the stop note as an invitation to take it further     ◀ origin/master
   …         local docs-only commits (merge records, BRANCHES) — not published  ◀ master
```

| Branch | Tip | Tracks | Ahead of `27a9eda` | Behind `origin/master` | Purpose / state |
|---|---|---|---:|---:|---|
| `master` | `ba32cb5` | `origin/master` (+ local docs) | 44 | — | Default branch; fork front door + RDNA2 port + results + review scripts. |
| `dev` | `ee9cf2b` | `origin/dev` | 15 | 29 | Older integration copy; the user guide's clone step still points here. Fast-forward to `master` only when asked. |
| `680m-upstream-pr` | `95f62bc` | `origin/680m-upstream-pr` | 9 | 35 | **Merged PR #29 head.** Code only, branched from `27a9eda`; never put fork docs on it. Now redundant with upstream `master`; keep for history. |
| `680m-vision-rdna2` | `d98afb1` | `origin/680m-vision-rdna2` | 10 | 34 | Historical: vision + user guide. Content is in `master`; reference only. |
| `680m-prefill-perf` | `d79e268` | `origin/680m-prefill-perf` | 7 | 37 | Historical: FlashAttention milestone. **This is the engine binary deployed on the K16** (no vision, no post-merge PRs). Reference only as source. |
| `680m-prefill-rdna2` | `c00eafb` | — (**local only**) | 5 | 39 | Historical: M3 prefill + hang fix. Reference only; push only if you want it public. |
| `680m-support` | `2a1fdbe` | `origin/680m-support` | 3 | 41 | **PR #11 head, closed 2026-12-13.** Keep — do not delete; it is the link target in #11's history. |
| `sync/upstream-2026-12-16` | `upstream/master` + 1 docs commit | — (**local only**) | 1 ahead of `33bc2bd`, 0 behind | upstream's merged engine (`#29` + 13 PRs) with this fork's docs re-applied, docs-only diff (27 files). **Build/deploy candidate** — builds clean on the K16; `master` stays the fallback. |

"Ahead of `27a9eda`" = `git rev-list --count 27a9eda..<branch>`; "behind" is measured against
the **published** `origin/master` so the local docs tail does not make the table churn.

**Fork vs merged upstream:** `git rev-list --left-right --count origin/master...upstream/master`
is **35 / 54**. The fork-only side is the entire `95f62bc..master` docs/results tail (the 9 port
commits are shared); the upstream-only side is the other 13 PRs + the maintainer docs commits.
Any local unpushed commit shifts the left number by one, which is why this table is anchored to
`origin/master`. So the fork is **ahead in documentation, behind in engine code**. Decision
**D1** (locked 2026-12-16) resolved it with the **`sync/upstream-2026-12-16`** branch cut from
`upstream/master` + the fork docs re-applied, not a rebase of published `master`.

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
   door on purpose, and upstream has since moved to `33bc2bd` with the port included.
4. **Pushing needs an explicit instruction** naming the branch. This repository has no
   auto-push, no force-push, and no tag pushes. Never rebase published `master`.
5. **Do not delete `680m-support`** while #11 is referenced from #29's description and prior
   notes. Same for `680m-upstream-pr` until the merge plan closes.
6. **`exp/*` never leaves this machine.** Those branches are other people's work checked out
   for review; never push them, never open a PR from them, and never merge them into
   `master`/`dev` without a fresh explicit instruction.
7. **`sync/*` is the upstream-tracking line, not a fork branch.** It is cut from
   `upstream/master` and carries only documentation commits. Do not push it upstream, do not
   rebase `master` onto it, and do not merge it back into `master` — promote it by making it
   the build/deploy source, and keep `master` as the fallback.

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
