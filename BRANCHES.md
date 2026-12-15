# Branches — `shifter-680m` and its upstream

**Last verified:** 2026-12-15 (live `git fetch` + `scripts/upstream-watch.sh` + `gh pr list`)
**Upstream:** [`busterwood/shifter-780m`](https://github.com/busterwood/shifter-780m)
**Fork:** [`milkboyinchina/shifter-680m`](https://github.com/milkboyinchina/shifter-680m)

The fork is **not** a GitHub network fork (no `parent`), so PRs to upstream are
`isCrossRepository: true` from `milkboyinchina:shifter-680m`. Upstream PR numbers are shared
across the whole upstream repository, which is why the open port PR is **#29**, not #2.

---

## 1. Upstream repo

| | |
|---|---|
| Repo | `busterwood/shifter-780m` |
| Branches | `master` only |
| `master` tip | **`27a9eda`** — upstream commit the fork is based on |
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
|---|---|---|---:|---:|---|
| [#29](https://github.com/busterwood/shifter-780m/pull/29) | **OPEN** | `milkboyinchina:680m-upstream-pr` @ `95f62bc` | `master` | 9 commits, 19 files, +2400/−128 | The whole RDNA2 port. Code only — no fork docs. |
| [#11](https://github.com/busterwood/shifter-780m/pull/11) | **CLOSED** 2026-12-13 | `milkboyinchina:680m-support` @ `2a1fdbe` | `master` | 3 commits, 8 files, +209/−86 | Superseded by #29; its 3 commits are contained verbatim there. |

### Upstream PRs that touch the same files (conflict watch)

Measured 2026-12-15 against `origin/680m-upstream-pr`: of the 14 open upstream PRs from other
contributors, **6 touch a file this fork also edits**. Only two actually conflict when merged
on top of the port — the rest merge cleanly despite overlapping files.

| PR | Author | Files | Overlap with our surface | Merge with `680m-upstream-pr` / fork `master` |
|---|---|---:|---|---|
| [#19](https://github.com/busterwood/shifter-780m/pull/19) `perf-kv-q8` | MikManenti | 14 | `src/model.cpp`, `src/qwen4.cpp`, `src/spec.cpp` | ❌ **conflicts in `src/qwen4.cpp`** |
| [#25](https://github.com/busterwood/shifter-780m/pull/25) `fix/vit-submit-split` | luispabon | 3 | `src/vision.cpp` | ❌ **conflicts in `src/vision.cpp`** |
| [#31](https://github.com/busterwood/shifter-780m/pull/31) `perf/exl3-load-speed` | crisco-13 | 7 | `src/qwen4.cpp`, `src/vk.cpp`, `src/vk.hpp` | ✅ clean on both (`4bafb03` on `master`) |
| [#10](https://github.com/busterwood/shifter-780m/pull/10) `fix-sparse-gtt-fallback` | MikManenti | 2 | `src/vk.cpp`, `src/vk.hpp` | ✅ clean |
| [#13](https://github.com/busterwood/shifter-780m/pull/13) `perf-dense-sq-decode` | MikManenti | 5 | `src/qwen4.cpp` | ✅ clean |
| [#26](https://github.com/busterwood/shifter-780m/pull/26) `mtp-vocab-file` | MikManenti | 7 | `src/model.cpp`, `src/qwen4.cpp` | ✅ clean |

The other eight open PRs (#12, #17, #20, #22, #23, #27, #28, #30) touch no file of ours.
**#27 was updated on 2026-12-15** (serve abort/preempt/rollback, +tests) and still does not
touch engine files; it is complementary to #23 but textually conflicts with it in `serve.py`.

Why the two hard ones matter:

- **#25** is the same problem as our `95f62bc` from a different angle — both try to keep the
  ViT encoder inside the `amdgpu` 2 s submission timeout. If it lands first, `95f62bc` needs a
  one-file rebase; the two fixes are complementary, not duplicates.
- **#19** (opt-in Q8 KV cache) edits `qwen4.cpp` in the same verify/prefill region our port
  touches. Its 272-byte rows are not implemented in our two RDNA2 FA shaders, so Q8 must stay
  off until that port is done.
- **#31** is load-path only and merges cleanly, but its 780M cold-load gain is unmeasured on
  the K16; measure it rather than assuming the 75 → 42 s number transfers.

Full per-PR verdicts: `.agents/prs/upstream-overlap-review-2026-12-14.md` (original) and
`.agents/prs/upstream-overlap-review-2026-12-15.md` (the #31/#27 delta). Regenerate the table
with `scripts/upstream-watch.sh`; it also reports `mergeable` and any existing `exp/pr-N`.

---

## 2. Fork remote (`origin` = `milkboyinchina/shifter-680m`)

Default branch: **`master`**.

| Branch | Tip | Status |
|---|---|---|
| `master` | `ba32cb5` | published, **current fork default** (44 ahead of upstream) |
| `dev` | `ee9cf2b` | published, 29 commits behind `master` |
| `680m-upstream-pr` | `95f62bc` | published, **PR #29 head** (code only) |
| `680m-vision-rdna2` | `d98afb1` | published, ancestor of `master` |
| `680m-prefill-perf` | `d79e268` | published, ancestor of `master` |
| `680m-support` | `2a1fdbe` | published, **PR #11 head (closed)** — kept for reference, do not delete |

`680m-prefill-rdna2` exists **locally only** (never pushed).

---

## 3. Local branches

The fork history is **linear — no merge commits.** Every branch is a pointer on one chain, and
all seven non-`exp/*` branches are contained in `master` (none is a divergent line):

```
27a9eda  ← upstream master (busterwood/shifter-780m)
   71fd0a1   rdna2: gate WMMA pipelines on cooperativeMatrix + serial prefill fallback
   34f646a   rdna2: zero-shader MTP speculative decode fallbacks
   2a1fdbe   rdna2: same per-token decode attention for Qwen3.6 spec verify      ◀ 680m-support (PR #11, closed)
   19f8207   rdna2: Wave32 dp4a/FMA Qwen4 EXL3 batched prefill fallbacks
   c00eafb   rdna2: VRAM-first allocation order on 680M                          ◀ 680m-prefill-rdna2 (local only)
   5039ed6   rdna2: dense Wave32 FP32-FMA FlashAttention (attn_fa_rdna2)
   d79e268   rdna2: sparse QSA FlashAttention + dense FA polish                  ◀ 680m-prefill-perf
   e21143c   rdna2: Wave32 FP32-FMA ViT vision fallbacks
   95f62bc   rdna2: bound ViT submissions and defer vision allocation            ◀ 680m-upstream-pr (PR #29 head)
   d98afb1   docs: add generic Radeon 680M / RDNA2 user guide                    ◀ 680m-vision-rdna2
   1fa0a4c   docs: point clone instructions at dev branch
   66f6fc6   docs: add Radeon 680M section at top of README
   b9f9ae8   docs: make the fork a 680M/RDNA2 front door
   e46ec68   results: add Pi binary-star demo
   ee9cf2b   results: add full binary-star analysis and verdict                  ◀ dev, origin/dev
   …         29 docs/script/comment-only commits (BRANCHES, review scripts, docs)
   ba32cb5   docs: reframe the stop note as an invitation to take it further    ◀ master, origin/master
```

| Branch | Tip | Tracks | Ahead of upstream | Behind `master` | Purpose / state |
|---|---|---|---:|---:|---|
| `master` | `ba32cb5` | `origin/master` | 44 | — | Default branch; fork front door + RDNA2 port + results + review scripts. |
| `dev` | `ee9cf2b` | `origin/dev` | 15 | 29 | Older integration copy; the user guide's clone step still points here. Fast-forward to `master` only when asked. |
| `680m-upstream-pr` | `95f62bc` | `origin/680m-upstream-pr` | 9 | 35 | **PR #29 head.** Code only, branched from upstream `27a9eda`; never put fork docs on it. |
| `680m-vision-rdna2` | `d98afb1` | `origin/680m-vision-rdna2` | 10 | 34 | Historical: vision + user guide. Content is in `master`; reference only. |
| `680m-prefill-perf` | `d79e268` | `origin/680m-prefill-perf` | 7 | 37 | Historical: FlashAttention milestone. Reference only. |
| `680m-prefill-rdna2` | `c00eafb` | — (**local only**) | 5 | 39 | Historical: M3 prefill + hang fix. Reference only; push only if you want it public. |
| `680m-support` | `2a1fdbe` | `origin/680m-support` | 3 | 41 | **PR #11 head, closed 2026-12-13.** Keep — do not delete; it is the link target in #11's history. |

"Ahead of upstream" = `git rev-list --count 27a9eda..<branch>`; "behind" is measured against the
**published** `origin/master` so the local docs tail does not make the table churn. All
`680m-*` branches are ancestors of `master`, so none of them is a divergent line of
development.

---

## 4. Rules that keep this table sane

1. **Never commit M3/`*_rdna2.comp` work onto `680m-support`** — it is PR #11's head and is
   closed; new work goes on `680m-upstream-pr`.
2. **Never put fork docs on `680m-upstream-pr`** — `README.md` rewrite,
   `README.upstream-780m.md`, `docs/shifter-680m-*.md`, the `ARCHITECTURE.md` /
   `PERFORMANCE.md` NOTE stubs and `results/` stay on `master`/`dev`. The exclusion table and
   rationale live in the tuning workspace plan (`shifter-680m-rdna2-port`, §6.8), not in this
   repository.
3. **`master` mirrors the fork's public state, not upstream.** Keeping it equal to upstream
   `27a9eda` was the original intent but is no longer true; the fork made the RDNA2 work its
   front door on purpose.
4. **Pushing needs an explicit instruction** naming the branch. This repository has no
   auto-push, no force-push, and no tag pushes.
5. **Do not delete `680m-support`** while #11 is referenced from #29's description and
   `CHANGELOG`-style notes.
6. **`exp/*` never leaves this machine.** Those branches are other people's work checked out
   for review; never push them, never open a PR from them, and never merge them into
   `master`/`dev` without a fresh explicit instruction.

---

## 6. Experimental PR testing (`exp/*`)

Other contributors' open upstream PRs are checked out locally as **`exp/pr-<number>`** so they
can be reviewed, built and A/B-tested without touching `master`, `dev` or
`680m-upstream-pr`.

| | |
|---|---|
| Namespace | `exp/pr-<N>` = upstream PR #N head. Local only, **never pushed**, safe to reset or delete. |
| Current | 14 branches: `exp/pr-{10,12,13,17,19,20,22,23,25,26,27,28,30,31}` |
| Adoption work | `exp/adopt-<N>` + `exp/integration-2026-12-15` are the separate measurement namespace in `.agents/plans/upstream-pr-adoption-2026-12-15.md`; base them on `master`, not on `exp/pr-N`. |
| Create/refresh | `scripts/upstream-pr-test.sh N` |
| Integration check | `scripts/upstream-pr-test.sh N --with-680m` — tries `exp/pr-N` + our port; reports conflicts and aborts the merge so the tree stays usable |
| Compile only (no tests) | `scripts/upstream-pr-test.sh N --build` |
| Watch | `scripts/upstream-watch.sh` — open PRs, files, overlap with our surface, mergeability, whether an `exp/` branch exists |

Findings live in the tables above (§1 conflict watch) and in review notes; **nothing under
`exp/*` is ever pushed or turned into a PR from this fork**.

```bash
# review loop
scripts/upstream-watch.sh                       # what is open and what overlaps
scripts/upstream-pr-test.sh 25                  # check out exp/pr-25
git diff upstream/master...exp/pr-25            # read the patch
scripts/upstream-pr-test.sh 25 --with-680m      # does it still work next to our port?
git checkout master                             # done
```

---

## 7. Refresh this document

```bash
cd shifter-680m
git fetch --all --prune
scripts/upstream-watch.sh                        # §1 conflict watch (live)
git branch -vv                                   # local tips + tracking + ahead/behind
git branch --list 'exp/*'                        # §6 experimental checkouts
git log --oneline --graph 27a9eda..master        # ancestry (should stay linear)
git ls-remote --heads origin                     # fork branches on GitHub
git ls-remote --heads https://github.com/busterwood/shifter-780m.git   # upstream branches
gh pr list --repo busterwood/shifter-780m --state all --limit 20
```

If the numbers above stop matching, update this file in the same session — it is a snapshot,
not a live view.
