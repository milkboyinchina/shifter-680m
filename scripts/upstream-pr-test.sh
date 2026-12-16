#!/bin/sh
# Materialise an upstream contributor's PR as a throwaway local branch so it can be
# code-reviewed and built without touching `master`, `dev` or `680m-upstream-pr`.
#
#   scripts/upstream-pr-test.sh N              create/refresh exp/pr-N from the PR head
#   scripts/upstream-pr-test.sh N --with-680m  also try merging our port on top
#   scripts/upstream-pr-test.sh N --build      run `make -j$(nproc)` on the exp branch
#
# What it does:
#   1. fetches refs/pull/N/head from `upstream` into upstream/pr/N
#   2. resets the local `exp/pr-N` branch to that commit (exp/* is disposable)
#   3. prints the PR title, size, files, and the overlap with our PR surface
#   4. with --with-680m: tries `exp/pr-N+680m` = PR head + origin/680m-upstream-pr
#      merged. Clean merge -> left checked out. Conflicts -> reported, merge
#      aborted, tree returned to where you were, branch left at the PR head.
#   5. with --build: compiles the exp branch (no tests are run automatically)
#
# Rules: exp/* branches are local-only. Never push them. They are scratch space for
# review, so resetting/force-updating them is expected and safe.
set -e
cd "$(dirname "$0")/.."

REPO=${REPO:-busterwood/shifter-780m}
OURS=${OURS:-origin/680m-upstream-pr}
Q='--jq'

N=$1
[ -n "$N" ] || { echo "usage: $0 N [--with-680m] [--build]" >&2; exit 2; }
shift
WITH=0; BUILD=0
for a in "$@"; do
  case "$a" in
    --with-680m) WITH=1 ;;
    --build) BUILD=1 ;;
    *) echo "unknown option: $a" >&2; exit 2 ;;
  esac
done

git fetch --no-tags upstream "refs/pull/$N/head:refs/remotes/upstream/pr/$N" 2>/dev/null
HEAD_SHA=$(git rev-parse --short "upstream/pr/$N")
TITLE=$(gh pr view "$N" --repo "$REPO" --json title --jq .title 2>/dev/null)
STATE=$(gh pr view "$N" --repo "$REPO" --json state --jq .state 2>/dev/null)
BASE=$(git merge-base upstream/master "upstream/pr/$N")

echo "PR #$N  [$STATE]  $TITLE"
echo "head $HEAD_SHA   base $(git rev-parse --short "$BASE") (upstream/master $(git rev-parse --short upstream/master))"
echo "size $(git diff --shortstat "$BASE" "upstream/pr/$N")"
echo "files:"
git diff --name-only "$BASE" "upstream/pr/$N" | sed 's/^/  /'

OURLIST=$(mktemp); PRLIST=$(mktemp)
trap 'rm -f "$OURLIST" "$PRLIST"' EXIT
git diff --name-only "$(git merge-base upstream/master "$OURS")" "$OURS" | sort > "$OURLIST"
git diff --name-only "$BASE" "upstream/pr/$N" | sort > "$PRLIST"
OVERLAP=$(comm -12 "$OURLIST" "$PRLIST" | tr '\n' ' ')
if [ -n "$OVERLAP" ]; then
  echo "overlap with $OURS: $OVERLAP  <- expect a conflict when both land"
else
  echo "overlap with $OURS: none"
fi

PREV=$(git rev-parse --abbrev-ref HEAD)
git checkout -q -B "exp/pr-$N" "upstream/pr/$N"
echo "created/refreshed exp/pr-$N at $HEAD_SHA"

if [ "$WITH" = 1 ]; then
  echo
  echo "--- exp/pr-$N+680m (PR #$N + $OURS) ---"
  git checkout -q -B "exp/pr-$N+680m" "upstream/pr/$N"
  MERGELOG=$(mktemp); trap 'rm -f "$OURS" "$PRLIST" "$MERGELOG"' EXIT
  if git merge --no-ff --no-edit "$OURS" >"$MERGELOG" 2>&1; then
    echo "merge clean: $(git rev-parse --short HEAD) — branch checked out, review/build from here"
  else
    echo "merge CONFLICTS in:"
    git diff --name-only --diff-filter=U | sed 's/^/  /'
    git merge --abort || true
    git checkout -q "exp/pr-$N"
    echo "merge aborted; back on exp/pr-$N. exp/pr-$N+680m is left at the PR head."
    echo "to resolve by hand: git checkout exp/pr-$N+680m && git merge $OURS"
  fi
  echo "(previous branch was $PREV — use 'git checkout $PREV' when done)"
else
  echo "(previous branch was $PREV — use 'git checkout $PREV' when done)"
fi

if [ "$BUILD" = 1 ]; then
  echo
  echo "--- build ---"
  make -j"$(nproc)"
  echo "build OK — no tests were run. Smoke manually, e.g.:"
  echo "  ./build/engine --model <ckpt> --engram <engram> --capacity 4096 --spec-k 0 --ids <ids> --gen 32"
fi
