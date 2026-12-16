#!/bin/sh
# Upstream PR watch — which open PRs on the upstream repo touch files this fork
# also touches, and which already have a local `exp/pr-*` checkout.
#
#   scripts/upstream-watch.sh [OUR_REF]
#
# OUR_REF defaults to origin/680m-upstream-pr (the PR #29 head), i.e. the exact
# surface we are asking upstream to merge. Pass another ref to watch a different
# surface, e.g.:
#
#   scripts/upstream-watch.sh origin/master        # everything this fork changed
#   scripts/upstream-watch.sh 680m-upstream-pr     # a local branch
#
# Read-only: never changes the worktree, never pushes. Requires an authenticated
# `gh` and the `upstream` remote:
#
#   git remote add upstream https://github.com/busterwood/shifter-780m.git
#   git config --add remote.upstream.fetch '+refs/pull/*/head:refs/remotes/upstream/pr/*'
#   git remote set-url --push upstream no_push
set -e
cd "$(dirname "$0")/.."

REPO=${REPO:-busterwood/shifter-780m}
OUR_REF=${1:-origin/680m-upstream-pr}

git rev-parse --verify --quiet upstream/master >/dev/null || {
  echo "no upstream/master — run: git fetch upstream" >&2
  exit 1
}
git rev-parse --verify --quiet "$OUR_REF" >/dev/null || {
  echo "unknown ref: $OUR_REF" >&2
  exit 1
}

BASE=$(git merge-base upstream/master "$OUR_REF")
OURS=$(mktemp)
PRF=$(mktemp)
trap 'rm -f "$OURS" "$PRF"' EXIT
git diff --name-only "$BASE" "$OUR_REF" | sort > "$OURS"

printf '# Upstream PR watch — %s\n\n' "$REPO"
printf 'Our surface: `%s` vs `upstream/master` @ `%s` — %s files\n\n' \
  "$OUR_REF" "$(git rev-parse --short "$BASE")" "$(wc -l < "$OURS" | tr -d ' ')"
printf '| PR | Author | Files | Draft | Mergeable | Overlap with our surface | exp branch |\n'
printf '|---:|---|---:|:--:|---|---|---|\n'

gh pr list --repo "$REPO" --state open --limit 100 \
  --json number,author,changedFiles,isDraft,mergeable \
  --jq '.[] | "\(.number)\t\(.author.login)\t\(.changedFiles)\t\(.isDraft)\t\(.mergeable)"' |
while IFS="	" read -r n who nfiles draft mergeable; do
  gh pr view "$n" --repo "$REPO" --json files --jq '.files[].path' 2>/dev/null |
    sort > "$PRF" || true
  hits=$(comm -12 "$OURS" "$PRF" | tr '\n' ' ' | sed 's/ $//')
  exp="-"
  git rev-parse --verify --quiet "exp/pr-$n" >/dev/null && exp="'exp/pr-$n'"
  [ -n "$hits" ] && hits="**${hits}**" || hits="none"
  [ "$draft" = "true" ] && draft="draft" || draft=""
  printf '| #%s | %s | %s | %s | %s | %s | %s |\n' \
    "$n" "$who" "$nfiles" "$draft" "$mergeable" "$hits" "$exp"
done

printf '\nLegend: **bold** = the PR edits a file our surface also edits (real conflict\n'
printf 'risk); `exp/pr-N` = local experimental checkout exists. Materialise one with\n'
printf '`scripts/upstream-pr-test.sh N`.\n'
