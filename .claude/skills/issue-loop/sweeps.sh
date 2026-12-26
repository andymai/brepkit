#!/usr/bin/env bash
# Compare the pose sweep and the truth audit of this worktree with main's, at
# the commit where the branch left main. Exit 0: equal. Exit 1: lines differ,
# and they are printed. Exit 75: lane.sh yielded. Each other code: a build or a
# sweep failed. Only 0 and 1 mean that a comparison ran.
set -euo pipefail

# One comparison at a time: all of them share loop-main and the output files.
if [ -z "${SWEEPS_LOCKED:-}" ]; then
  lock="${XDG_RUNTIME_DIR:-/tmp}/issue-loop.sweeps"
  code=0
  SWEEPS_LOCKED=1 flock -n -o -E 75 "$lock" "$0" "$@" || code=$?
  [ "$code" -eq 75 ] && echo "sweeps: yield: the lane yielded, or another comparison runs" >&2
  exit "$code"
fi

lane="$(dirname "$(readlink -f "$0")")/lane.sh"
branch_tree=$(git rev-parse --show-toplevel)
main_checkout=$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")
main_tree="$main_checkout/.worktrees/loop-main"
out="$main_checkout/target/sweeps"
base=$(git merge-base HEAD origin/main)
mkdir -p "$out"

# run <tree> <file prefix>: a file appears only when its sweep ran to the end.
run() {
  (
    cd "$1"
    "$lane" cargo build --quiet --profile profiling -p brepkit-operations \
      --example pose_sweep --example truth_audit
    # shellcheck disable=SC2016
    "$lane" bash -c '
      bin=target/profiling/examples
      "$bin/pose_sweep" > "$1-pose.part" & pose=$!
      "$bin/truth_audit" > "$1-truth.part" & truth=$!
      code=0
      wait "$pose" || { echo "sweeps: pose_sweep failed in $PWD" >&2; code=2; }
      wait "$truth" || { echo "sweeps: truth_audit failed in $PWD" >&2; code=2; }
      exit "$code"' sweeps "$2"
  )
  mv "$2-pose.part" "$2-pose.txt"
  mv "$2-truth.part" "$2-truth.txt"
}

if [ ! -f "$out/$base-truth.txt" ]; then
  if [ -d "$main_tree" ]; then
    git -C "$main_tree" checkout --quiet --detach "$base"
  else
    git worktree add --quiet --detach "$main_tree" "$base"
  fi
  if [ -n "$(git -C "$main_tree" status --porcelain)" ]; then
    echo "sweeps: $main_tree has changes, so it is not main" >&2
    exit 2
  fi
  run "$main_tree" "$out/$base"
fi
run "$branch_tree" "$out/branch"

# Errors under 1e-9 differ by rounding alone from build to build.
plain() { sed -E 's/[0-9.]+e-[1-9][0-9]+|\b0(\.0)?e0\b/tiny/g' "$1"; }

code=0
for sweep in pose truth; do
  echo "== $sweep: main ${base:0:9} (<) against the branch (>)"
  diff -b <(plain "$out/$base-$sweep.txt") <(plain "$out/branch-$sweep.txt") || code=1
done
[ "$code" -eq 0 ] && echo "sweeps: equal"
exit "$code"
