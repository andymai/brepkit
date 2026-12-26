#!/usr/bin/env bash
# Compare the pose sweep and the truth audit of this worktree with main's, at
# the commit where the branch left main. Exit 0: equal. Exit 1: lines differ,
# and they are printed. Exit 75: lane.sh yielded. Exit 2: something failed, so
# there is no comparison.
set -Eeuo pipefail
# shellcheck disable=SC2329
stop() {
  [ "$1" -eq 75 ] && exit 75
  echo "sweeps: failed at line $2, nothing compared" >&2
  exit 2
}
trap 'stop $? $LINENO' ERR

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
    LANE_TIMEOUT=10m "$lane" bash -c '
      bin=target/profiling/examples
      "$bin/pose_sweep" > "$1-pose.part" & pose=$!
      "$bin/truth_audit" > "$1-truth.part" & truth=$!
      code=0
      wait "$pose" || { echo "sweeps: pose_sweep failed in $PWD" >&2; code=2; }
      wait "$truth" || { echo "sweeps: truth_audit failed in $PWD" >&2; code=2; }
      exit "$code"' sweeps "$2"
  )
  [ -s "$2-pose.part" ]
  [ -s "$2-truth.part" ]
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
plain() { sed -E 's/[0-9.]+e-[1-9][0-9]+|\b0(\.0)?e0\b/tiny/g' "$1" > "$2"; }

code=0
for sweep in pose truth; do
  echo "== $sweep: main ${base:0:9} (<) against the branch (>)"
  plain "$out/$base-$sweep.txt" "$out/main.plain"
  plain "$out/branch-$sweep.txt" "$out/branch.plain"
  diff -b "$out/main.plain" "$out/branch.plain" || { [ $? -eq 1 ] || exit 2; code=1; }
done
[ "$code" -eq 0 ] && echo "sweeps: equal"
exit "$code"
