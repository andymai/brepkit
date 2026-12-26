# issue-loop reference

Read the section that a step in [SKILL.md](SKILL.md) names. `lane.sh` and `sweeps.sh` are the
scripts in this folder. Neither is on the PATH, so write the full path to the copy in the main
checkout. That copy also works from a brepjs worktree and from an old branch.

## State file template

`.claude/issue-loop-state.md` in the main checkout. Keep it under 80 lines. Delete a closed
root from it, because GitHub holds that record. Set `Last digest` to today when you make it.

```markdown
# Issue loop state
Triage: not done
Last digest: YYYY-MM-DD
Engine PRs since bump: 0
Bump held until: none
Dry iterations: 0
Retried: none

## Current root
Issues:
Branch and worktree:
Phase: probe | reproduce | diagnose | fix | gate | ready for PR
Strikes: 0
Mechanism so far:
Refuted:
Next step:

## Open loop PRs
| PR | Issues | Head SHA checked | Review round | Waits for |

## Roots found (issues that share one mechanism)
## Parked branches (branch, issues it covers, what main does not have)
## Needs Andy
## Totals since the last digest: closed, merged, parked, filed
```

## First run

1. Make the labels. `--force` updates a label that exists:

   ```bash
   gh label create fault:wrong-result     --force -c B60205 -d "The call succeeds and the output is wrong"
   gh label create fault:hang-regression  --force -c D93F0B -d "Does not finish, panics, or worked in an earlier release"
   gh label create fault:refusal          --force -c FBCA04 -d "An error or a mesh fallback where a right solid exists"
   gh label create fault:slow             --force -c 0E8A16 -d "A right result that takes too long"
   gh label create fault:unproven         --force -c C5DEF5 -d "A proof gap that no failing model shows"
   gh label create loop:pr                --force -c 1D76DB -d "Opened by the issue loop, which can merge it"
   gh label create loop:parked            --force -c BFD4F2 -d "Three passes with no new mechanism; the findings are in a comment"
   gh label create loop:needs-andy        --force -c 5319E7 -d "Waits for a decision by Andy"
   ```

   Make `loop:pr` in brepjs too, with `-R andymai/brepjs`.

2. Read the full body and all comments of each open issue. Add one `fault:` label from the
   table in step 3 of SKILL.md. If two ranks fit, use the higher one. Do not build anything
   in this step.
3. Write the groups that share one mechanism under "Roots found".
4. Under "Parked branches", list each worktree that has commits or edits that main does not
   have, with the issues that it covers. Add each local branch that never had a PR
   (`gh pr list --state all --head <branch>` prints nothing) and that names one of the open
   issues. Read them only. Do not discard an uncommitted edit.
5. Make the brepjs worktree ("Run brepjs on a local kernel"), and run its whole project on the
   newest published kernel: `npm install --no-save brepkit-wasm@latest`. For each group in
   `tests/knownFailures/brepkit.json` that still fails and has no open issue, reopen its
   issue or file one, and label it. For each open issue that names a brepjs example or a `4.x`
   version, compare its claim with this run.
6. Set `Triage: done`. If the lane yielded in item 5, leave `not done` and write the item to
   resume at.

Gate: `gh issue list --state open --limit 300 --json number,labels --jq '[.[] | select([.labels[].name | startswith("fault:")] | any | not)] | length'`
prints 0.

## Probe (an issue with no failing model)

The question is: can a realistic input reach this fault through a public call?

1. Read the code that the issue names. Write down the condition that starts the fault.
2. Write one test that drives at most 20 realistic inputs at that condition, in three poses.
   Put a temporary print at the suspect line, and make sure that it fires.
3. Compare each result with a closed form, or with the ladder in the `solid-verification`
   skill. A result that is only valid is not proof that it is right.

| Result | Do this |
|---|---|
| An input fails | Add the numbers to the issue, change the label to the rank that fits, and go to step 5 of SKILL.md |
| The line fires, and all results are right | Close as not planned |
| The line never fires, and you can name the guard that stops it (`file:line`) | Close as not planned |
| The line never fires, and you cannot say why | Comment what you tried. Add `loop:parked`, and go to step 3 of SKILL.md |

A close as not planned needs a comment first. The comment has the public calls, the ranges of
the inputs, how many ran, and the results. It also has the guard, if there is one, and the new
fact that would reopen the issue. Then run `gh issue close <N> --reason "not planned"`.

- Good: "I drove `boolean` with 18 spline prisms (sizes 1 to 200, weights 1 to 1e3) in 3
  poses. The search at `edge_splitting.rs:<line>` ran 54 times, and each volume is within
  1e-9 of its closed form. Reopen this with a model that misses its split point."
- Bad: "This is theoretical and unlikely, so I am closing it."

## Speed

1. Take the bench that runs the changed path from the table in the `profiling` skill.
2. Run `git merge-base HEAD origin/main` in the branch's worktree. Check out that commit with
   `--detach` in the worktree `.worktrees/loop-bench`, and make the worktree if it does not
   exist. Do not use `loop-main`, because `sweeps.sh` moves it.
3. Run the bench in the order main, branch, main, branch. Use one lane command at a time:
   `lane.sh cargo bench --profile profiling -p brepkit-operations --bench <file> -- "<filter>"`.
4. The branch is slower than the limit when both of its medians are more than 5% above both
   medians of main. If the runs of one version differ by more than 5%, run the four again.
5. Put the four medians in the PR body.

## Park

1. Comment on the issue with the repro and the facts that you traced (with `file:line`). Add
   each refuted idea with the run that refuted it, and the next step.
2. Add the label `loop:parked`.
3. Commit the work on the branch as `wip`, without a PR. Revert the instrumentation first.
4. Run `cargo clean` in the worktree. Move the root to "Parked branches" in the state file.

## Terminal case

A case is terminal only when a right solid needs a component that brepkit does not have. All
of these must be true:

1. You can name the component, and you traced why each known path to a right solid needs it.
2. A fresh `team:reviewer` agent got the claim with the order to refute it, and it failed.
3. The kernel refuses the input. It does not return a wrong solid.

Then add one line under "TERMINAL" in the `roadmap` skill. Comment the trace on the issue, and
close it as not planned. "It is hard" and "it needs a longer session" are not terminal. Those
cases are parked.

## Hand over a decision

1. Comment on the issue with the decision in one sentence. Give two or three options and what
   each one breaks. Recommend one, with one reason.
2. Add the label `loop:needs-andy`. In the state file, move the root from "Current root" to
   "Needs Andy", with its phase, its branch, and the URL of your comment.
3. Send one push notification. Then take the next root. Do not wait.

Your comments use Andy's account. So a comment is an answer only if it is later than your
comment and the loop did not post it. When Andy answers there or in the session, remove the
label. Move the root back to "Current root" when no other root is there.

## Run brepjs on a local kernel

Use one brepjs worktree, and never the main brepjs checkout. Fetch first.

- It does not exist: `git -C ~/Git/brepjs worktree add --detach .worktrees/brepkit-loop origin/main`.
- It exists: run `git checkout --detach origin/main` in it.

Then run `npm ci`. Follow "Testing a local kernel in a JS consumer" in the `wasm-bindings`
skill, with one change: point the alias at `crates/wasm/pkg/` in the worktree of your branch,
not in the main checkout. Make sure that the tests loaded your build: compare the md5 of the
`.wasm` file, or call a function that only your build has. Revert the alias after the run.

- One example: `lane.sh npx vitest run --project brepkit <file> -t "<test name>"`.
- The whole project: add `--maxWorkers 3 --reporter=json --outputFile=report.json`, and then
  run `npx tsx scripts/checkKernelBaseline.ts brepkit report.json`. Run it in the background.
  If a test hangs a worker at 100% CPU, stop that process by its PID.

If the kernel is right and the adapter is wrong, file the issue in brepjs and fix it there.

## brepjs bump

1. Follow hops 3 and 4 of the `release-flow` skill in a brepjs worktree on a new branch.
   Bump only to a version that contains the fix.
2. The lockfile diff must touch only the `brepkit-wasm` entry. If `npm install` changes other
   entries, restore the lockfile and edit four lines by hand. They are the pin in the root
   `devDependencies`, and the version, URL, and integrity of `node_modules/brepkit-wasm`. Then
   run `npm ci`.
3. Run the whole brepkit project and the baseline check on the package from npm. Use the
   commands of the section above, but without the alias. Make sure that
   `node_modules/brepkit-wasm/package.json` has the new version.

   | The check reports | Do this |
   |---|---|
   | Only listed tests that pass now | Run the check again with `--update`. Commit the list when its diff has only removed tests, because `--update` also adds each new failure |
   | A new failure that passes in a second run | It is not stable. Name it in the PR body |
   | A new failure that a kernel call reproduces | File it, and label it by the table in step 3 of SKILL.md. Make it the next root. Do not add it to the list. Write the release with the fix in `Bump held until` |
   | A new failure, but the kernel call is right | The adapter or the test is wrong. Fix it in the bump PR |

4. Open the PR as step 7 of SKILL.md says, with the label `loop:pr` and a row in the table.
   Put `Closes <owner>/<repo>#N` in its body for each issue that the bump fixes, with the repo
   that holds the issue. An issue that came from brepjs can be in either repo.
5. Use the merge gate in step 7 of SKILL.md. In brepjs, the required check is `ci-pass`.
6. After the merge, set `Engine PRs since bump` to 0 and `Bump held until` to `none`.

## Daily digest

Print this in the session, and set `Last digest` to today:

```
Issue loop, <date>
Closed: <count> (<n> fixed, <n> not planned). Filed: <count>. Open: <count>.
Merged: <PR numbers, each with a few words>
Parked: <issues, each with the reason>
Needs you: <issues, each with the decision>, or "nothing"
Next: <the next root>
```

Then reset the totals in the state file.
