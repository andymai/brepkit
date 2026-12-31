---
name: module-map
description: Use when you need to find which source file in a brepkit crate does a given job, or when you add, move, split or rename a source file and its row in the map must change. One table per crate, from task to file.
---

# Module Map

One file per crate, so that you load only the crate you work in. Each has one table, from
task to file, with paths relative to the crate's `src/`.

| Layer | Crates |
|-------|--------|
| L0 | [math](math.md) |
| L1 | [geometry](geometry.md), [topology](topology.md) |
| L2 | [algo](algo.md), [blend](blend.md), [check](check.md), [heal](heal.md), [offset](offset.md), [sketch](sketch.md) |
| L3 | [operations](operations.md), [io](io.md) |
| L4 | [render](render.md), [wasm](wasm.md) (with `crates/wasm-macros/`) |

What each layer may depend on is in CLAUDE.md, "Layer dependency rules". Where new code
goes is in the `layer-boundaries` skill.

## Keeping it current

- When you add a source file, add a row to its crate's table. When you move, split or
  delete one, fix the row.
- `./scripts/check-doc-paths.sh` fails on a `.rs` path that no longer exists. It does not
  report a file that has no row, and some files have none: list `crates/<crate>/src/` if
  the table does not answer.
