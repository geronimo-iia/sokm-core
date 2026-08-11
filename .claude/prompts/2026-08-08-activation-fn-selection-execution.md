# Execution Prompt: ActivationFn Selection

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `67da655`). Create `feat/activation-fn-selection` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

The `compact` activation function (`(1−‖x−c‖²/(q·σ²))²`, no `exp()`) already exists in
`crates/sokm-kernel/src/activation.rs` but is never wired into the scoring path.
`KernelConfig` already has `q: f64` (default 2.67). The comment in `growth.rs:24` explicitly
anticipated this change for v0.4+.

## Goal

Add `ActivationFn` enum to `KernelConfig` with two variants: `Gaussian` (default, existing
behaviour) and `Compact` (uses existing `compact()` fn + `KernelConfig::q`). Wire it through
every scoring call site. All existing behaviour unchanged when `activation_fn` is not set
(`Gaussian` is `#[default]`).

Success criteria:
- `cargo test --workspace` passes (all existing tests + 2 new compact tests)
- `cargo clippy --workspace -- -D warnings` clean
- Compact variant selectable via `KernelConfig { activation_fn: ActivationFn::Compact, ..Default::default() }`
- Breaking changes: `compute_scores`, `max_activation`, `KernelGraph::propagate_soft`,
  `GestaltKernelGraph::score` all gain a `&KernelConfig` param

## Plan

Full plan: `.claude/plans/2026-08-08-activation-fn-selection.md`

Key decisions already made and encoded in the plan — do not deviate:

**`should_grow_direct` behaviour note (Task 3 Step 4):**
The new implementation delegates to `compute_scores` so it silently respects `activation_fn`.
This is intentional — growth gating must use the same activation as scoring. Compact kernel
at support boundary scores 0.0 (< theta_k), so boundary growth is suppressed only when
inside support. Different from Gaussian's asymptotic approach. Review this step, don't just
apply it mechanically.

**`GestaltKernelGraph::score` (Task 6 Step 3):**
Add `kernel_cfg: &KernelConfig` param — do NOT add a stored field. The struct is
stateless-config; every method takes cfg at call time. Stored field would create a silent
divergence between construction config and tick config.

**SIMD (Task 4 Step 1):**
For `Compact`, fall back to scalar `compute_scores` inside `compute_scores_simd`. Compact
is pure arithmetic — LLVM auto-vectorises it. No new SIMD batch function needed.

**Hoya equation references:**
`ActivationFn::Compact` doc: use `[Hoya Eq 3.9]` (the polynomial kernel equation).
Eq 3.10 defines the cutoff ratio `q`, not the activation function itself.

## Files Touched

| File | Change |
|------|--------|
| `crates/sokm-kernel/src/config.rs` | Add `ActivationFn` enum + `activation_fn` field to `KernelConfig` |
| `crates/sokm-kernel/src/growth.rs` | `compute_scores`, `max_activation`, `should_grow_direct` gain `cfg` param |
| `crates/sokm-kernel/src/graph.rs` | `compute_scores_simd`, `tick`, `propagate`, `propagate_soft` updated; test callers of `propagate_soft` updated |
| `crates/sokm-kernel/src/query.rs` | `best_match` passes `kernel_cfg` to `compute_scores` |
| `crates/sokm-kernel/src/modality.rs` | `ConfiguredModality::score()` uses `&self.kernel_cfg` |
| `crates/sokm-kernel/src/lib.rs` | Re-export `ActivationFn` |
| `crates/sokm-emotion/src/graph.rs` | `EmotionalKernelGraph::max_activation` and `propagate_soft` callers updated |
| `crates/sokm-emotion/src/modality.rs` | `EmotionalKernelGraph Modality::score()` uses `&self.cfg.kernel` |
| `crates/sokm-multimodal/src/graph.rs` | `GestaltKernelGraph::score` gains `kernel_cfg` param; `recall_from` passes `&cfg.kernel` |
| `crates/sokm-multimodal/src/modality.rs` | `ConfiguredGestaltModality::score()` calls `self.graph.score(x, &self.cfg.kernel)` |
| `crates/sokm-kernel/examples/category_formation.rs` | Update `compute_scores` call |
| `crates/sokm-kernel/benches/kernel.rs` | Update `compute_scores` call(s) |
| `CHANGELOG.md` | Document added + breaking changes |

## Commit

Single commit after all tasks complete:

```
feat(kernel): add ActivationFn selection — Gaussian (default) or Compact (no exp())
```

Stage exactly the files listed above (see Task 8 Step 6 in the plan for the full `git add` list).

## Skills to Invoke

- `superpowers:executing-plans` — execute the plan task-by-task with checkpoints

## Status Doc

After all tasks complete, write:
`.claude/plans/2026-08-08-activation-fn-selection-status.md`

Include:
- Tasks completed vs skipped
- Any deviations from plan and why
- Final test count
- Commit SHA
