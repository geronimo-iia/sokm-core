# Status: rename-aos-to-default

**Plan:** `.claude/plans/2026-07-29-rename-aos-to-default.md`
**Date:** 2026-07-29
**Outcome:** Complete, no deviations.

## Task 1 — Source rename

Completed. All occurrences of `AosKernelStore` → `DefaultKernelStore` and
`AosKernelGraph` → `DefaultKernelGraph` replaced across:
- `src/store.rs` — struct def, impl blocks, 12 test fn renames (`aos_*` → `default_*`), doc comment updated
- `src/graph.rs` — default type param, type alias, import
- `src/lib.rs` — pub use exports
- `src/growth.rs`, `src/query.rs`, `src/stm.rs` — test imports and helper fn return types
- `benches/kernel.rs` — `make_kernels` return type and import
- `examples/profile_gaussian.rs` — import and usage

228 tests pass. Stale-check grep returned zero matches.

Commit: `refactor(kernel): rename AosKernelStore/Graph to DefaultKernelStore/Graph`

## Task 2 — Docs

Completed:
- `crates/sokm-kernel/README.md` — removed `Aos` prefix paragraph, updated usage example, API table, design notes
- `docs/decisions/README.md` — table entry updated
- `docs/decisions/0.1.0/aos-kernel-store.md` → renamed to `default-kernel-store.md`, content updated
- `AGENTS.md` — contained no `AosKernelStore` references (nothing to change)

Final checks: `cargo test` 228 pass, `cargo doc` clean, `cargo clippy` no issues.

Commit: `docs: update all references AosKernelStore/Graph → DefaultKernelStore/Graph`

## Deviations

None.