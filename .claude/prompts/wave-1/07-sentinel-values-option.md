# B7 — Sentinel Values → `Option<T>` ✓ DONE

**Status:** Complete. Plan: `.claude/plans/2026-08-11-sentinel-values-option.md`
**Status doc:** `.claude/plans/2026-08-11-sentinel-values-option-status.md`

**What landed (5 commits):**
- `KernelConfig::p1_kernel: u64` → `Option<u64>`
- `KernelConfig::label_inherit_threshold: u32` → `Option<u32>`
- `CrossSokmConfig::p1: u64` → `Option<u64>`
- All call sites updated; `CrossStore::prune_inactive(p1: u64)` internal signature unchanged, callers guard with `if let Some(p1)`

443 tests pass, no deviations.
