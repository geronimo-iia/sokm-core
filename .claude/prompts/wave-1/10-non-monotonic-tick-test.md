# B10 — Non-Monotonic `current_tick` ✓ DONE

**Status:** Complete.
**Status doc:** `.claude/plans/2026-08-11-non-monotonic-tick-test-status.md`

**What landed (3 commits):**
- `DefaultKernelStore::touch` → high-water mark (`if tick > last_activated`)
- `KernelStore` trait docstring updated
- `touch_does_not_decrease_last_activated` unit test in `store.rs`
- `backward_time_does_not_extinguish_live_kernel` integration test in `graph.rs`

Note: B10 evolved from "document accepted behavior" to an actual fix (high-water mark semantics). No deviations from plan.

445 tests pass.
