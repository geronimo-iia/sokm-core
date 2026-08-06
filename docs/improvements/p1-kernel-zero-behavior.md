# Improvement: p1_kernel Zero Behavior

**Status:** Proposed. No plan yet.

## Problem

`KernelConfig::p1_kernel = 0` produces surprising behavior. The extinction check is:

```rust
current_tick.saturating_sub(self.kernels.last_activated(i)) > kernel_cfg.p1_kernel
```

With `p1_kernel = 0`, this becomes `inactivity > 0`. A kernel born at tick 5 and
not activated at tick 6 has inactivity = 1, which is `> 0` — it goes extinct on
the very next tick it is not activated.

The test `newly_born_kernel_not_immediately_extinct` shows that a kernel born at
tick T survives tick T (inactivity = 0, not > 0). But it goes extinct at tick T+1
if not re-activated. This is almost certainly not what a user intends when setting
`p1_kernel: 0`.

`SokmConfig::p1` validates `p1 > 0` (edge inactivity). `KernelConfig::p1_kernel`
has no equivalent validation — `p1_kernel: 0` is accepted silently.

## Goal

Two options:

**Option A — Validate:** Add `p1_kernel > 0` to `KernelConfig::validate()`,
matching the `SokmConfig::p1` constraint. Users who want aggressive extinction
use small values like `1` or `2`.

**Option B — Document:** Add a warning in `KernelConfig::p1_kernel`'s doc comment
explaining that `0` means "extinct after one inactive tick" and is almost never
the intended value. Keep the behavior unchanged.

Preferred: Option A. The behavior at `p1_kernel = 0` is a footgun with no
legitimate use case. Rejecting it at validation time is cleaner than documenting
a footgun.

## Scope

`crates/sokm-kernel/src/config.rs` — `KernelConfig::validate()` and the
`p1_kernel` field doc comment.

## Notes

The existing test `newly_born_kernel_not_immediately_extinct` uses `p1_kernel: 0`
to test the boundary. If Option A is chosen, this test must be updated to use
`p1_kernel: 1` instead — the boundary behavior (inactivity = 0 survives) is
still testable with `p1_kernel: 1` by checking that a kernel activated this tick
is not extinct.
