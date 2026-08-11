# Decision: DefaultKernelStore::touch() uses high-water mark semantics

**Date:** 2026-08-11
**Status:** Accepted

## Context

`DefaultKernelStore::touch(i, tick)` sets `kernels[i].last_activated = tick`. When called with
a tick value lower than the current `last_activated` (non-monotonic replay, backward-time tick),
it would decrease `last_activated`. Downstream, `prune_inactive` computes
`current_tick - last_activated > p1_kernel`, so a decreased `last_activated` could trigger
spurious extinction of live kernels on the next forward tick.

The fix is one line: `if tick > self.kernels[i].last_activated { ... }`.

## Decision

`DefaultKernelStore::touch` uses high-water mark semantics: `last_activated` only advances
forward. Non-monotonic ticks are silently ignored.

The `KernelStore` trait docstring updated:
> "High-water mark — only advances forward. Non-monotonic ticks are silently ignored."

Two tests pin the invariant:
- `touch_does_not_decrease_last_activated` (unit, `store.rs`) — backward tick leaves value at
  previous high-water mark
- `backward_time_does_not_extinguish_live_kernel` (integration, `graph.rs`) — tick 10 → 5 → 11
  sequence: kernel survives tick 11 with `p1_kernel = Some(5)`

## Consequences

No breaking change — `touch` signature unchanged. Behavior change only for callers who relied
on backward-tick resetting `last_activated`, which was undocumented and incorrect.

## Alternatives rejected

**Reject backward ticks with an error:** would require changing the `KernelStore` trait
signature from `fn touch(&mut self, i: usize, tick: u64)` to `fn touch(...) -> Result<...>`.
Too invasive for a correctness fix. Silent ignore is the right default for an internal
bookkeeping update.
