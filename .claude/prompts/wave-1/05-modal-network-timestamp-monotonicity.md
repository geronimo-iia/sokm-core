# B5 — `ModalNetwork` Timestamp Monotonicity ✓ DONE

**Status:** Complete. Plan: `.claude/plans/2026-08-11-modal-network-timestamp-monotonicity.md`
**Status doc:** `.claude/plans/2026-08-11-modal-network-timestamp-monotonicity-status.md`

**What landed:**
- Doc comment on `last_event_time` documenting the monotonicity invariant and reset-after-rebuild behaviour
- `tick_backward_event_time_panics_in_debug` test, `#[cfg(debug_assertions)]`-gated
- `debug_assert!` and `last_event_time` update already existed — only doc + test were missing

432 tests pass.
