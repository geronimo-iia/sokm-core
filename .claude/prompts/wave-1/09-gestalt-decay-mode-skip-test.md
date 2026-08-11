# B9 — `GestaltKernelGraph` with `DecayMode::Skip` Test ✓ DONE

**Status:** Complete.
**Status doc:** `.claude/plans/2026-08-11-gestalt-decay-mode-skip-test-status.md`

**What landed:**
- `decay_mode_skip_leaves_intra_modal_edges_unchanged` in `sokm-multimodal/src/graph.rs`
- Dual-graph design: train identical graphs, compare Skip vs Apply under same inputs — `w_skip >= w_apply` with sanity gap assertion
- Plan's "weights unchanged" framing was wrong — `strengthen` still runs under Skip. Redesigned to comparison test.

444 tests pass.
