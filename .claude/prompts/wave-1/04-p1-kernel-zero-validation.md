# B4 — `p1_kernel: 0` Validation ✓ DONE

**Status:** Already implemented — no plan needed.

**Verified:** `crates/sokm-kernel/src/config.rs`
- `InvalidP1Kernel` error variant (line 41)
- `p1_kernel == 0` guard in `validate()` (lines 76–78)
- `p1_kernel_zero_is_invalid` test (lines 153–156)