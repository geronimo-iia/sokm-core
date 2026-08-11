# B2 — `GestaltKernelGraph` Field Encapsulation ✓ DONE

**Status:** Complete (2026-08-11, inline — no plan file needed).

**What was done:**
- `modal1`, `modal2`, `cross` were already `pub(crate)` — no change needed
- `dim1`, `dim2` changed from `pub` to `pub(crate)`
- Added `pub fn dim1(&self) -> usize` and `pub fn dim2(&self) -> usize` accessors
- Fixed inline comments: replaced "no invariant to protect" with the actual invariant (`== centroid dimension of every modalN kernel`)
- No external callers of `.dim1` / `.dim2` existed — verified by grep across all crates

**430 tests pass.** No breaking changes to external API (accessors added before field visibility tightened).
