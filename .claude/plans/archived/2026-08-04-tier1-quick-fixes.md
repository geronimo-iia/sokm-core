# Tier 1 Quick Fixes

> **For agentic workers:** Use superpowers:executing-plans. Steps use checkbox (`- [ ]`) syntax.

**Goal:** Apply all small, self-contained fixes identified in the 2026-08-04 review.
No design decisions required. Each step is a targeted edit with a verification gate.

**Branch:** `fix/tier1-quick-fixes`

**Two commits** (split by risk):
- Commit A (tasks 2–5): pure mechanical, zero API risk
- Commit B (tasks 6–8): structural + docs, needs error type changes

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm-kernel/src/lib.rs` | Remove "for direct ECS use" wording |
| `crates/sokm-kernel/src/graph.rs` | `activated_kernel` fallback: `partial_cmp` → `total_cmp` + `debug_assert!` |
| `crates/sokm/src/ops.rs` | `top_n`: `partial_cmp` → `total_cmp` |
| `crates/sokm-multimodal/src/graph.rs` | `recall_from`: `partial_cmp` → `total_cmp` |
| `crates/sokm-multimodal/src/network.rs` | `recall` / `recall_path`: `partial_cmp` → `total_cmp` + `#[derive(Clone)]` on `NetworkTickReport` |
| `crates/sokm-emotion/src/config.rs` | `EmotionalGraphConfig::validate()` delegates to sub-configs + new error variants |
| `docs/algorithm.md` | Mark Eq 4.7 score-product as `[EXTENSION]`; document cross-modal fixed-delta asymmetry |
| `CHANGELOG.md` | Add entries under `[Unreleased]` |

---

## Task 1: Create branch

- [ ] **Step 1: Verify working tree clean**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```

Expected: nothing to commit.

- [ ] **Step 2: Create and checkout branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b fix/tier1-quick-fixes
```

---

## Task 2: Remove "for direct ECS use" wording from `sokm-kernel/src/lib.rs`

The comment names a specific consumer (ECS/Bevy) not part of sokm-core's scope.

- [ ] **Step 1: Edit `crates/sokm-kernel/src/lib.rs`**

Find:
```rust
// Primary surface — re-exported at crate root for direct ECS use
```
Replace with:
```rust
// Primary surface — re-exported at crate root for direct use
```

Find:
```rust
// Convenience wrapper — useful for standalone and tests
```
Replace with:
```rust
// Convenience wrapper
```

- [ ] **Step 2: Verify**

```bash
grep -n "ECS" /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-kernel/src/lib.rs
```
Expected: no output.

---

## Task 3: Fix `activated_kernel` in `sokm-kernel/src/graph.rs`

Step 5 of `KernelGraph::tick` uses `partial_cmp` and falls back to index 0 silently
when all kernels are extinct. Switch to `total_cmp` (consistent with Task 4) and
add a `debug_assert!` to make the narrow-but-reachable fallback visible.

- [ ] **Step 1: Edit `crates/sokm-kernel/src/graph.rs`**

Find (around line 328–332):
```rust
        let activated_kernel = if grew {
            self.kernels.len() - 1
        } else {
            scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(i, _)| i)
                .unwrap_or(0)
        };
```

Replace with:
```rust
        let activated_kernel = if grew {
            self.kernels.len() - 1
        } else {
            let best = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, _)| i);
            debug_assert!(
                best.is_some(),
                "tick called with no kernels — activated_kernel defaults to 0"
            );
            best.unwrap_or(0)
        };
```

- [ ] **Step 2: Verify no `partial_cmp` remains in tick outside tests**

```bash
grep -n "partial_cmp" /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-kernel/src/graph.rs
```
Expected: no output.

---

## Task 4: Replace `partial_cmp` with `total_cmp` in all sort calls

`partial_cmp(...).unwrap_or(Equal)` silently mishandles NaN.
`f64::total_cmp` is stable since Rust 1.62 and gives a deterministic total order.

All three locations confirmed:
- `crates/sokm/src/ops.rs:188`
- `crates/sokm-multimodal/src/graph.rs:212`
- `crates/sokm-multimodal/src/network.rs:180` and `:210`

- [ ] **Step 1: Fix `top_n` in `crates/sokm/src/ops.rs`**

Find:
```rust
    sorted.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
```
Replace with:
```rust
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
```

- [ ] **Step 2: Fix `recall_from` in `crates/sokm-multimodal/src/graph.rs`**

Find:
```rust
        result.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
```
Replace with:
```rust
        result.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
```

- [ ] **Step 3: Fix `recall` and `recall_path` in `crates/sokm-multimodal/src/network.rs`**

Two occurrences (lines 180 and 210). Replace both:
```rust
        result.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
```
and:
```rust
        current.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
```
With `total_cmp` variants respectively:
```rust
        result.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
```
```rust
        current.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
```

- [ ] **Step 4: Verify no `partial_cmp` in sort contexts remains**

```bash
grep -n "partial_cmp" \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm/src/ops.rs \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/graph.rs \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-multimodal/src/network.rs \
  /Users/geronimo/dev/projects/sokm/sokm-core/crates/sokm-kernel/src/graph.rs
```
Expected: no output (doc comments with the word are OK — grep will catch those too,
so manually confirm any hits are in comments only).

---

## Task 5: Add `#[derive(Clone)]` to `NetworkTickReport`

`NetworkTickReport` contains only `Vec` and `usize` fields — all `Clone`.
The struct is `#[non_exhaustive]` so this is a non-breaking addition.

- [ ] **Step 1: Edit `crates/sokm-multimodal/src/network.rs`**

Find:
```rust
#[non_exhaustive]
pub struct NetworkTickReport {
```
Replace with:
```rust
#[derive(Clone)]
#[non_exhaustive]
pub struct NetworkTickReport {
```

---

## Task 5b: Commit A — mechanical fixes

- [ ] **Step 1: Build and test**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -3
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error"
```
Expected: all clean.

- [ ] **Step 2: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-kernel/src/lib.rs \
  crates/sokm-kernel/src/graph.rs \
  crates/sokm/src/ops.rs \
  crates/sokm-multimodal/src/graph.rs \
  crates/sokm-multimodal/src/network.rs
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit \
  -m "fix(sokm): total_cmp sorts, activated_kernel debug_assert, NetworkTickReport Clone"
```

---

## Task 6: Fix `EmotionalGraphConfig::validate()` to delegate to sub-configs

**Current state** (`config.rs:69–71`):
```rust
impl EmotionalGraphConfig {
    pub fn validate(&self) -> Result<(), EmotionConfigError> {
        self.emotion.validate()
    }
}
```

`EmotionConfigError` only has `InvalidLambdaE`, `InvalidThetaE`, `InvalidAlpha` variants.
`SokmConfig::validate()` returns `Result<(), SokmConfigError>`.
`KernelConfig::validate()` returns `Result<(), KernelConfigError>`.

These are different error types — we need two new variants on `EmotionConfigError`
to wrap them. Adding variants to a public enum is technically breaking, but
`EmotionConfigError` is not `#[non_exhaustive]` — add `#[non_exhaustive]` at the
same time to future-proof it.

- [ ] **Step 1: Edit `crates/sokm-emotion/src/config.rs`**

Find:
```rust
#[derive(Debug, thiserror::Error)]
pub enum EmotionConfigError {
    #[error("lambda_e must be in [0, 1], got {0}")]
    InvalidLambdaE(f64),
    #[error("theta_e must be > 0, got {0}")]
    InvalidThetaE(f64),
    #[error("alpha must be >= 0, got {0}")]
    InvalidAlpha(f64),
}
```

Replace with:
```rust
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum EmotionConfigError {
    #[error("lambda_e must be in [0, 1], got {0}")]
    InvalidLambdaE(f64),
    #[error("theta_e must be > 0, got {0}")]
    InvalidThetaE(f64),
    #[error("alpha must be >= 0, got {0}")]
    InvalidAlpha(f64),
    #[error("sokm sub-config invalid: {0}")]
    Sokm(#[from] sokm::SokmConfigError),
    #[error("kernel sub-config invalid: {0}")]
    Kernel(#[from] sokm_kernel::KernelConfigError),
}
```

Find:
```rust
impl EmotionalGraphConfig {
    pub fn validate(&self) -> Result<(), EmotionConfigError> {
        self.emotion.validate()
    }
}
```

Replace with:
```rust
impl EmotionalGraphConfig {
    pub fn validate(&self) -> Result<(), EmotionConfigError> {
        self.sokm.validate()?;
        self.kernel.validate()?;
        self.emotion.validate()?;
        Ok(())
    }
}
```

Note: `?` works here because `SokmConfigError` and `KernelConfigError` implement
`Into<EmotionConfigError>` via the `#[from]` derives above.

- [ ] **Step 2: Add tests in `config.rs` test block**

After the existing tests, add:
```rust
    #[test]
    fn emotional_graph_config_validate_ok_by_default() {
        assert!(EmotionalGraphConfig::default().validate().is_ok());
    }

    #[test]
    fn emotional_graph_config_validate_delegates_to_sokm() {
        let cfg = EmotionalGraphConfig {
            sokm: sokm::SokmConfig { xi: -1.0, ..sokm::SokmConfig::default() },
            ..EmotionalGraphConfig::default()
        };
        assert!(matches!(cfg.validate(), Err(EmotionConfigError::Sokm(_))));
    }

    #[test]
    fn emotional_graph_config_validate_delegates_to_kernel() {
        let cfg = EmotionalGraphConfig {
            kernel: sokm_kernel::KernelConfig { sigma_0: -1.0, ..sokm_kernel::KernelConfig::default() },
            ..EmotionalGraphConfig::default()
        };
        assert!(matches!(cfg.validate(), Err(EmotionConfigError::Kernel(_))));
    }
```

- [ ] **Step 3: Verify `thiserror` supports `#[from]` on these types**

```bash
cargo build -p sokm-emotion --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors. If `SokmConfigError` or `KernelConfigError` don't implement
`std::error::Error`, `#[from]` will fail with a clear message — fix by checking
those types derive `thiserror::Error`.

---

## Task 7: Update `docs/algorithm.md`

- [ ] **Step 1: Mark Eq 4.7 extension in strengthen section**

Find (lines 48–52):
```markdown
## 4. Strengthen [Eqs 4.6–4.7]

Co-activated same-class kernel pairs strengthen their link:
- New edge: `w = w_init`
- Existing: `w += δ · score_a · score_b`, clamped to `w_max`
```

Replace with:
```markdown
## 4. Strengthen [Eqs 4.6–4.7]

Co-activated same-class kernel pairs strengthen their link:
- New edge: `w = w_init`
- Existing: `w += δ · score_a · score_b`, clamped to `w_max` [EXTENSION]

[EXTENSION]: Hoya Eq 4.7 specifies a fixed increment `w += δ`. The implementation
weights by the product of the two activation scores — weakly-activated pairs
strengthen more slowly than fully-activated pairs. Intentional extension beyond Hoya.
```

- [ ] **Step 2: Document cross-modal fixed-delta asymmetry**

Find (lines 224–226):
```markdown
**Cross-modal Hebbian strengthen**: δ added to w_ij when modal1[i] and modal2[j]
co-activate (same class label). First co-activation creates edge at w_init.
[Hoya Eq. 4.7 applied cross-modally] [INFERRED]
```

Replace with:
```markdown
**Cross-modal Hebbian strengthen**: δ added to w_ij when modal1[i] and modal2[j]
co-activate (same class label). First co-activation creates edge at w_init.
[Hoya Eq. 4.7 applied cross-modally] [INFERRED]

**Asymmetry with intra-modal:** Cross-modal uses fixed δ (no score-product weighting).
Intra-modal uses `δ · score_a · score_b` [EXTENSION]. Rationale: cross-modal edges
bind concepts across modalities — the co-occurrence event is the binding signal.
Activation strength is already encoded in each modality's intra-modal graph;
score-product weighting would double-penalize weak cross-modal activations. Intentional.
```

- [ ] **Step 3: Verify surrounding lines were not accidentally clobbered**

```bash
grep -n "Strengthen\|EXTENSION\|Asymmetry\|cross-modal\|score_a" \
  /Users/geronimo/dev/projects/sokm/sokm-core/docs/algorithm.md
```
Expected: the new `[EXTENSION]` annotation on line ~52 and the asymmetry note under
section 11 both appear.

---

## Task 8: Verify Invariant #12 presence and commit B

Invariant #12 (birth-tick emotion lag) was already added in the previous session.
Confirm it's present before committing.

- [ ] **Step 1: Check**

```bash
grep -n "Invariant #12\|birth-tick\|Birth-tick" \
  /Users/geronimo/dev/projects/sokm/sokm-core/docs/invariants.md
```
Expected: at least one match. If absent, add per the content in the prior plan.

- [ ] **Step 2: Build and test**

```bash
cargo build --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | tail -3
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings 2>&1 | grep "^error"
```
Expected: all clean.

- [ ] **Step 3: Commit B**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm-emotion/src/config.rs \
  docs/algorithm.md \
  docs/invariants.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit \
  -m "fix(emotion): validate delegates to sokm/kernel sub-configs; docs: Eq 4.7 EXTENSION, cross-modal asymmetry"
```

---

## Task 9: Update `CHANGELOG.md`

- [ ] **Step 1: Add entries under `[Unreleased]`**

Under `### Fixed`:
```markdown
- `top_n`, `recall_from`, `recall`, `recall_path`: `partial_cmp` → `f64::total_cmp` — deterministic sort, correct NaN handling
- `EmotionalGraphConfig::validate()` now delegates to `SokmConfig::validate()` and `KernelConfig::validate()`
- `KernelGraph::tick`: `activated_kernel` fallback to 0 guarded by `debug_assert!`
```

Under `### Changed`:
```markdown
- `NetworkTickReport` now derives `Clone`
- `EmotionConfigError` is now `#[non_exhaustive]`; added `Sokm` and `Kernel` variants
- `sokm-kernel/src/lib.rs`: removed "for direct ECS use" wording from re-export comments
```

Under `### Documentation`:
```markdown
- `docs/algorithm.md`: Eq 4.7 intra-modal strengthen marked `[EXTENSION]`; cross-modal fixed-delta asymmetry documented
- `docs/invariants.md`: Invariant #12 — birth-tick emotion lag (if not already present)
```

- [ ] **Step 2: Commit changelog**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add CHANGELOG.md
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit -m "chore: update CHANGELOG for tier1 quick fixes"
```
