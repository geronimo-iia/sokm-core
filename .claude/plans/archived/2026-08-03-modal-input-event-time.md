# Fix ModalInput.tick → event_time + ModalityReport timestamp

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rename `ModalInput.tick` → `ModalInput.event_time` and add `event_time: u64` to `ModalityReport` so the composition layer has a self-contained temporal coordinate per tick record.

**Architecture:** Two-field change across 4 files. `ModalInput` and `ModalityReport` are defined in `crates/sokm/src/modality.rs`. Four `Modality` impls consume them: `ConfiguredModality` (sokm-kernel), `EmotionalKernelGraph` + `EmotionalConfiguredModality` (sokm-emotion), `ConfiguredGestaltModality` (sokm-multimodal). Every impl echoes `input.event_time` into its `ModalityReport`. No trait method signatures change. No sokm-rs changes — it has no `ModalInput` usages.

**Branch:** `chore/modal-input-event-time`

---

## File Map

| File | Change |
|------|--------|
| `crates/sokm/src/modality.rs` | Rename `tick` → `event_time` in `ModalInput`; add `event_time: u64` to `ModalityReport` |
| `crates/sokm-kernel/src/modality.rs` | `input.tick` → `input.event_time`; add `event_time` to `ModalityReport` literal |
| `crates/sokm-emotion/src/modality.rs` | Same for two impls (`EmotionalKernelGraph`, `EmotionalConfiguredModality`) |
| `crates/sokm-multimodal/src/modality.rs` | Same for `ConfiguredGestaltModality` + fix 4 `ModalInput { tick: ... }` test literals |

---

### Task 1: Create branch

- [ ] **Step 1: Verify working tree clean**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core status
```
Expected: nothing to commit, on `develop`.

- [ ] **Step 2: Create and checkout branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core checkout -b chore/modal-input-event-time
```

- [ ] **Step 3: Confirm branch**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core branch --show-current
```
Expected: `chore/modal-input-event-time`

---

### Task 2: Update `ModalInput` and `ModalityReport` definitions

**File:** `crates/sokm/src/modality.rs`

- [ ] **Step 1: Rename `tick` → `event_time` in `ModalInput`**

Replace:
```rust
pub struct ModalInput {
    pub class: Option<u32>,
    pub tick: u64,
}
```
with:
```rust
pub struct ModalInput {
    pub class: Option<u32>,
    pub event_time: u64,
}
```

- [ ] **Step 2: Add `event_time` to `ModalityReport`**

Replace:
```rust
pub struct ModalityReport {
    /// Activated kernels with their class labels. Sparse — score > 0.0 only.
    pub activated: Vec<(usize, Option<u32>)>,
    pub grew: bool,
    pub newly_extinct: usize,
}
```
with:
```rust
pub struct ModalityReport {
    /// Activated kernels with their class labels. Sparse — score > 0.0 only.
    pub activated: Vec<(usize, Option<u32>)>,
    pub grew: bool,
    pub newly_extinct: usize,
    /// Echoed from `ModalInput.event_time`. Self-contained record for the composition layer.
    pub event_time: u64,
}
```

- [ ] **Step 3: Update doc comment on `Modality::tick`**

Replace:
```rust
    /// `x` is the input vector. `input` carries tick metadata (class, tick counter).
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;
```
with:
```rust
    /// `x` is the input vector. `input` carries tick metadata (class, event time).
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport;
```

- [ ] **Step 4: Build sokm crate alone — must compile**

```bash
cargo build -p sokm --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors (downstream crates fail — that is expected here).

---

### Task 3: Update `ConfiguredModality` in sokm-kernel

**File:** `crates/sokm-kernel/src/modality.rs`

- [ ] **Step 1: Replace `input.tick` with `input.event_time`**

Replace:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self.graph.tick(
            x,
            input.class,
            input.tick,
            &self.sokm_cfg,
            &self.kernel_cfg,
            DecayMode::Apply,
        );
        let activated = report
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.grew,
            newly_extinct: report.newly_extinct,
        }
    }
```
with:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self.graph.tick(
            x,
            input.class,
            input.event_time,
            &self.sokm_cfg,
            &self.kernel_cfg,
            DecayMode::Apply,
        );
        let activated = report
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.grew,
            newly_extinct: report.newly_extinct,
            event_time: input.event_time,
        }
    }
```

- [ ] **Step 2: Build sokm-kernel — must compile**

```bash
cargo build -p sokm-kernel --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors.

---

### Task 4: Update two impls in sokm-emotion

**File:** `crates/sokm-emotion/src/modality.rs`

Two impls: `EmotionalKernelGraph` (line 21) and `EmotionalConfiguredModality` (line 91).

- [ ] **Step 1: Update `EmotionalKernelGraph` impl**

Replace:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let e_target = [self.cfg.emotion.optimal.e1, self.cfg.emotion.optimal.e2];
        let report = self.tick(x, input.class, e_target, input.tick, DecayMode::Apply);
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
        }
    }
```
with:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let e_target = [self.cfg.emotion.optimal.e1, self.cfg.emotion.optimal.e2];
        let report = self.tick(x, input.class, e_target, input.event_time, DecayMode::Apply);
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
            event_time: input.event_time,
        }
    }
```

- [ ] **Step 2: Update `EmotionalConfiguredModality` impl**

Replace:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self
            .graph
            .tick(x, input.class, self.e_target, input.tick, DecayMode::Apply);
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
        }
    }
```
with:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self
            .graph
            .tick(x, input.class, self.e_target, input.event_time, DecayMode::Apply);
        let activated = report
            .kernel
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, s)| *s > 0.0)
            .map(|(i, _)| (i, self.graph.graph.kernels().class_opt(i)))
            .collect();
        ModalityReport {
            activated,
            grew: report.kernel.grew,
            newly_extinct: report.kernel.newly_extinct,
            event_time: input.event_time,
        }
    }
```

- [ ] **Step 3: Build sokm-emotion — must compile**

```bash
cargo build -p sokm-emotion --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors.

---

### Task 5: Update `ConfiguredGestaltModality` in sokm-multimodal

**File:** `crates/sokm-multimodal/src/modality.rs`

- [ ] **Step 1: Update `tick` impl — `input.tick` → `input.event_time` + add `event_time` to report**

Replace:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self
            .graph
            .tick(x, input.class, input.tick, &self.cfg, DecayMode::Apply);
        let offset = self.graph.modal1.kernel_count();
        let mut activated: Vec<(usize, Option<u32>)> = report
            .modal1
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.modal1.kernels().class_opt(i)))
            .collect();
        activated.extend(
            report
                .modal2
                .scores
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > 0.0)
                .map(|(i, _)| (i + offset, self.graph.modal2.kernels().class_opt(i))),
        );
        ModalityReport {
            activated,
            grew: report.modal1.grew || report.modal2.grew,
            newly_extinct: report.modal1.newly_extinct + report.modal2.newly_extinct,
        }
    }
```
with:
```rust
    fn tick(&mut self, x: &[f64], input: &ModalInput) -> ModalityReport {
        let report = self
            .graph
            .tick(x, input.class, input.event_time, &self.cfg, DecayMode::Apply);
        let offset = self.graph.modal1.kernel_count();
        let mut activated: Vec<(usize, Option<u32>)> = report
            .modal1
            .scores
            .iter()
            .enumerate()
            .filter(|&(_, &s)| s > 0.0)
            .map(|(i, _)| (i, self.graph.modal1.kernels().class_opt(i)))
            .collect();
        activated.extend(
            report
                .modal2
                .scores
                .iter()
                .enumerate()
                .filter(|&(_, &s)| s > 0.0)
                .map(|(i, _)| (i + offset, self.graph.modal2.kernels().class_opt(i))),
        );
        ModalityReport {
            activated,
            grew: report.modal1.grew || report.modal2.grew,
            newly_extinct: report.modal1.newly_extinct + report.modal2.newly_extinct,
            event_time: input.event_time,
        }
    }
```

- [ ] **Step 2: Fix 4 `ModalInput { tick: ... }` struct literals in tests**

In the `#[cfg(test)]` module (lines 116–174), replace all four occurrences of:
```rust
            &ModalInput {
                class: Some(1),
                tick: 0,
            },
```
and (in the `compact_returns_map` test, three occurrences with `tick: t`):
```rust
            &ModalInput {
                class: Some(1),
                tick: t,
            },
```

Rename the field in every `ModalInput { ... }` literal: `tick` → `event_time`. The values stay the same.

After edit, the four literals are:
- `tick_grows_both_modalities`: `ModalInput { class: Some(1), event_time: 0 }`
- `score_returns_nonempty_after_tick`: `ModalInput { class: Some(1), event_time: 0 }`
- `compact_returns_map`: `ModalInput { class: Some(1), event_time: t }` (inside loop)
- `kernel_class_routes_correctly`: `ModalInput { class: Some(1), event_time: 0 }`

- [ ] **Step 3: Build sokm-multimodal — must compile**

```bash
cargo build -p sokm-multimodal --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml 2>&1 | grep "^error"
```
Expected: no errors.

---

### Task 6: Full test suite + commit

- [ ] **Step 1: Run full workspace tests**

```bash
cargo test --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml
```
Expected: 388 passed (baseline before this change), all green.

- [ ] **Step 2: Clippy clean**

```bash
cargo clippy --workspace --manifest-path /Users/geronimo/dev/projects/sokm/sokm-core/Cargo.toml -- -D warnings
```
Expected: no warnings.

- [ ] **Step 3: Verify zero remaining `\.tick\b` usages on ModalInput**

```bash
grep -rn "input\.tick\b" /Users/geronimo/dev/projects/sokm/sokm-core/crates --include="*.rs"
grep -rn "ModalInput {" /Users/geronimo/dev/projects/sokm/sokm-core/crates --include="*.rs"
```
First grep: zero matches.
Second grep: only definition site in `sokm/src/modality.rs` and any remaining test literals (must all use `event_time`).

- [ ] **Step 4: Commit**

```bash
git -C /Users/geronimo/dev/projects/sokm/sokm-core add \
  crates/sokm/src/modality.rs \
  crates/sokm-kernel/src/modality.rs \
  crates/sokm-emotion/src/modality.rs \
  crates/sokm-multimodal/src/modality.rs
git -C /Users/geronimo/dev/projects/sokm/sokm-core commit -m "refactor(sokm): rename ModalInput.tick → event_time, add event_time to ModalityReport"
```

---

## Self-Review

**Spec coverage:**
- [x] `ModalInput.tick` → `ModalInput.event_time` (Task 2)
- [x] `ModalityReport.event_time: u64` added (Task 2)
- [x] All 4 `Modality` impls updated: `ConfiguredModality`, `EmotionalKernelGraph`, `EmotionalConfiguredModality`, `ConfiguredGestaltModality` (Tasks 3–5)
- [x] All `ModalInput { tick: ... }` test literals updated (Task 5 Step 2)
- [x] sokm-rs not touched — has zero `ModalInput` usages (confirmed by grep)
- [x] Single commit (Task 6)

**Not in this plan:** `reconstruct()` on `Modality` trait (explicitly deferred, see `.claude/note-reconstruct-deferred.md`).
