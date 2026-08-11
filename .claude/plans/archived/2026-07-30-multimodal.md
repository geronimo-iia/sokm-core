# sokm-multimodal Integration Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Integrate sokm-multimodal (Gestalt K³ cross-modal memory) from sokm-rs into sokm-core as a new `crates/sokm-multimodal/` member, targeting v0.3.0.

**Architecture:** Copy the four source files as-is; rewire workspace deps to sokm-core's existing `[workspace.dependencies]`; rename `AosGestaltGraph` → `DefaultGestaltGraph` for naming consistency with `DefaultKernelStore`/`DefaultEmotionalGraph`; then update all docs. No new logic — verbatim copy with cosmetic rename.

**Tech Stack:** Rust stable 1.95+, sokm + sokm-kernel workspace deps, thiserror 2, serde optional.

---

## Verdict for sokm-core integration

**Recommendation: integrate, beta label.**

Strengths:
- Clean API: `GestaltKernelGraph<S1, S2, K1, K2>` generic over all four stores; `AosGestaltGraph` type alias for zero-boilerplate use
- Full Hebbian loop: strengthen, decay (`xi`), prune-by-weight (`min_weight`), prune-by-inactivity (`p1`)
- Both recall directions: `recall_from_modal1` and `recall_from_modal2`
- `compact()` reindexes cross edges in lockstep with `KernelGraph::compact_with_map`
- serde feature optional and composes correctly
- 30+ unit tests covering all edge cases (boundary conditions, class-match gating, inactivity pruning)

Limitations (see `.claude/` notes):
- `CrossEdgeStore::sources()` is O(E) full scan — no reverse index. Confirmed at cross.rs:108–114. Hurts at scale for `recall_from_modal2` and `cross_propagate_soft_reverse`.
- No criterion benchmarks; no validation beyond toy inputs (2D, <20 kernels).
- Cross-modal propagation is `[INFERRED]` — Hoya Eqs 4.1, 4.3, 4.7 applied cross-modally, not a verbatim Hoya theorem.

Ship as beta. Add benchmarks and O(E) note to AGENTS.md before v1.0 claim.

---

## File structure

**Create:**
- `crates/sokm-multimodal/Cargo.toml`
- `crates/sokm-multimodal/src/lib.rs`
- `crates/sokm-multimodal/src/config.rs`
- `crates/sokm-multimodal/src/cross.rs`
- `crates/sokm-multimodal/src/graph.rs`

**Modify:**
- `Cargo.toml` (workspace) — add member + workspace dep
- `AGENTS.md` — multimodal layer entry
- `CONTRIBUTING.md` — crate map row, feature flags table, publish order
- `docs/algorithm.md` — Gestalt K³ section
- `docs/invariants.md` — cross-modal invariants

**Create:**
- `docs/decisions/0.3.0/multimodal-integration.md`
- `CHANGELOG.md` — [0.3.0] section

---

### Task 1: Create branch and copy crate

**Files:**
- Create: `crates/sokm-multimodal/Cargo.toml`
- Create: `crates/sokm-multimodal/src/lib.rs`
- Create: `crates/sokm-multimodal/src/config.rs`
- Create: `crates/sokm-multimodal/src/cross.rs`
- Create: `crates/sokm-multimodal/src/graph.rs`
- Modify: `Cargo.toml`

Source: `/Users/geronimo/dev/projects/sokm/sokm-rs/crates/sokm-multimodal/`

- [ ] **Step 1: Create branch**

```bash
git checkout main
git pull
git checkout -b feat/multimodal
```

- [ ] **Step 2: Create crate directory**

```bash
mkdir -p crates/sokm-multimodal/src
```

- [ ] **Step 3: Create Cargo.toml**

```toml
[package]
name              = "sokm-multimodal"
description       = "SOKM multi-modal associative memory: Gestalt K³ cross-modal learning [Hoya Eqs. 4.1, 4.3, 4.7 — INFERRED cross-modal extension]"
version.workspace = true
edition.workspace = true
rust-version.workspace = true
license.workspace = true
repository.workspace = true
homepage.workspace = true

[dependencies]
sokm        = { workspace = true }
sokm-kernel = { workspace = true }
thiserror   = { workspace = true }

[dev-dependencies]
serde_json  = { workspace = true }
rmp-serde   = { workspace = true }

[features]
default = []
serde   = ["dep:serde", "dep:rmp-serde", "sokm-kernel/serde", "sokm/serde"]
simd    = ["sokm-kernel/simd"]

[dependencies.serde]
workspace = true
optional  = true

[dependencies.rmp-serde]
workspace = true
optional  = true
```

- [ ] **Step 4: Copy source files verbatim from sokm-rs**

Copy these four files exactly:
- `sokm-rs/crates/sokm-multimodal/src/lib.rs` → `crates/sokm-multimodal/src/lib.rs`
- `sokm-rs/crates/sokm-multimodal/src/config.rs` → `crates/sokm-multimodal/src/config.rs`
- `sokm-rs/crates/sokm-multimodal/src/cross.rs` → `crates/sokm-multimodal/src/cross.rs`
- `sokm-rs/crates/sokm-multimodal/src/graph.rs` → `crates/sokm-multimodal/src/graph.rs`

```bash
cp /Users/geronimo/dev/projects/sokm/sokm-rs/crates/sokm-multimodal/src/lib.rs    crates/sokm-multimodal/src/lib.rs
cp /Users/geronimo/dev/projects/sokm/sokm-rs/crates/sokm-multimodal/src/config.rs crates/sokm-multimodal/src/config.rs
cp /Users/geronimo/dev/projects/sokm/sokm-rs/crates/sokm-multimodal/src/cross.rs  crates/sokm-multimodal/src/cross.rs
cp /Users/geronimo/dev/projects/sokm/sokm-rs/crates/sokm-multimodal/src/graph.rs  crates/sokm-multimodal/src/graph.rs
```

- [ ] **Step 5: Add member and workspace dep to Cargo.toml**

In `Cargo.toml` (workspace root), add to `[workspace]` members:
```toml
members = [
  "crates/sokm",
  "crates/sokm-kernel",
  "crates/sokm-emotion",
  "crates/sokm-multimodal",
]
```

Add to `[workspace.dependencies]`:
```toml
sokm-multimodal = { path = "crates/sokm-multimodal", version = "0.3.0" }
```

Also bump workspace version to `0.3.0`:
```toml
[workspace.package]
version = "0.3.0"
```

And update the existing dep versions to 0.3.0:
```toml
sokm        = { path = "crates/sokm",        version = "0.3.0" }
sokm-kernel = { path = "crates/sokm-kernel", version = "0.3.0" }
sokm-emotion= { path = "crates/sokm-emotion",version = "0.3.0" }
```

- [ ] **Step 6: Verify build**

```bash
cargo build -p sokm-multimodal
```

Expected: compiles clean.

- [ ] **Step 7: Run tests**

```bash
cargo test -p sokm-multimodal
```

Expected: all ~30 tests pass.

- [ ] **Step 8: Commit**

```bash
git add crates/sokm-multimodal/ Cargo.toml Cargo.lock
git commit -m "feat(multimodal): add sokm-multimodal crate — Gestalt K³ cross-modal memory"
```

---

### Task 2: Rename AosGestaltGraph → DefaultGestaltGraph

**Files:**
- Modify: `crates/sokm-multimodal/src/graph.rs`
- Modify: `crates/sokm-multimodal/src/lib.rs`

Naming convention in sokm-core: `DefaultKernelStore`, `DefaultEmotionalGraph` → `DefaultGestaltGraph`.

- [ ] **Step 1: Replace in graph.rs**

In `crates/sokm-multimodal/src/graph.rs`, change line 196:
```rust
// Before:
pub type AosGestaltGraph = GestaltKernelGraph<
    HashEdgeStore<usize>,
    HashEdgeStore<usize>,
    DefaultKernelStore,
    DefaultKernelStore,
>;

impl Default for AosGestaltGraph {
```

```rust
// After:
pub type DefaultGestaltGraph = GestaltKernelGraph<
    HashEdgeStore<usize>,
    HashEdgeStore<usize>,
    DefaultKernelStore,
    DefaultKernelStore,
>;

impl Default for DefaultGestaltGraph {
```

Also replace all occurrences of `AosGestaltGraph` in the test module (lines 222–699) with `DefaultGestaltGraph`.

- [ ] **Step 2: Replace in lib.rs**

In `crates/sokm-multimodal/src/lib.rs`, update the re-export:
```rust
// Before:
pub use graph::{AosGestaltGraph, GestaltKernelGraph, GestaltTickReport};
// After:
pub use graph::{DefaultGestaltGraph, GestaltKernelGraph, GestaltTickReport};
```

- [ ] **Step 3: Verify**

```bash
cargo test -p sokm-multimodal
```

Expected: all tests pass, no `AosGestaltGraph` references remain:
```bash
grep -r "AosGestaltGraph" crates/sokm-multimodal/
```
Expected: no output.

- [ ] **Step 4: Commit**

```bash
git add crates/sokm-multimodal/src/graph.rs crates/sokm-multimodal/src/lib.rs
git commit -m "refactor(multimodal): rename AosGestaltGraph to DefaultGestaltGraph"
```

---

### Task 3: Update AGENTS.md

**Files:**
- Modify: `AGENTS.md`

- [ ] **Step 1: Add multimodal layer entry**

Read current AGENTS.md, then add sokm-multimodal after the sokm-emotion section. The entry must cover:

```markdown
### sokm-multimodal

Gestalt K³ cross-modal associative memory. Two modalities coupled via a directed bipartite
cross-edge store. \[INFERRED\] — Hoya Eqs. 4.1, 4.3, 4.7 applied cross-modally.

**Main struct:** `GestaltKernelGraph<S1, S2, K1, K2>` — generic over both edge stores and both
kernel stores. `DefaultGestaltGraph` = concrete alias with `HashEdgeStore<usize>` + `DefaultKernelStore`.

**Config:** `GestaltConfig { sokm: SokmConfig, kernel: KernelConfig, cross: CrossSokmConfig }`.
`CrossSokmConfig` controls: `gamma` (propagation attenuation), `delta` (Hebbian increment),
`w_init`/`w_max` (edge weight bounds), `xi` (decay per tick), `p1` (inactivity extinction),
`require_class_match` (default true).

**Tick sequence:** `modal1.tick` → `modal2.tick` → score both → cross `strengthen` →
`scale_all` (decay) → `prune_below` (weight) → `prune_inactive` (inactivity).

**Recall:** `recall_from_modal1(x1)` → modal2 activations via `cross_propagate_soft`.
`recall_from_modal2(x2)` → modal1 activations via `cross_propagate_soft_reverse` (O(E) scan).

**Commit scope:** `feat(multimodal):`, `fix(multimodal):`, `refactor(multimodal):`.

**Known limitation:** `CrossEdgeStore::sources()` is O(E) full scan — no reverse index.
Acceptable at current scale. See `.claude/note-sources-o-e-reverse-scan.md`.
```

- [ ] **Step 2: Commit**

```bash
git add AGENTS.md
git commit -m "docs: add sokm-multimodal entry to AGENTS.md"
```

---

### Task 4: Update CONTRIBUTING.md

**Files:**
- Modify: `CONTRIBUTING.md`

Three sections need updating: crate map, feature flags, publish order.

- [ ] **Step 1: Crate map — add sokm-multimodal row**

In the `## Crate map` table:
```markdown
| `sokm-multimodal` | Gestalt K³ — two modalities coupled via cross-edge store |
```

- [ ] **Step 2: Feature flags — add sokm-multimodal rows**

```markdown
| `serde` | `sokm-multimodal` | `Serialize`/`Deserialize` on all public types | off |
| `simd`  | `sokm-multimodal` | Delegates to `sokm-kernel/simd` | off |
```

- [ ] **Step 3: Publish order — update**

In `## Release process → Tagging and publishing`:

```markdown
Publish order follows the dependency graph: `sokm` → `sokm-kernel` → `sokm-emotion` → `sokm-multimodal`.
```

Also update the `cargo update` line:
```bash
cargo update -p sokm -p sokm-kernel -p sokm-emotion -p sokm-multimodal
```

- [ ] **Step 4: Dry-run checklist line — update**

```markdown
- [ ] Dry-run publish: `cargo release --dry-run` (publishes `sokm` → `sokm-kernel` → `sokm-emotion` → `sokm-multimodal`)
```

- [ ] **Step 5: Commit**

```bash
git add CONTRIBUTING.md
git commit -m "docs: update CONTRIBUTING.md for sokm-multimodal"
```

---

### Task 5: Update docs/algorithm.md and docs/invariants.md

**Files:**
- Modify: `docs/algorithm.md`
- Modify: `docs/invariants.md`
- Create: `docs/decisions/0.3.0/multimodal-integration.md`

- [ ] **Step 1: Read existing docs**

Read `docs/algorithm.md` and `docs/invariants.md` to find insertion points.

- [ ] **Step 2: Add Gestalt K³ section to docs/algorithm.md**

Add after the emotion equations section:

```markdown
## Gestalt K³ — Cross-modal equations \[INFERRED\]

Cross-modal propagation extends Hoya Eqs. 4.1, 4.3, 4.7 across modality boundaries.
Not a verbatim Hoya theorem — labelled \[INFERRED\].

**Cross-modal soft propagation** (modal1 → modal2):
`modal2[j] += γ · w_ij · score_i`  for all i where score_i > 0.
[Hoya Eq. 4.3 applied cross-modally] \[INFERRED\]

**Cross-modal Hebbian strengthen**: δ added to w_ij when modal1[i] and modal2[j]
co-activate (same class label). First co-activation creates edge at w_init.
[Hoya Eq. 4.7 applied cross-modally] \[INFERRED\]

**Cross-modal decay**: all edge weights multiplied by `exp(-ξ)` each tick.
[Hoya Eq. 4.1 applied cross-modally] \[INFERRED\]

**Inactivity pruning**: edge (i,j) removed if `current_tick - last_active > p1`.
[Hoya Rule 3] \[INFERRED\]
```

- [ ] **Step 3: Add cross-modal invariants to docs/invariants.md**

Add cross-modal invariants:

```markdown
## Cross-modal invariants (sokm-multimodal)

**#8** `cross.edge_count()` equals `weights.len()` in `CrossEdgeStore` at all times.
Edges exist iff `weight > 0.0`. `set(i, j, 0.0)` removes the entry.

**#9** After `compact()`, no cross edge references an extinct kernel index.
`reindex` is called with both compact maps; edges with `None` in either map are dropped.

**#10** `touch(i, j, tick)` is a no-op when edge (i, j) has no weight entry.
Never creates a phantom tick entry for a non-existent edge.
```

- [ ] **Step 4: Create decision doc**

Create `docs/decisions/0.3.0/multimodal-integration.md`:

```markdown
# Decision: integrate sokm-multimodal into sokm-core

**Date:** 2026-07-30
**Status:** accepted

## Context

sokm-multimodal exists in a separate unpublished repository. It implements Gestalt K³ —
two SOKM modalities coupled via a directed bipartite cross-edge store. The implementation
follows Hoya Eqs. 4.1, 4.3, 4.7 applied cross-modally (\[INFERRED\] — not verbatim Hoya).

## Decision

Copy the crate as-is into sokm-core. No logic changes. Rename `AosGestaltGraph` →
`DefaultGestaltGraph` for naming consistency.

## Limitations acknowledged at integration time

- `CrossEdgeStore::sources()` is O(E) full scan. Acceptable at current scale.
  See `.claude/note-sources-o-e-reverse-scan.md`.
- No benchmarks at scale. See `.claude/note-no-benchmark-no-large-scale.md`.

## Consequences

- sokm-core now has a cross-modal memory primitive.
- v0.3.0 bumps workspace version for all four crates.
- Publish order: `sokm` → `sokm-kernel` → `sokm-emotion` → `sokm-multimodal`.
```

- [ ] **Step 5: Commit**

```bash
git add docs/algorithm.md docs/invariants.md docs/decisions/
git commit -m "docs: add Gestalt K³ equations, invariants, and integration decision"
```

---

### Task 6: Update README badges and crate map

**Files:**
- Modify: `README.md`
- Modify: `crates/sokm-multimodal/README.md` (create if absent)

- [ ] **Step 1: Add badge to workspace README.md**

Add sokm-multimodal crates.io + docs.rs badges after the sokm-emotion row:
```markdown
[![sokm-multimodal crates.io](https://img.shields.io/crates/v/sokm-multimodal.svg)](https://crates.io/crates/sokm-multimodal)
[![sokm-multimodal docs.rs](https://docs.rs/sokm-multimodal/badge.svg)](https://docs.rs/sokm-multimodal)
```

- [ ] **Step 2: Add sokm-multimodal row to crate table**

In the Crates table in README.md, add:
```markdown
| `sokm-multimodal` | Gestalt K³ cross-modal memory — two modalities coupled via directed bipartite cross-edge store | [![crates.io](https://img.shields.io/crates/v/sokm-multimodal.svg)](https://crates.io/crates/sokm-multimodal) |
```

- [ ] **Step 3: Update scope section**

Update "three core layers" → "four core layers" in the Scope section, adding sokm-multimodal bullet.

- [ ] **Step 4: Create crates/sokm-multimodal/README.md**

Minimal crate README following the same structure as sokm-emotion/README.md:
- crates.io + docs.rs badges
- One-paragraph Background
- What it does (bullet list)
- Usage (toml snippet + code snippet showing `DefaultGestaltGraph::new` + `tick` + `recall_from_modal1`)
- Features table (serde, simd)
- API table (`DefaultGestaltGraph::new`, `GestaltKernelGraph::with_stores`, `tick`, `recall_from_modal1`, `recall_from_modal2`, `compact`, `GestaltTickReport`, `GestaltConfig`, `CrossSokmConfig`, `CrossEdgeStore`, `CrossStore`)
- Crate map (same 5-row map as sokm-emotion README, multimodal marked `(this crate)`)
- MSRV + Reference + License

- [ ] **Step 5: Commit**

```bash
git add README.md crates/sokm-multimodal/README.md
git commit -m "docs: add sokm-multimodal to workspace README and create crate README"
```

---

### Task 7: CHANGELOG and version

**Files:**
- Modify: `CHANGELOG.md`

- [ ] **Step 1: Add [0.3.0] section**

```markdown
## [0.3.0] - not released

### Added
- `sokm-multimodal` crate: Gestalt K³ cross-modal memory — two modalities coupled via directed bipartite cross-edge store
- `GestaltKernelGraph<S1, S2, K1, K2>`: generic cross-modal graph; `DefaultGestaltGraph` concrete alias
- `GestaltConfig`, `CrossSokmConfig`, `CrossConfigError`: cross-modal configuration and validation
- `CrossStore` trait, `CrossEdgeStore`: HashMap-backed directed bipartite edge store
- `cross_propagate_soft`, `cross_propagate_soft_reverse`, `cross_strengthen_deltas`: free-function primitives
- Cross-modal invariants (#8–#10), equations, and integration decision doc in `docs/`

### Changed
- Workspace version bumped to `0.3.0`
```

- [ ] **Step 2: Commit**

```bash
git add CHANGELOG.md
git commit -m "chore: update CHANGELOG for v0.3.0"
```

---

### Task 8: Pre-release checklist and PR

**Files:** none new — verify only.

- [ ] **Step 1: Full test suite**

```bash
cargo test --workspace
cargo test --workspace --features sokm-kernel/simd
cargo test --workspace --doc
```

All must pass.

- [ ] **Step 2: Fmt and clippy**

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
```

Both must be clean. Fix any issues, commit with `style(multimodal): fix fmt/clippy`.

- [ ] **Step 3: Doc build — zero warnings**

```bash
cargo doc --workspace --no-deps --all-features 2>&1 | grep warning
```

Expected: no output. If `[INFERRED]` or `[DIRECT]` warnings appear, escape with `\[...\]` (same pattern as sokm-emotion).

- [ ] **Step 4: Examples + bench compile**

```bash
cargo build --workspace --examples
cargo bench --workspace --all-features --no-run
```

Both must succeed.

- [ ] **Step 5: Dry-run publish**

```bash
cargo release --dry-run
```

Expected: no errors, shows publish order `sokm → sokm-kernel → sokm-emotion → sokm-multimodal`.

- [ ] **Step 6: Push and open PR**

```bash
git push -u origin feat/multimodal
gh pr create --title "feat(multimodal): add sokm-multimodal — Gestalt K³ cross-modal memory" \
  --body "$(cat <<'EOF'
## Summary
- New crate `sokm-multimodal`: GestaltKernelGraph with cross-modal Hebbian learning
- Renamed AosGestaltGraph → DefaultGestaltGraph for naming consistency
- Docs: AGENTS.md, CONTRIBUTING.md, docs/algorithm.md, docs/invariants.md, decision doc
- Version bump to 0.3.0

## Limitations
- CrossEdgeStore::sources() is O(E) — no reverse index (noted in .claude/)
- No benchmarks at scale (noted in .claude/)
- Cross-modal propagation is [INFERRED] — not verbatim Hoya

## Test plan
- [ ] cargo test --workspace
- [ ] cargo clippy --all-targets --all-features -- -D warnings
- [ ] cargo doc --workspace --no-deps --all-features 0 warnings
EOF
)"
```
