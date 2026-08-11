# Plan Prompt: B21 — Class Alignment Metadata (`KernelLabel`)

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `dab2c72`). Create `feat/class-alignment-metadata` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today:**
- Kernels have `class: Option<u32>` (a numeric identifier) but no human-readable label
- LLM-managed class assignment (e.g. sokm-mcp) needs a stable label→kernel mapping
- Improvement doc: `docs/improvements/2026-08-04-class-alignment.md`

**Why this item exists:**
Without labels, an LLM cannot assign semantic names to learned categories. Labels are the bridge between sokm's numeric kernel IDs and human-readable class names.

## Goal

Add a `KernelLabel` association: a `HashMap<u32, String>` (class_id → label) stored separately from `KernelStore`. Provide a `ClassAlignmentStore` wrapper or trait that maps class IDs to string labels, attached to `ModalNetwork` or `KernelGraph` via an optional sidecar.

Success criteria:
- `cargo test --workspace` passes (1 new test: set label, retrieve label, survive `compact()`)
- `cargo clippy --workspace -- -D warnings` clean
- Labels persist through `compact()` — label → class_id mapping is not invalidated by kernel reindexing (class_id is stable; kernel index is not)
- Labels are NOT part of Hoya equation computation — zero impact on `tick()`, `score()`, `recall_from()`

Breaking changes: none if implemented as optional sidecar. Acceptable if it adds fields to `ModalNetwork`.

## Plan

Plan file to write: `.claude/plans/2026-08-11-class-alignment-metadata.md`

**Key decisions (from improvement doc):**
- `ClassAlignmentStore: HashMap<u32, String>` — key is `class_id` (stable through compact), not kernel index
- Attached to `ModalNetwork` as an optional field: `class_labels: Option<ClassAlignmentStore>`
- API: `set_label(class_id: u32, label: String)`, `get_label(class_id: u32) -> Option<&str>`
- Does NOT change `KernelStore`, `KernelUnit`, or any tick/score path
- Read the full improvement doc before writing tasks — it has a complete data model

**Files to read before writing tasks:**
- `docs/improvements/2026-08-04-class-alignment.md` — full spec (authoritative)
- `crates/sokm-multimodal/src/network.rs` — `ModalNetwork` struct for where to attach
- `crates/sokm-kernel/src/` — verify `class: Option<u32>` field location

**Do NOT change:**
- Any tick/score/recall path
- `KernelStore` field types

## Skills to Invoke

- `superpowers:writing-plans` — FIRST
- `superpowers:test-driven-development`
- `superpowers:verification-before-completion`

## Output

Plan file: `.claude/plans/2026-08-11-class-alignment-metadata.md`

Execution prompt: `.claude/prompts/wave-4/21-class-alignment-metadata-execution.md`
