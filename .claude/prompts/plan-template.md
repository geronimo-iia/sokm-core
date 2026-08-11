# Plan Prompt: {{ITEM_ID}} — {{ITEM_TITLE}}

> **HOW TO USE THIS TEMPLATE**
> Fill every `{{PLACEHOLDER}}`. Delete this block before use.
> Invoke skill `superpowers:writing-plans` before starting.
> Reference: `.claude/roadmap.md` wave {{WAVE}} item {{ITEM_ID}}.

---

## Context

Repo: `/Users/geronimo/dev/projects/sokm/sokm-core`
Branch: `develop` (at `{{CURRENT_SHA}}`). Create `{{BRANCH_NAME}}` before starting.
Workspace: 4 crates — `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`.

**What exists today (read before touching code):**
- {{CURRENT_STATE_OF_RELEVANT_CODE}} — e.g. "sentinel `u64::MAX` for disabled `p1_kernel` in `KernelConfig`"
- Improvement doc: `docs/improvements/{{IMPROVEMENT_DOC}}`
- SOTA / notes: `{{RELEVANT_SOTA_OR_NOTE}}` (optional)

**Why this item exists:**
{{ONE_SENTENCE_MOTIVATION}} — e.g. "Sentinel semantics invisible in type; silently passes through arithmetic."

## Goal

{{WHAT_MUST_BE_TRUE_WHEN_DONE}}

Success criteria:
- `cargo test --workspace` passes (all existing tests + {{N}} new tests)
- `cargo clippy --workspace -- -D warnings` clean
- {{OBSERVABLE_BEHAVIOUR_CHANGE}} — e.g. "`p1_kernel: None` means disabled; `Some(200)` means 200 ticks"
- Breaking changes (list or write "none"): {{BREAKING_CHANGES}}

## Plan

Plan file to write: `.claude/plans/{{DATE}}-{{ITEM_SLUG}}.md`

**Key decisions / constraints (derive from improvement doc + live code — do not invent):**

- {{DECISION_1}} — e.g. "Replace `u64::MAX` sentinel with `Option<u64>`; `None` = disabled"
- {{DECISION_2}} — e.g. "Breaking API change acceptable in 0.4.0 window"
- {{DECISION_3}} — e.g. "Serde: `#[serde(default)]` on new field; existing serialized models deserialize with `None`"

**Files to read before writing tasks (derive signatures from live code, not from this prompt):**
- `{{FILE_1}}` — e.g. `crates/sokm-kernel/src/config.rs`
- `{{FILE_2}}`
- `{{FILE_N}}`

**Do NOT change:**
- {{INVARIANT_1}} — e.g. "Hoya equation parameters — do not rename `sigma`, `theta_k`, `w_max`"
- {{INVARIANT_2}} — e.g. "SIMD path in `graph.rs` — only touch if directly affected"

## Skills to Invoke

- `superpowers:writing-plans` — FIRST, before reading any file
- `superpowers:test-driven-development` — write failing test before implementation for each task
- `superpowers:verification-before-completion` — run full test suite before declaring done

## Output

Plan file: `.claude/plans/{{DATE}}-{{ITEM_SLUG}}.md`

Plan must satisfy (from `writing-plans` skill + CLAUDE.md):
- Every requirement has a task
- Every file touched is listed with exact function signatures derived from live code
- Tasks sequenced so each compiles independently after previous commit
- Each task maps to exactly one commit
- No placeholder steps — every task states what, where, exact signature or call site

## Status Doc

After plan is written and reviewed, create execution prompt:
`.claude/prompts/{{DATE}}-{{ITEM_SLUG}}-execution.md`

Use `.claude/prompts/2026-08-08-activation-fn-selection-execution.md` as format reference.
