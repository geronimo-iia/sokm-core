# Decision: Public API versioning policy — no `#[non_exhaustive]` before 1.0

**Date:** 2026-08-12
**Status:** Active
**Scope:** All public types in `sokm`, `sokm-kernel`, `sokm-emotion`, `sokm-multimodal`

## Context

The 2026-08-12 code review (finding N1) flagged that public config structs lack
`#[non_exhaustive]`. The attribute was trialled on a feature branch
(`wave-4b/r01-remove-non-exhaustive`) and abandoned after it forced ~25 construction sites
across the workspace to adopt a mutation pattern that degraded readability with no
benefit at the current stage of the project.

Four legacy annotations (`SokmReport`, `DecayMode`, `ModalityReport`,
`EmotionConfigError`) were also removed for consistency — a codebase with some types
annotated and others not implies a meaningful distinction that does not exist here.

## Decision

`#[non_exhaustive]` is not used anywhere in the workspace before 1.0.

### Versioning discipline (replaces the attribute)

Any change to a public type that would break a downstream caller is a version bump:

| Change | Version bump | Notes |
|--------|-------------|-------|
| Add a field with `Default` value | minor (0.x → 0.x+1) | Callers using `..Default::default()` spread are unaffected |
| Add a field without `Default` | major | Avoid — design fields to have defaults |
| Add an enum variant | minor | Callers with exhaustive `match` must add an arm |
| Remove a field or variant | major | Always breaking |
| Rename a field or variant | major | Always breaking |

All changes are recorded in `CHANGELOG.md` under the appropriate section.

### Construction style

Public structs are constructed by field with `..Default::default()` spread for
unspecified fields. This is the idiomatic pattern throughout the workspace and is
enforced by convention, not by the compiler.

```rust
// Correct — spread for unspecified fields
let cfg = SokmConfig { gamma: 0.5, ..SokmConfig::default() };

// Also correct — full construction when all fields are specified
let cfg = SokmConfig { xi: 0.01, delta: 0.05, ..SokmConfig::default() };
```

`ModalityReport` retains its `::new()` constructor as the idiomatic construction
path — not because of `#[non_exhaustive]` enforcement, but because it is a
library-internal return type that callers should not need to construct directly.

## Revisit trigger

At 1.0: add `#[non_exhaustive]` to all public types simultaneously, alongside
constructor functions or builder patterns for types with many fields. Do not add
the attribute piecemeal — it must be applied consistently or not at all.

## What was tried and rejected

**Option A — constructor functions:** Requires designing a stable constructor API
before the field surface is settled. Premature at pre-1.0.

**Option B (this decision) — versioning discipline:** Honest about where the project
is. No external dependents yet. Struct literal construction is readable and
intentional. Semver provides the breaking-change signal downstream consumers need.
