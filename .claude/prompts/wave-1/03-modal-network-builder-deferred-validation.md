# B3 — `ModalNetworkBuilder::build() -> Result` ✓ DONE

**Status:** Complete. Plan: `.claude/plans/2026-08-11-modal-network-builder-validation.md`

**Commits:**
- `ff3ae3b` feat(multimodal): defer builder validation to build() -> Result
- `2250a76` fix(multimodal): impl Error for NetworkBuildError, use Display in tests
- `389ad97` fix(multimodal): add #[must_use] to build_with_ontology

**What landed:**
- `build()` → `Result<ModalNetwork, NetworkBuildError>`
- `NetworkBuildError` typed enum, implements `std::error::Error`
- All validation deferred from `add_modality()`/`connect()` to `build()`
- `#[must_use]` on both `build()` and `build_with_ontology()`
