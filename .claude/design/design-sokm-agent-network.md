# sokm-agent-network: Async Agent-Based Cross-Modal Network

## Status

**Future direction — not yet designed, not yet implemented.**

This document records the architectural intent and open questions for an async,
agent-based cross-modal network that builds on `sokm-network`. It is a thinking
document, not an implementation plan.

---

## Motivation

`sokm-network` assumes a synchronous, centralized coordinator:

```rust
net.tick(&xs, &inputs); // drives all modalities in lockstep
```

This is correct for the static, synchronous case. It is the wrong model when:

- Each modality is driven by a **dedicated agent** with its own input stream and tick rate
- Agents are **built and destroyed dynamically** at runtime
- A **network observer agent** watches co-activations across modalities and maintains
  cross-edge state — it does not schedule or drive the modality agents
- The system is **distributed**: agents may run in separate threads, processes, or machines

The agent-based model inverts the control flow. The network does not drive modalities.
Modalities emit events. The network observes them.

---

## Core Concept

```
┌─────────────┐        ActivationEvent        ┌──────────────────────┐
│  Audio      │ ─────────────────────────────▶│                      │
│  Agent      │                               │  Network Observer    │
└─────────────┘                               │  Agent               │
                                              │                      │
┌─────────────┐        ActivationEvent        │  - maintains cross   │
│  Visual     │ ─────────────────────────────▶│    edge stores       │
│  Agent      │                               │  - detects temporal  │
└─────────────┘                               │    co-activation     │
                                              │  - strengthens /     │
┌─────────────┐        ActivationEvent        │    decays edges      │
│  Semantic   │ ─────────────────────────────▶│                      │
│  Agent      │                               └──────────────────────┘
└─────────────┘
```

Each modality agent:
- Owns its `ConfiguredModality` (or any `Modality` implementor)
- Ticks at its own rate, driven by its own input stream
- After each tick, emits an `ActivationEvent` to the network observer

The network observer agent:
- Receives `ActivationEvent` from all registered modality agents
- Detects co-activations within a temporal window
- Strengthens, decays, and prunes cross edges
- Answers recall queries (pure reads, no tick involvement)

---

## Communication Primitive

```rust
/// Emitted by a modality agent after each tick.
pub struct ActivationEvent {
    /// Which modality emitted this event.
    pub modality_id: ModalityId,
    /// Activated kernels with class labels. Sparse.
    pub activated: Vec<(usize, Option<u32>)>,
    /// The modality's own tick counter at time of emission.
    pub tick: u64,
    /// Wall-clock timestamp — needed for temporal co-activation window.
    pub timestamp: std::time::Instant,
}

/// Stable identifier for a modality agent. Not an index —
/// indices are unstable when agents are added/removed dynamically.
pub type ModalityId = u64; // or uuid, or a newtype
```

`ModalityId` is not a `usize` index. Indices are unstable in a dynamic system —
when an agent is removed, its index slot must not be reused silently. A stable
opaque identifier decouples identity from position.

---

## The Temporal Co-activation Problem

In `sokm-network`, co-activation is trivially defined: both modalities fired on tick N.

In an async system, modality A fires at wall time T₁ and modality B fires at T₂.
Are they co-activated? This requires a **temporal window** parameter:

```rust
pub struct TemporalWindowConfig {
    /// Two activations are considered co-active if their timestamps
    /// are within this window. Unit: milliseconds.
    pub window_ms: u64,
}
```

The observer maintains a **recent activation buffer** per modality — the last N
activation events within the window. When a new event arrives from modality A,
the observer checks all other modalities' recent buffers for overlapping activations.

**Open questions:**
- What is the right window size? Domain-dependent. No principled answer from Hoya.
- Should the window be symmetric (±window/2) or causal (A then B within window)?
- How does this interact with `CrossSokmConfig.p1` (inactivity extinction)?
  The two timescales (wall clock vs tick counter) must be reconciled.
- At high event rates, the buffer scan is O(modalities × buffer_depth). Acceptable?

---

## Dynamic Topology

Agents are built and destroyed at runtime. This introduces problems that do not
exist in the static `sokm-network` model:

**Agent registration:**
- New agent joins → assigned a stable `ModalityId`
- Observer creates cross-edge stores for all desired pairs (caller decides topology)
- New agent starts with empty cross edges — no inheritance from similar modalities (v1)

**Agent removal:**
- Agent leaves → all cross-edge stores referencing its `ModalityId` must be pruned
- Orphaned cross edges are dropped, not transferred
- Other modalities' cross edges to/from the removed agent are removed atomically

**Agent replacement:**
- Same modality, new agent instance (e.g. after crash/restart)
- Should cross edges be preserved? Requires explicit re-registration with the old `ModalityId`
- This is an open question — conservative answer is: drop and rebuild

**Open questions:**
- Should the observer support cross-edge transfer on agent replacement?
- What happens to in-flight `ActivationEvent` from a removed agent?
  (Answer: discard events from unknown `ModalityId`)

---

## Recall in an Async System

Recall is a pure read operation in `sokm-network`. In the async model it remains pure —
the observer holds the cross-edge stores and can answer recall queries without
involving the modality agents.

```rust
// Observer answers recall queries directly from its cross-edge state.
// No modality agent is involved. No tick is triggered.
observer.recall(src_id, &scores, dst_id) -> Vec<(usize, f64)>
```

The caller provides `scores` (already computed by the modality agent) rather than
an input vector `x`. The observer does not have access to the modality's kernel store —
it only holds cross edges. Scoring is the modality's responsibility.

---

## Relationship to sokm-network

`sokm-agent-network` does **not** replace `sokm-network`. It builds on it:

- `CrossEdgeStore`, `CrossSokmConfig`, `cross_strengthen_deltas`, `cross_propagate_soft`
  are all reused unchanged from `sokm-multimodal`
- `Modality` trait from `sokm-network` is what each agent wraps
- `sokm-agent-network` adds: `ActivationEvent`, `ModalityId`, temporal window logic,
  dynamic registration/removal, async channel wiring

```
sokm                  (link layer)
sokm-kernel           (KernelGraph)
sokm-multimodal       (GestaltKernelGraph, CrossEdgeStore primitives)
sokm-network          (synchronous N-modality, Modality trait, ConfiguredModality)
sokm-agent-network    (new — async, agent-based, dynamic topology)
  depends on:
    sokm-multimodal   (CrossEdgeStore, cross_strengthen_deltas, cross_propagate_soft)
    sokm-network      (Modality trait, ActivationEvent primitives)
    tokio (or async-std) — async runtime
```

---

## Open Questions (unresolved)

1. **Temporal window semantics** — symmetric vs causal, interaction with tick-based p1
2. **Agent replacement** — cross-edge preservation on restart
3. **Backpressure** — what happens when the observer's event queue fills up?
   Drop events? Block? This affects learning correctness.
4. **Distributed case** — if agents run in separate processes, `ActivationEvent` must
   be serialisable and the channel becomes a network socket. Does this belong in
   `sokm-agent-network` or a separate transport layer?
5. **Recall latency** — in a distributed system, recall queries to the observer
   have network latency. Is that acceptable for the intended use cases?
6. **Clock synchronisation** — wall-clock timestamps across machines are unreliable.
   Logical clocks (Lamport, vector clocks) may be needed for the temporal window.
   This significantly increases complexity.

---

## What This Is Not

- Not a replacement for `sokm-network` — the synchronous case remains valid and useful
- Not a general-purpose actor framework — the domain is specifically cross-modal
  associative memory
- Not designed yet — this document records intent and open questions only.
  No API is final. No code exists.

---

## Relationship to Agent Skills Layer

The modality agents described here map directly to the agent architecture in
`agent-skills`. Each modality agent is a structured operator with:
- A dedicated input stream (sensor, embedding pipeline, etc.)
- A `ConfiguredModality` as its memory substrate
- An output channel for `ActivationEvent`

The network observer agent is a higher-order agent that observes the modality agents
and maintains associative state across them. It does not control them.

This is consistent with the principle: **agents are structured operators, not
autonomous chaos**. The network observer has a single, well-defined responsibility —
cross-modal Hebbian bookkeeping. It does not make decisions. It does not route inputs.
It maintains memory.
