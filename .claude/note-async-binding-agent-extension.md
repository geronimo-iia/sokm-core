# Note: Synchrony, Streaming, and the Agent Extension

**Date:** 2026-07-31

---

## The synchrony assumption

`ModalNetwork::tick` takes one input per modality, all at the same timestep.
That assumes all modalities fire together.

In reality they don't.

An audio event happens at t=142. A visual event happens at t=143. A semantic
label arrives at t=150. By the time you have all three, the audio activation has
already decayed in the kernel graph. The cross-strengthen logic fires on
co-activation within the same tick. If modalities don't tick together, they never
co-activate, and no cross edges form. The binding mechanism breaks.

This is not a bug in the implementation. It is a limit of the model.

---

## What Hoya actually assumes

Hoya's HA-GRNN is described in a synchronous training context — structured input
sessions, phases, controlled stimulus presentation. It is a laboratory model. The
book never addresses asynchronous streaming. The synchrony is baked into the math:
Hebbian strengthening requires simultaneous activation, and "simultaneous" in Hoya
means "same tick."

This is fine for the problems Hoya was solving. It is not fine for an agent
operating in real time.

---

## The agent problem

In an agent context, co-occurrence is rare and asynchronous by nature. An agent
sees something, then hears something related, then reads something related — spread
across real time. The question becomes: what does "co-occurrence" mean when inputs
arrive at different times?

This is not a new question in neuroscience. Spike-timing-dependent plasticity (STDP)
addresses exactly this: synaptic strengthening depends on the relative timing of
pre- and post-synaptic spikes, not their simultaneity. The window is milliseconds
in biology. In a software agent it could be seconds, minutes, or longer depending
on the domain.

Hoya's model is a rate-coded approximation — it abstracts away timing and works
with activation scores per tick. That abstraction is what breaks down in streaming.

---

## Two ways to extend it

### Option 1: Temporal window

Define co-occurrence as "both modalities were active within the last W ticks."
Each modality maintains a recency buffer — the last activated kernels with their
scores, decaying over time. Cross-strengthen fires when a new activation in
modality A finds recent activations in modality B still above threshold.

```
modality A activates kernel i at tick 100, score 0.8
modality B activates kernel j at tick 103, score 0.6
if |100 - 103| <= W and classes match → strengthen cross edge (i, j)
```

This is a direct extension of the existing Hebbian rule. The `last_active` tick
already exists on cross edges — the same concept applied to kernel activations
themselves. The window W becomes a new parameter, analogous to `p1` for edge
inactivity.

The score used for strengthening could be the raw activation score, or it could
decay as a function of the time gap — closer in time means stronger binding.

### Option 2: Event-driven tick

Each modality ticks independently when its input changes. The network has no
global tick. Cross-strengthen runs whenever two modalities have both fired
recently — checked lazily on each modality tick, not on a global clock.

This is closer to how biological systems work and closer to what an agent needs.
It requires:

- Per-modality activation state: last fired kernels, scores, and the tick when
  they fired
- A cross-strengthen pass triggered by each modality tick, looking at recent
  activations in connected modalities
- The global tick counter replaced by a wall-clock or event counter

The two options are not mutually exclusive. Option 2 is the architecture;
option 1 is the binding rule inside it.

---

## The missing piece: persistent activation state

Both options require the same thing — **persistent activation state per modality
between ticks**.

Right now `ModalityReport` is ephemeral. It is returned from `tick` and discarded.
The network does not remember what modality A activated last time. For asynchronous
binding you need the network to hold that state.

```rust
struct ModalActivationState {
    /// Recently activated kernels with class labels and scores.
    /// (kernel_idx, class, score, tick_when_activated)
    recent: Vec<(usize, Option<u32>, f64, u64)>,
    last_tick: u64,
}
```

On each modality tick, the network:

1. Ticks that modality with the new input
2. Updates its `ModalActivationState` — adds new activations, evicts those
   older than W ticks
3. For each connected modality, checks if it has recent activations within
   window W
4. If yes, runs cross-strengthen between the two recent activation sets,
   weighted by the time gap

The synchronous case is a special case where W=0: only same-tick activations
bind. The asynchronous case opens the window.

---

## Why this matters for agents specifically

An agent memory system has a property that a batch ML system does not: **the agent
is always in the middle of something**. It perceived something a moment ago. It is
perceiving something now. It will perceive something in a moment. The memory system
should reflect that continuity.

Synchronous binding assumes the world presents itself in neat aligned packets.
Asynchronous binding assumes the world is a stream of events with irregular timing
— which is what it actually is.

The practical consequence: an agent that hears a name, then five seconds later sees
a face, should form an association between them. A synchronous system cannot do
this. A system with a temporal window can.

The window W is not just a parameter — it is a model of the agent's "attentional
span." How long does a perception remain available for binding? In humans this maps
roughly to working memory duration. In a software agent it is a design decision
that depends on the domain.

---

## What this means for sokm-network

The synchronous design is correct as a foundation. Build it first. The synchronous
case is simpler, fully specified, and validates the cross-modal binding mechanics.

Then add asynchronous binding as a second layer:

- `ModalActivationState` per modality, stored in the network
- Window parameter W on the network (or per directed edge)
- Event-driven `tick_modality(idx, x, input)` alongside the synchronous
  `tick(xs, inputs)`
- Cross-strengthen triggered by each modality tick, scanning recent activations
  in connected modalities

The synchronous `tick` becomes a convenience wrapper: tick all modalities, then
run cross-strengthen with W=0.

---

## The deeper reframe

Hoya's model is a memory system for a controlled training environment. What we
are building is a memory system for an agent operating in an uncontrolled world.

The primitives are the same: kernel growth, Hebbian strengthening, decay, pruning.
The binding rule changes: from "same tick" to "within a temporal window." That one
change is the difference between a laboratory model and a system that can actually
learn from the way information arrives in the real world — asynchronously,
incompletely, and at irregular intervals.

The agent framing is not a use case bolted onto SOKM. It is the honest extension
of Hoya's ideas to the problem they were always pointing at.

---

## Open questions

- **What is the right decay function for activation recency?** Exponential decay
  (matching the edge weight decay) is the natural choice. Linear decay is simpler.
  The choice affects how strongly time-distant co-occurrences bind.

- **Should W be global or per-edge?** A global W is simpler. Per-edge W allows
  different binding timescales for different modality pairs — audio-visual binding
  might have a tighter window than semantic-episodic binding.

- **How does activation state interact with compact?** When a modality is
  compacted, kernel indices change. The `ModalActivationState` holds kernel
  indices — it must be reindexed alongside the cross edges. This is the same
  problem as cross edge reindexing, solved the same way.

- **What happens when the agent is not attending?** If no input arrives for a
  long time, the activation state decays to empty. This is correct — old
  perceptions should not bind with new ones indefinitely. The window W is the
  natural cutoff.

---

## Related

- `.claude/design/design-sokm-network.md` — synchronous N-modality network design
- `.claude/design/design-sokm-ha-grnn-gaps.md` — HA-GRNN gaps including phase scheduler
- `.claude/note-reconstruct-deferred.md` — reconstruct() deferred from Modality trait
- `docs/decisions/0.4.0/modality-trait-in-sokm.md` — Modality trait design
