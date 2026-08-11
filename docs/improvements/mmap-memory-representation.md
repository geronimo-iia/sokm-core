# Improvement: Memory-Mapped File Representation at Scale

**Status:** Proposed. No plan yet.

## Problem

At scale, sokm's in-memory structures become the bottleneck in two ways:

1. **Resident memory**: at 100k kernels × D=512, centroids alone are 400MB. The
   `HashEdgeStore` adds overhead per entry (HashMap bucket + pointer indirection).
   A single trained `KernelGraph` can exceed 1GB resident memory.

2. **Startup time**: the current serde path (msgpack via `rmp-serde`) deserializes
   the full structure into heap memory on load. At large scale this takes seconds
   and allocates a second copy of the data during deserialization.

Both problems are solved by memory-mapped files: the OS pages in only what is
accessed, startup is near-instant (no deserialization), and the file can be
shared across processes without copying.

## Goal

Define a flat binary file format for trained sokm state and implement
`KernelStore` and `EdgeStore` trait impls backed by mmap'd files. Training
continues to use heap-backed structures. Inference uses mmap-backed structures.
sokm-core's tick and recall logic is unchanged — the trait boundary absorbs the
difference.

## Scope

This is a `sokm-rs` concern, not a `sokm-core` concern. sokm-core's trait
design already supports it — `KernelStore` and `EdgeStore` are traits, so
`MmapKernelStore` and `CsrEdgeStore` are drop-in implementations with no
changes to `KernelGraph`, `GestaltKernelGraph`, or `ModalNetwork`.

One sokm-core addition would help: a `write_flat()` method on `KernelStore`
that serializes to the flat binary layout. This belongs in a `sokm-store` crate
in `sokm-rs`, not in `sokm-core` itself.

## What maps cleanly

### `KernelStore` — perfect fit

`DefaultKernelStore` is already flat arrays internally: centroids are a
contiguous `Vec<f64>` of length `N*D`, sigmas/excitations/last_activated are
parallel `Vec`s. These are fixed-width, randomly accessible by kernel index.
A mmap-backed `MmapKernelStore` casts the mapped bytes directly to typed slices
— zero deserialization, zero copy.

### Transient buffers — stay on heap

`prop_scratch`, `prop_dirty`, `prop_touched`, `coactivation_counts`, `Stm` are
all per-session transient state. They are zeroed or rebuilt each tick and have
no persistence value. They must remain heap-allocated.

## What maps with friction

### `EdgeStore` — requires format change

`HashEdgeStore` and `SparseEdgeStore` contain `HashMap`s with pointer-based
internal structure. HashMaps cannot be mmap'd — they contain pointers and have
non-deterministic layout.

The solution is **CSR (Compressed Sparse Row)** format at inference time:

```
offsets: [usize; N+1]   — offsets[i]..offsets[i+1] is the neighbour range of node i
columns: [usize; E]     — destination kernel indices
weights: [f32; E]       — edge weights (f32 sufficient, halves size vs f64)
```

All flat, all mmap-able. Neighbour lookup for node i: `offsets[i]..offsets[i+1]`
— a single range read, cache-friendly.

CSR is read-only after construction. This is the correct constraint for
inference: a trained model does not grow new edges. Training continues to use
`HashEdgeStore` (fast insert), then converts to CSR on `compact()` + save.

### `CrossEdgeStore` — same pattern

The `reverse: HashMap<usize, Vec<usize>>` index contains pointers. Flatten to
CSR at save time. The `(f64, u64)` per-edge tuple becomes two parallel arrays:
`weights: [f32; E]` and `ticks: [u64; E]`.

## Proposed file format

```
.sokm binary layout
───────────────────────────────────────────────────────
[header]
  magic:        [u8; 8]   = b"SOKM\x00\x01\x00\x00"
  version:      u32
  n_kernels:    u64
  dim:          u64
  n_edges:      u64

[kernel centroids]
  f64 × (n_kernels × dim)   — row-major, kernel i at offset i*dim

[kernel metadata]            — parallel arrays, index i = kernel i
  sigma:        f64 × n_kernels
  class:        u32 × n_kernels   (u32::MAX = unlabelled)
  excitation:   u32 × n_kernels
  last_activated: u64 × n_kernels
  extinct:      u8  × n_kernels   (0 = live, 1 = extinct)

[edge CSR]
  offsets:      usize × (n_kernels + 1)
  columns:      usize × n_edges
  weights:      f32   × n_edges

[cross edge section]         — one block per registered (src_modal, dst_modal) pair
  n_cross_sections: u32
  per section:
    src_modal:  u32
    dst_modal:  u32
    n_modal1:   u64
    n_modal2:   u64
    n_edges:    u64
    offsets:    usize × (n_modal1 + 1)
    columns:    usize × n_edges
    weights:    f32   × n_edges
    ticks:      u64   × n_edges
───────────────────────────────────────────────────────
```

All sections are aligned to 8-byte boundaries. The header contains offsets to
each section so sections can be mmap'd independently (e.g. map only centroids
for scoring, skip edges for pure classification).

## Rust ecosystem

**`memmap2`** — standard mmap crate. Safe wrapper, supports `MmapMut` for
writable maps during training. No unsafe required in user code.

**`zerocopy`** — zero-copy casting between byte slices and typed structs.
`#[derive(FromBytes, AsBytes)]` on record types eliminates deserialization
entirely — cast the mmap'd bytes directly to `&[f64]` or `&[KernelMeta]`.

The combination `memmap2` + `zerocopy` on flat arrays is the minimal path:
no new serialization format complexity, no schema evolution machinery, just
typed views over flat byte arrays.

## Two-phase design

```
Training phase (sokm-core, heap)          Inference phase (sokm-rs, mmap)
─────────────────────────────────         ──────────────────────────────
HashEdgeStore   (fast insert)             CsrEdgeStore    (mmap, read-only)
DefaultKernelStore (Vec<f64>)    ──►      MmapKernelStore (mmap, read-only)
CrossEdgeStore  (HashMap)                 MmapCrossStore  (mmap, read-only)
         │
         │  compact() → write_flat()
         ▼
    model.sokm  (flat binary file)
```

The `write_flat()` path: call `compact()` to remove extinct kernels and
reindex, then write the flat binary layout. The resulting file is the inference
artifact. Training state (HashEdgeStore, coactivation_counts, prop_scratch) is
discarded.

## When to implement

The practical trigger is one of:

- A single trained `KernelGraph` exceeds ~500MB resident memory
- Startup time (msgpack deserialization) exceeds ~1 second
- Multiple processes need to share the same trained model without copying

Below those thresholds, the current serde path (msgpack via `rmp-serde`) is
simpler and sufficient.

## Notes

- `f32` for edge weights is sufficient — Hebbian weights are bounded by `w_max`
  and the precision of `f32` (~7 decimal digits) exceeds what the learning rule
  can distinguish. Halves edge storage vs `f64`.
- The file format is intentionally not self-describing beyond the header. Schema
  evolution is handled by the version field — breaking changes bump the version,
  old readers reject unknown versions.
- Cross-process sharing: multiple inference processes can mmap the same file
  read-only with no coordination. The OS shares the physical pages.
- NUMA awareness: on multi-socket machines, mmap'd files are allocated on the
  NUMA node that first faults the page. Pin the loading thread to the correct
  node before the first access.
- This improvement is tracked in `sota-online-kernel-methods.md` under the
  budget maintenance discussion and in `sota-tensor-product-representations.md`
  under the SVD compression path, both of which assume a flat binary
  representation of the kernel and edge stores.
