# Profiling with samply

## Install

    cargo install samply

samply installs to the active Rust toolchain bin dir. If `samply` is not found after install,
add an alias to `~/.zshrc`:

    alias samply="~/.asdf/installs/rust/<version>/bin/samply"

## Build release bench binaries

Build all at once:

    cargo build --workspace --release --benches
    mkdir -p profiles

Or build a single bench (replace NAME with: kernel, tick, gestalt):

    cargo build --release --bench NAME

## Record profiles (save for later analysis)

Profiles are saved to `profiles/` (gitignored). Open later with `samply load`.

### kernel bench

    samply record --save-only -o profiles/compute_scores.json.gz ./target/release/deps/kernel-* --bench compute_scores
    samply record --save-only -o profiles/kernel_compact.json.gz ./target/release/deps/kernel-* --bench kernel_compact

### tick bench

    samply record --save-only -o profiles/strengthen.json.gz ./target/release/deps/tick-* --bench strengthen

### gestalt bench

    samply record --save-only -o profiles/cross_propagate_soft.json.gz ./target/release/deps/gestalt-* --bench cross_propagate_soft
    samply record --save-only -o profiles/cross_scale_all.json.gz ./target/release/deps/gestalt-* --bench cross_scale_all
    samply record --save-only -o profiles/cross_prune_inactive.json.gz ./target/release/deps/gestalt-* --bench cross_prune_inactive
    samply record --save-only -o profiles/cross_apply_increments.json.gz ./target/release/deps/gestalt-* --bench cross_apply_increments
    samply record --save-only -o profiles/modal_network_tick.json.gz ./target/release/deps/gestalt-* --bench modal_network_tick

## Load a saved profile

    samply load profiles/<name>.json.gz

Opens Firefox Profiler in browser. One session at a time — wait for browser before running next.

## Bench names

| Binary    | Bench group            | What it measures                      |
|-----------|------------------------|---------------------------------------|
| kernel-*  | compute_scores         | Gaussian scoring over N kernels       |
| kernel-*  | kernel_compact         | KernelGraph compaction at N kernels   |
| tick-*    | strengthen             | Hebbian strengthening, parametric N   |
| gestalt-* | cross_propagate_soft   | Cross-modal soft propagation          |
| gestalt-* | cross_scale_all        | Decay across N cross edges            |
| gestalt-* | cross_prune_inactive   | Inactivity prune scan cost            |
| gestalt-* | cross_apply_increments | Hebbian increment apply               |
| gestalt-* | modal_network_tick     | End-to-end 2-modality network tick    |

## Criterion HTML reports

After `cargo bench`, reports at:

    target/criterion/<bench_group>/report/index.html

Criterion gives throughput numbers. samply gives which line. Use both.

## Baseline hot-path findings

Full Criterion numbers in `docs/benchmarks.md`. Samply hot-path summary:

| Bench | Hot frame | %ST | Root cause |
|-------|-----------|-----|------------|
| compute_scores | `sokm_kernel::activation::gaussian` (`exp()`) | 55% | `exp()` transcendental per kernel |
| cross_propagate_soft | `Vec::from_iter` (new Vec per targets call) | 49% | per-call allocation in targets loop |
| strengthen | `HashMap::reserve_rehash` + `hash_one` | 23%+12% | HashMap rehash on every strengthen |
| cross_scale_all | `HashMap::reserve_rehash` + `hash_one` | 26%+10% | same HashMap pattern |
| cross_prune_inactive | `HashMap::reserve_rehash` + `hash_one` | 26%+10% | same HashMap pattern |
| cross_apply_increments | `Vec::from_iter` + `reserve_rehash` | 36%+11% | alloc + rehash on increment apply |
| kernel_compact | `sokm_kernel::activation::gaussian` | 20% | scoring pass during compact |
| modal_network_tick | `KernelGraph::tick` → gaussian | 26% total | gaussian bottleneck cascades |

## Optimisations applied

| What | Result |
|------|--------|
| `ActivationFn::Compact` — polynomial activation, removes `exp()` per kernel. Opt-in via `KernelConfig::activation_fn`. | Benefit confirmed at large N×D. |
| `CrossEdgeStore::strengthen` one-pass — one HashMap lookup per delta vs two. | Benefit at ≥10k edges. |
| `CrossEdgeStore` forward index + `targets()`/`sources()` → `impl Iterator` (zero Vec alloc). | **54× at 10k edges** (69.252 ms → 1.270 ms). |
| `KernelGraph::scores_scratch` + `compute_scores_into` no-alloc variant. | 2–4% per tick; `Vec::from_iter` path eliminated from `tick()`. |

Full Criterion numbers in `docs/benchmarks.md`.
