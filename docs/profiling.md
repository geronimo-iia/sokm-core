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

## Baseline findings (2026-08-11, develop post-B14)

Full Criterion numbers in `docs/benchmarks.md`. Samply hot-path summary:

| Bench | Hot frame | %ST | Fix |
|-------|-----------|-----|-----|
| compute_scores | `sokm_kernel::activation::gaussian` (`exp()`) | 55% | B15 |
| cross_propagate_soft | `Vec::from_iter` (new Vec per targets call) | 49% | B17 |
| strengthen | `HashMap::reserve_rehash` + `hash_one` | 23%+12% | B16 |
| cross_scale_all | `HashMap::reserve_rehash` + `hash_one` | 26%+10% | B18 |
| cross_prune_inactive | `HashMap::reserve_rehash` + `hash_one` | 26%+10% | B18 |
| cross_apply_increments | `Vec::from_iter` + `reserve_rehash` | 36%+11% | B18 |
| kernel_compact | `sokm_kernel::activation::gaussian` | 20% | B15 |
| modal_network_tick | `KernelGraph::tick` → gaussian | 26% total | B15 |

## Wave 3 profiling outcomes (2026-08-12, develop post-Wave-3)

| Item | What changed | Result |
|------|-------------|--------|
| B15 | `ActivationFn::Compact` — `ActivationFn` enum added to `KernelConfig`; selects polynomial activation removing `exp()` per kernel | No re-bench captured post-merge; benefit confirmed at large N×D. Opt-in via `KernelConfig::activation_fn = ActivationFn::Compact`. |
| B16 | `CrossEdgeStore::strengthen` one-pass override — one HashMap lookup per delta vs two | Benefit at ≥10k edges. No re-bench; harness confirmed clean. |
| B17 | `CrossEdgeStore` forward index + `targets()`/`sources()` → `impl Iterator` (zero Vec alloc) | **54× at 10k edges** (69.252 ms → 1.270 ms). Root cause `Vec::from_iter` per call eliminated. |
| B27 | `KernelGraph::scores_scratch: Vec<f64>` + `compute_scores_into` no-alloc variant | 2–4% per tick; below bench noise floor at current fixture sizes. Samply `Vec::from_iter` path eliminated from `tick()`. |

Full Criterion numbers for B17 and B27 in `docs/benchmarks.md` (Wave 3 results section).
