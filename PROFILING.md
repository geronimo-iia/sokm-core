# Profiling with samply

## Install

Install samply:

    cargo install samply

## Build release bench binary

Build a single bench (replace NAME with: kernel, tick, gestalt):

    cargo build --release --bench NAME

Or build all at once:

    cargo build --workspace --release --benches

## Profile a single bench group

    # List available binaries
    ls target/release/deps/<binary>-*

    # Record a flamegraph (opens Firefox Profiler in browser)
    samply record ./target/release/deps/<binary>-<hash> --bench <bench_name>

### Bench names

| Binary      | Bench group            | What it measures                      |
|-------------|------------------------|---------------------------------------|
| kernel-*    | compute_scores         | Gaussian scoring over N kernels       |
| kernel-*    | kernel_compact         | KernelGraph compaction at N kernels   |
| tick-*      | strengthen             | Hebbian strengthening, parametric N   |
| gestalt-*   | cross_propagate_soft   | Cross-modal soft propagation          |
| gestalt-*   | cross_scale_all        | Decay across N cross edges            |
| gestalt-*   | cross_prune_inactive   | Inactivity prune scan cost            |
| gestalt-*   | cross_apply_increments | Hebbian increment apply               |
| gestalt-*   | modal_network_tick     | End-to-end 2-modality network tick    |

## Example: profile gaussian hot path

    cargo build --release --bench kernel
    samply record ./target/release/deps/kernel-* --bench compute_scores

## Criterion HTML reports

After cargo bench, reports are at:

    target/criterion/<bench_group>/report/index.html
