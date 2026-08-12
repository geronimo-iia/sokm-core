use criterion::{BatchSize, BenchmarkId, Criterion, criterion_group, criterion_main};
use sokm::{DecayMode, HashEdgeStore, ModalInput, SparseEdgeStore};
use sokm_kernel::DefaultKernelStore;
use sokm_multimodal::{
    ConfiguredGestaltModality, CrossEdgeStore, CrossStore, DefaultGestaltGraph, GestaltConfig,
    GestaltKernelGraph, ModalNetwork, cross_propagate_soft,
};
use std::hint::black_box;

/// Build a trained gestalt graph with `n` kernels per modality and `d`-dimensional inputs.
/// Each modality sees distinct inputs so kernels are well-separated.
fn make_graph(n: usize, d: usize) -> DefaultGestaltGraph {
    let cfg = GestaltConfig::default();
    let mut g = DefaultGestaltGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), d, d, &cfg);
    for i in 0..n {
        let x: Vec<f64> = (0..d)
            .map(|j| (i * d + j) as f64 * 10.0)
            .chain((0..d).map(|j| (i * d + j) as f64 * 20.0))
            .collect();
        g.tick(&x, Some(0), i as u64, &cfg, DecayMode::Apply);
    }
    g
}

fn make_graph_sparse(n: usize, d: usize) -> GestaltKernelGraph<SparseEdgeStore, SparseEdgeStore> {
    let cfg = GestaltConfig::default();
    let mut g = GestaltKernelGraph::new(
        SparseEdgeStore::new(n + 10),
        SparseEdgeStore::new(n + 10),
        d,
        d,
        &cfg,
    );
    for i in 0..n {
        let x: Vec<f64> = (0..d)
            .map(|j| (i * d + j) as f64 * 10.0)
            .chain((0..d).map(|j| (i * d + j) as f64 * 20.0))
            .collect();
        g.tick(&x, Some(0), i as u64, &cfg, DecayMode::Apply);
    }
    g
}

fn bench_gestalt_tick(c: &mut Criterion) {
    let mut group = c.benchmark_group("gestalt_tick");
    let nd_pairs: &[(usize, usize)] =
        &[(100, 16), (500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let x: Vec<f64> = (0..d)
            .map(|i| i as f64 * 0.005)
            .chain((0..d).map(|i| i as f64 * 0.003))
            .collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter_batched(
                || make_graph(n, d),
                |mut g| {
                    g.tick(
                        black_box(&x),
                        black_box(Some(0)),
                        black_box(9999),
                        black_box(&cfg),
                        DecayMode::Apply,
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_gestalt_tick_sparse(c: &mut Criterion) {
    let mut group = c.benchmark_group("gestalt_tick_sparse");
    let nd_pairs: &[(usize, usize)] =
        &[(100, 16), (500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let x: Vec<f64> = (0..d)
            .map(|i| i as f64 * 0.005)
            .chain((0..d).map(|i| i as f64 * 0.003))
            .collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter_batched(
                || make_graph_sparse(n, d),
                |mut g| {
                    g.tick(
                        black_box(&x),
                        black_box(Some(0)),
                        black_box(9999),
                        black_box(&cfg),
                        DecayMode::Apply,
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_recall_from(c: &mut Criterion) {
    let mut group = c.benchmark_group("recall_from");
    let nd_pairs: &[(usize, usize)] =
        &[(100, 16), (500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let g = make_graph(n, d);
        let x1: Vec<f64> = (0..d).map(|i| i as f64 * 0.005).collect();
        let x2: Vec<f64> = (0..d).map(|i| i as f64 * 0.003).collect();
        group.bench_function(BenchmarkId::new("src0_NxD", format!("{n}x{d}")), |b| {
            b.iter(|| g.recall_from(black_box(&x1), black_box(0), black_box(&cfg)))
        });
        group.bench_function(BenchmarkId::new("src1_NxD", format!("{n}x{d}")), |b| {
            b.iter(|| g.recall_from(black_box(&x2), black_box(1), black_box(&cfg)))
        });
    }
    group.finish();
}

/// require_class_match=false: all co-activations strengthen, no class filter.
fn bench_gestalt_tick_no_class_match(c: &mut Criterion) {
    let mut group = c.benchmark_group("gestalt_tick_no_class_match");
    let nd_pairs: &[(usize, usize)] =
        &[(100, 16), (500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let mut cfg = GestaltConfig::default();
        cfg.cross.require_class_match = false;
        let x: Vec<f64> = (0..d)
            .map(|i| i as f64 * 0.005)
            .chain((0..d).map(|i| i as f64 * 0.003))
            .collect();
        let make = || {
            let mut g =
                DefaultGestaltGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), d, d, &cfg);
            for i in 0..n {
                let gx: Vec<f64> = (0..d)
                    .map(|j| (i * d + j) as f64 * 10.0)
                    .chain((0..d).map(|j| (i * d + j) as f64 * 20.0))
                    .collect();
                g.tick(&gx, Some(0), i as u64, &cfg, DecayMode::Apply);
            }
            g
        };
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter_batched(
                make,
                |mut g| {
                    g.tick(
                        black_box(&x),
                        black_box(Some(0)),
                        black_box(9999),
                        black_box(&cfg),
                        DecayMode::Apply,
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

/// compact() cost vs extinction fraction.
fn bench_compact_reindex(c: &mut Criterion) {
    let mut group = c.benchmark_group("compact_reindex");
    let n = 1_000usize;
    for &pct in &[0u32, 25, 50, 75] {
        group.bench_function(BenchmarkId::new("extinct_pct", pct), |b| {
            b.iter_batched(
                || {
                    let mut store = CrossEdgeStore::new();
                    for i in 0..n {
                        store.set(i, i, 1.0);
                    }
                    let map: Vec<Option<usize>> = (0..n)
                        .map(|i| {
                            if (i * 100 / n) < pct as usize {
                                None
                            } else {
                                let survivors_before = i.saturating_sub(i * pct as usize / 100);
                                Some(survivors_before)
                            }
                        })
                        .collect();
                    (store, map)
                },
                |(mut store, map)| {
                    CrossStore::reindex(black_box(&mut store), black_box(&map), black_box(&map))
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_recall_from_modal2(c: &mut Criterion) {
    let mut group = c.benchmark_group("recall_from_modal2");
    let nd_pairs: &[(usize, usize)] =
        &[(100, 16), (500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let g = make_graph(n, d);
        let x2: Vec<f64> = (0..d).map(|i| i as f64 * 0.003).collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter(|| g.recall_from(black_box(&x2), black_box(1), black_box(&cfg)))
        });
    }
    group.finish();
}

#[cfg(feature = "simd")]
fn bench_recall_simd(c: &mut Criterion) {
    let mut group = c.benchmark_group("recall_from_simd");
    let nd_pairs: &[(usize, usize)] = &[(500, 16), (1_000, 16), (500, 358), (1_000, 358)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let g = make_graph(n, d);
        let x1: Vec<f64> = (0..d).map(|i| i as f64 * 0.005).collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter(|| g.recall_from(black_box(&x1), black_box(0), black_box(&cfg)))
        });
    }
    group.finish();
}

/// Build a CrossEdgeStore with exactly `n_edges` edges, uniformly distributed.
/// src ∈ [0, sqrt(n_edges)), dst ∈ [0, sqrt(n_edges)), touched at tick 1.
fn make_cross_store(n_edges: usize) -> CrossEdgeStore {
    let side = (n_edges as f64).sqrt().ceil() as usize + 1;
    let mut store = CrossEdgeStore::new();
    let mut count = 0;
    'outer: for i in 0..side {
        for j in 0..side {
            store.set(i, j, 0.5);
            CrossStore::touch(&mut store, i, j, 1);
            count += 1;
            if count >= n_edges {
                break 'outer;
            }
        }
    }
    store
}

/// Build a dense gestalt graph: n kernels per modality, require_class_match=false,
/// each kernel pair co-activates → O(n²) cross edges bounded by p1.
fn make_graph_dense(n: usize, d: usize) -> DefaultGestaltGraph {
    let mut cfg = GestaltConfig::default();
    cfg.cross.require_class_match = false;
    cfg.cross.p1 = Some((n * 2) as u64);
    let mut g = DefaultGestaltGraph::new(HashEdgeStore::new(), HashEdgeStore::new(), d, d, &cfg);
    // Two passes: all kernels born first, then cross-strengthen saturates
    for i in 0..n {
        let x: Vec<f64> = (0..d)
            .map(|j| (i * d + j) as f64 * 10.0)
            .chain((0..d).map(|j| (i * d + j) as f64 * 20.0))
            .collect();
        g.tick(&x, Some((i % 8) as u32), i as u64, &cfg, DecayMode::Apply);
    }
    for i in 0..n {
        let x: Vec<f64> = (0..d)
            .map(|j| (i * d + j) as f64 * 10.0)
            .chain((0..d).map(|j| (i * d + j) as f64 * 20.0))
            .collect();
        g.tick(
            &x,
            Some((i % 8) as u32),
            (n + i) as u64,
            &cfg,
            DecayMode::Apply,
        );
    }
    g
}

fn bench_gestalt_tick_large(c: &mut Criterion) {
    let mut group = c.benchmark_group("gestalt_tick_large");
    // Reduced sample size — setup cost is high at large n
    group.sample_size(10);
    let nd_pairs: &[(usize, usize)] = &[(5_000, 16), (10_000, 16), (5_000, 64), (10_000, 64)];
    for &(n, d) in nd_pairs {
        let cfg = GestaltConfig::default();
        let x: Vec<f64> = (0..d)
            .map(|i| i as f64 * 0.005)
            .chain((0..d).map(|i| i as f64 * 0.003))
            .collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter_batched(
                || make_graph(n, d),
                |mut g| {
                    g.tick(
                        black_box(&x),
                        black_box(Some(0)),
                        black_box(99999),
                        black_box(&cfg),
                        DecayMode::Apply,
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_cross_scale_all(c: &mut Criterion) {
    let mut group = c.benchmark_group("cross_scale_all");
    for &n_edges in &[1_000usize, 10_000, 100_000, 500_000] {
        group.bench_function(BenchmarkId::new("edges", n_edges), |b| {
            b.iter_batched(
                || make_cross_store(n_edges),
                |mut store| CrossStore::scale_all(black_box(&mut store), black_box(0.99)),
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_cross_prune_inactive(c: &mut Criterion) {
    let mut group = c.benchmark_group("cross_prune_inactive");
    for &n_edges in &[1_000usize, 10_000, 100_000, 500_000] {
        group.bench_function(BenchmarkId::new("edges", n_edges), |b| {
            b.iter_batched(
                || make_cross_store(n_edges),
                // current_tick=1000, p1=500 → edges touched at tick 1 survive (1000-1=999 > 500 → pruned)
                // use p1=u64::MAX to bench iteration cost without removal cost
                |mut store| {
                    CrossStore::prune_inactive(
                        black_box(&mut store),
                        black_box(1000),
                        black_box(u64::MAX),
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_cross_apply_increments(c: &mut Criterion) {
    let mut group = c.benchmark_group("cross_apply_increments");
    for &n_edges in &[1_000usize, 10_000, 100_000] {
        let side = (n_edges as f64).sqrt().ceil() as usize + 1;
        // All deltas hit existing edges (update path, not insert path)
        let deltas: Vec<(usize, usize, f64)> = (0..side)
            .flat_map(|i| (0..side).map(move |j| (i, j, 0.05)))
            .take(n_edges)
            .collect();
        let cfg = GestaltConfig::default().cross;
        group.bench_function(BenchmarkId::new("edges", n_edges), |b| {
            b.iter_batched(
                || make_cross_store(n_edges),
                |mut store| {
                    CrossStore::apply_increments(
                        black_box(&mut store),
                        black_box(&deltas),
                        black_box(&cfg),
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_gestalt_tick_dense(c: &mut Criterion) {
    let mut group = c.benchmark_group("gestalt_tick_dense");
    group.sample_size(10);
    // Dense: require_class_match=false → many cross edges built up
    let nd_pairs: &[(usize, usize)] = &[(100, 16), (500, 16), (1_000, 16)];
    for &(n, d) in nd_pairs {
        let mut cfg = GestaltConfig::default();
        cfg.cross.require_class_match = false;
        let x: Vec<f64> = (0..d)
            .map(|i| i as f64 * 0.005)
            .chain((0..d).map(|i| i as f64 * 0.003))
            .collect();
        group.bench_function(BenchmarkId::new("NxD", format!("{n}x{d}")), |b| {
            b.iter_batched(
                || make_graph_dense(n, d),
                |mut g| {
                    g.tick(
                        black_box(&x),
                        black_box(Some(0)),
                        black_box(99999),
                        black_box(&cfg),
                        DecayMode::Apply,
                    )
                },
                BatchSize::SmallInput,
            )
        });
    }
    group.finish();
}

fn bench_cross_propagate_soft(c: &mut Criterion) {
    let mut group = c.benchmark_group("cross_propagate_soft");
    // n_edges ~ n * 5 (realistic density after training)
    for &n in &[100usize, 1_000, 10_000] {
        let n_edges = n * 5;
        let store = make_cross_store(n_edges);
        // Simulate n/10 active modal1 kernels each with score 0.5
        let active_n = (n / 10).max(1);
        let modal1_scores: Vec<(usize, f64)> = (0..active_n).map(|i| (i, 0.5)).collect();
        group.bench_function(format!("{n}kernels_{n_edges}edges"), |b| {
            b.iter(|| {
                cross_propagate_soft(black_box(&store), black_box(&modal1_scores), black_box(0.5))
            })
        });
    }
    group.finish();
}

fn make_modal_network(n: usize, d: usize) -> (ModalNetwork, Vec<Vec<f64>>) {
    let cfg = GestaltConfig::default();
    let cross_cfg = cfg.cross.clone();
    let mut net = ModalNetwork::new(cross_cfg);

    let m0: ConfiguredGestaltModality<
        HashEdgeStore<usize>,
        HashEdgeStore<usize>,
        DefaultKernelStore,
        DefaultKernelStore,
    > = ConfiguredGestaltModality::new(
        HashEdgeStore::new(),
        HashEdgeStore::new(),
        d,
        d,
        cfg.clone(),
    );
    let m1: ConfiguredGestaltModality<
        HashEdgeStore<usize>,
        HashEdgeStore<usize>,
        DefaultKernelStore,
        DefaultKernelStore,
    > = ConfiguredGestaltModality::new(
        HashEdgeStore::new(),
        HashEdgeStore::new(),
        d,
        d,
        cfg.clone(),
    );
    net.add_modality(Box::new(m0));
    net.add_modality(Box::new(m1));
    net.connect(0, 1).unwrap();
    net.connect(1, 0).unwrap();

    // Each ConfiguredGestaltModality has dim1=d, dim2=d, so tick expects x of len 2*d.
    for i in 0..n {
        let x0: Vec<f64> = (0..2 * d).map(|j| (i * d + j) as f64 * 10.0).collect();
        let x1: Vec<f64> = (0..2 * d).map(|j| (i * d + j) as f64 * 20.0).collect();
        let inputs_t = [
            ModalInput {
                class: Some((i % 4) as u32),
                event_time: i as u64,
            },
            ModalInput {
                class: Some((i % 4) as u32),
                event_time: i as u64,
            },
        ];
        net.tick(&[x0.as_slice(), x1.as_slice()], &inputs_t);
    }

    let x0: Vec<f64> = (0..2 * d).map(|i| i as f64 * 0.001).collect();
    let x1: Vec<f64> = (0..2 * d).map(|i| i as f64 * 0.002).collect();
    (net, vec![x0, x1])
}

fn bench_modal_network_tick(c: &mut Criterion) {
    let mut group = c.benchmark_group("modal_network_tick");
    group.sample_size(20);
    for &n in &[100usize, 1_000] {
        for &d in &[64usize, 256] {
            group.bench_function(format!("{n}x{d}"), |b| {
                b.iter_batched(
                    || make_modal_network(n, d),
                    |(mut net, xs)| {
                        let inputs = [
                            ModalInput {
                                class: Some(0),
                                event_time: (n as u64) + 1,
                            },
                            ModalInput {
                                class: Some(0),
                                event_time: (n as u64) + 1,
                            },
                        ];
                        // xs[i] is Vec<f64>; must use .as_slice() — &xs[i] is &Vec<f64>,
                        // which does not coerce to &[f64] inside a slice literal.
                        net.tick(
                            black_box(&[xs[0].as_slice(), xs[1].as_slice()]),
                            black_box(&inputs),
                        )
                    },
                    BatchSize::SmallInput,
                )
            });
        }
    }
    group.finish();
}

#[cfg(not(feature = "simd"))]
criterion_group!(
    benches,
    bench_gestalt_tick,
    bench_gestalt_tick_sparse,
    bench_gestalt_tick_no_class_match,
    bench_compact_reindex,
    bench_recall_from,
    bench_recall_from_modal2,
    bench_gestalt_tick_large,
    bench_gestalt_tick_dense,
    bench_cross_scale_all,
    bench_cross_prune_inactive,
    bench_cross_apply_increments,
    bench_cross_propagate_soft,
    bench_modal_network_tick,
);

#[cfg(feature = "simd")]
criterion_group!(
    benches,
    bench_gestalt_tick,
    bench_gestalt_tick_sparse,
    bench_gestalt_tick_no_class_match,
    bench_compact_reindex,
    bench_recall_from,
    bench_recall_from_modal2,
    bench_recall_simd,
    bench_gestalt_tick_large,
    bench_gestalt_tick_dense,
    bench_cross_scale_all,
    bench_cross_prune_inactive,
    bench_cross_apply_increments,
    bench_cross_propagate_soft,
    bench_modal_network_tick,
);

criterion_main!(benches);
