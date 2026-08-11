# Analysis: AN-2 — Approximation Error Bound for Growth Rule ✓ DONE

**Status:** Complete (2026-08-11)

**Outputs:**
- `docs/theory.md` — formal approximation error bound, RKHS framework, practical `p1_kernel` guidance
- `.claude/sota/regret-bound-analysis.md` — framework mapping, caveats, recommended ranges

**Key findings:**
- Correct framework: sparse GP / RKHS approximation (Csató & Opper 2002, Engel et al. 2002) — not Forgetron regret
- Approximation error = O(θ_k) in RKHS norm; support set size = O(1/θ_k²) worst case
- Forgetron kept as analogy only for extinction mechanism — not a proof
- Open gap: no formal retrieval quality bound under Hebbian post-insertion dynamics
- `p1_kernel` recommended range documented in `docs/theory.md` §practical guidance

**Next:** AN-1 and AN-3 unblocked but require B14 bench harness for meaningful numbers.
