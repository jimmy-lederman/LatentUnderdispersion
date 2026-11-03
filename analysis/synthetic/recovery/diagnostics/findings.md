# Section 6.2 (parameter recovery) — assessment, 2026-08-09

**Decision: no changes made to the §6.2 models or experiments.** No reviewer raised
§6.2, the hyperprior that helped §6.3/§7.1 measured as inert here, and the saved runs
are defensible apart from two cells (below). This note records the evidence so the
question does not have to be re-opened from scratch.

Nothing in `models/other_models/OrderStatisticPoissonUnivariatePrior.jl` or
`OrderStatisticNegBinUnivariate1.jl` was modified.

---

## 1. The question: does the hierarchical Gamma rate help §6.2?

It helped the NB models in §6.3/§7.1 (p bias 0.32 → 0.25). Tested here on the real
§6.2 NB configurations (N=500, D=5, types 1/2/3 × p\* ∈ {.25,.5,.75}), 4 chains ×
3000 draws after 5000 burn-in, crossed with griddy-init on/off. Applied at script
level via `newb()` so the A/B runs against unmodified models.

**Answer: no.**

- Recovery of p: hierarchical rate closer to truth in **8 of 18** cells — a coin flip.
- Mixing: ESS(p) median 15.5 → 16.0 (out of 12,000 draws); R̂(p) median 2.44 → 2.22,
  worst 8.05 → 7.14. Differences are inside the noise of chains that have not converged.
- Poisson: most rows are numerically **identical** between fixed and hierarchical b.

### Why it does not carry over (`rate_decomposition.jl`)

Share of the Gamma posterior rate contributed by the prior rate:

| | posterior rate | prior-rate share |
|---|---|---|
| §6.2 univariate NB | `b + N·D·log(1/p)` | **2.3e-5 – 3.4e-5** |
| §6.3 matrix NB | `d + D·log(1/p)` | **1.0e-2** |

Two reasons:

1. **Arithmetic.** The N=500 multiplier in the univariate rate swamps the prior rate;
   its share is ~300× smaller than in the matrix model.
2. **No pooling.** In §6.3 the conjugate update is `Gamma(e0 + n_V·c, ·) = Gamma(61, ·)`
   over the 60 entries of V — d is sharply determined and acts as a genuine shared
   scale that the whole factor matrix trades against p. In §6.2 there is a single
   scalar r, so the update is `Gamma(e0 + a, ·) = Gamma(2, ·)`, nearly as diffuse as
   its own prior. It adds noise rather than structure.

The hyperprior needs something to pool over. The univariate models have nothing.

---

## 2. Identification, established by profile likelihood

Read-only diagnostics; no sampler involved.

**NB p is properly identified at N=500** (`profile_p_negbin.jl`). 95% profile
intervals (r maximized out): ±0.03 at p\*=.25, ±0.06 at p\*=.5, ±0.10 at p\*=.75,
with p̂ on truth in all 9 cells. So the wide, disagreeing MCMC posteriors for p are a
**sampling artefact, not weak identification**. N=5000 tightens these ~3×.

**Poisson D depends entirely on which order statistic** (`profile_D_poisson.jl`):

| config | profile shape | implication |
|---|---|---|
| median, all D | sharp | D identified; recovery works |
| min/max, D\*=1 | true D wins by 17 (min) / 33 (max) log units | identified — any failure is the sampler |
| min/max, D\*=5 | flat: D∈{3..7} within ~4 log units | genuinely weakly identified |
| min/max, D\*=9 | flat: D∈{7..15} within ~2 log units | genuinely weakly identified |

"The median order statistic identifies D; the extremes largely do not" is a real
finding, not a retreat.

---

## 3. State of the SAVED runs (what is actually in the paper)

From `revison_experiments/poissonsamples/` and `nbsamples/`, 8 chains each. The
published runs used `constantinit=Dict("D"=>1)`, i.e. every chain starts at D=1 —
which accidentally rescues the D\*=1 cells and traps two others.

**Defensible as published:** all three median cells (D modes exactly 1, 5, 9;
μ 49.5–50.0), all three max cells (D 1.00, 5.81, 8.81 — consistent with the flat
profile), and every NB parent mean (48.99–50.39 against a true 50).

**Wrong — two cells, both Poisson min:**

| cell | published | truth | cause |
|---|---|---|---|
| min, D\*=5 | D ≈ 1.49, μ = **42.88** | D=5, μ=50 | 7 of 8 chains trapped at D=1 |
| min, D\*=9 | D ≈ 5.20, μ = **45.10** | D=9, μ=50 | chains split 4 at D=1, 4 at D=8–9 |

The μ error (42.9 and 45.1 against 50) is the visible part in the figure.

NB p is noisy but not badly biased: worst is min at p\*=0.50 reporting 0.569 with
chains spread 0.54–0.65.

---

## 4. Known fix, deliberately not implemented

Both failure modes are ridge/coordinate-trap problems that a **joint update would
fix** — (D, μ) blocked for the Poisson, (r, p) for the NB. With N in the hundreds
both full conditionals are near-degenerate, so one-at-a-time Gibbs is effectively a
deterministic coordinate map and can park on a non-modal pair.

A prototype joint (D, μ) Metropolis move was built and validated against exact
grid-truth (P(D) within 0.008 against a 0.016 MC tolerance; E[μ|D] within 0.007,
all three order types) before being reverted as out of scope. It cleared every
trapped chain at ~10% runtime cost. Recorded here only so the option is costed if
§6.2 is ever revisited — it is **not** in the codebase.

Note that brute force is *not* a substitute for the min cells: R̂ = Inf on D means
individual chains are frozen, and freezing is absorbing on any practical timescale.
Longer runs would fix the NB p mixing (ESS(p) ≈ 15 per 12k draws → ~320k draws for
ESS ≈ 400, roughly 8 min/config) but not the Poisson min traps.

---

## 5. Files

| file | what it does |
|---|---|
| `diagnose_62.jl` | the fixed-b vs hierarchical-b A/B harness; output in `diagnose_62_out.txt` |
| `rate_decomposition.jl` | prior-rate share, §6.2 vs §6.3 |
| `profile_p_negbin.jl` | profile likelihood over NB p at N=500 and N=5000 |
| `profile_D_poisson.jl` | profile likelihood over Poisson D |

All are read-only with respect to the models. `diagnose_62.jl` implements the
hyperprior at script level precisely so the baseline stays untouched.
