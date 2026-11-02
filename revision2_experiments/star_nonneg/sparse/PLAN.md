# Sparse-prior experiment: the cost of losing conjugacy

## Claim

Order statistic models keep exact conjugate updates for **any** Dirichlet
concentration `a` and gamma shape `c`:

    theta_k | counts ~ Dirichlet(a + n_.k)
    phi_kj  | counts ~ Gamma(c + y_.j, d + sum_i theta_ik)

STAR-NN's Gibbs updates are exact **only** at `a = c = 1`. Verified in
`models/STARmodels/revision2/STARMFNN.jl`:

* `update_U!` — the mass-shift conditional on `[0, s]` is proportional to
  `exp(-A t^2 / 2 + B t)`, a truncated normal *only because* Dir(1) is flat on
  the simplex. Under Dir(a) it gains `t^(a-1) (s-t)^(a-1)`.
* `update_V!` — the line `B = B/sigma2 - drate` absorbs the gamma rate into the
  linear term, which works *only because* Gamma(1,d) is an exponential. Under
  Gamma(c,d) it gains `t^(c-1)`.

Sparsity (`a, c < 1`) is the sharp case: both extra factors diverge at the
boundary, which is exactly where a Gaussian proposal has no mass.

## What the claim is NOT

Sampling does not become impossible, and a referee will know it. Exact samplers
exist and should be acknowledged:

* U: propose `t ~ s * Beta(a,a)`, accept w.p. `exp(-A t^2/2 + Bt) / sup`.
* V: propose from the `Gamma(c,d)` prior, accept w.p. the same Gaussian factor
  over `exp(B^2 / 2A)`.

Both are correct; both collapse in acceptance as the likelihood grows
informative (large A). The defensible claim is therefore about COST, not
feasibility: the plug-in conjugate update disappears and every replacement is
paid for in acceptance rate, wall-clock, or mixing.

## DGP (done)

`make_sparse_data.jl` writes `data/SparseCMP{factor,U_NK,V_KM}.csv`.
20x20, K=3, CMP with nu=2, seed 20260812.

Sparsity in U comes from an explicit SUPPORT, not a small Dirichlet
concentration. A concentration below 1 over all 20 rows is degenerate: it puts
60-85% of a factor's mass on a SINGLE row, which is a spike, not a sparse
factor. Instead each factor is active on `SU = 4` rows inside its block, roughly
evenly, and negligible elsewhere. V stays comparatively dense because sparse U
times sparse V leaves mu at zero over 80% of cells -- a degenerate matrix rather
than a sparse one -- and the off-block weight supplies the background level.

Calibrated against the dense Section 6.3 data (`CMPfactor.csv`):

| | dense | sparse |
|---|---|---|
| mu mean | 6.00 | 5.92 |
| Y mean | 1.76 | 1.30 |
| Y zeros | 20.8% | 59.2% |
| U entries < 0.01 | 66.7% | 80.0% |
| largest loading per factor | 0.172 | 0.456 |

Matched on level, genuinely sparser in structure.

## Next: samplers (both, per decision)

1. **Independence MH** — propose from the `a = c = 1` truncated-normal
   conditional already implemented, accept on the ratio of the power factors.
   Acceptance should degrade as `a, c` fall.
2. **Slice sampling** — handles the boundary singularity; costs several density
   evaluations per update.

Report whichever does better, so the comparison cannot be called a strawman.

**Validation gate:** Geweke and Schein tests on each new sampler BEFORE any
production run. An unvalidated update has burned us before.

## Fit grid

`a = c in {1, 0.5, 0.25, 0.1}`, with `a = c = 1` the conjugate baseline.
Models: MedPois, Poisson, STAR-NN, plus STAR-G as a control whose Gaussian
priors do not change at all. ~50 seeds.

## Metrics

Acceptance rate vs `a`; bulk/tail ESS **per second** (the headline -- MH steps
are cheap but mix worse, so wall-clock alone understates the cost); wall-clock
per 1000 iterations; rank-normalized R-hat; info rate; cosine recovery.

## Risk

This can come out the other way: a well-tuned slice sampler may handle `a = 0.1`
fine, in which case the modularity argument rests on implementation effort
rather than performance. Framed as "measure the cost of losing conjugacy" so
either outcome is reportable and we are not fishing.

## Citation

Wallach, Mimno & McCallum, "Rethinking LDA: Why Priors Matter" (2009), for why
the concentration is a substantive modeling choice. VERIFY it supports the
specific claim it is attached to before citing.

---

# Findings so far (samplers built and validated)

`models/STARmodels/revision2/STARMFNNsparse.jl` implements STAR-NN for general
`a` and `c` with three samplers (`:exact`, `:mh`, `:slice`). STARMFNN.jl is
untouched: it is validated and used by the finished Section 6.3 sweep, so it
must stay bit-identical.

## MH acceptance collapses as the prior sharpens

Measured on 20x20, K=3, over 100 sweeps after 50 burn-in:

| a = c | accept (U) | accept (V) |
|---|---|---|
| 1.00 | n/a (exact) | n/a (exact) |
| 0.50 | 0.724 | 0.779 |
| 0.25 | 0.508 | 0.435 |
| 0.10 | 0.207 | 0.139 |

## Cost per effective draw, 1-D conditionals

Thinning needed for KS-indistinguishability from exact rejection draws:

| a = c | MH | slice |
|---|---|---|
| 0.50 | 10-50 | 10 |
| 0.25 | 50-5000 | 10 |

Slice dominates MH by 25-500x at a = 0.25. Independent ESS measurement agrees:
at a = 0.25, MH needs ~150 iterations per effective draw and slice ~30; at
a = 0.10, MH ~290 and slice ~100.

## Two traps hit while validating -- do not repeat

**1. KS needs independent samples.** The first validation pass recorded from
iteration 1 with no burn-in and no thinning, and flagged BOTH samplers as wrong
at every setting. That was an artifact of autocorrelation, not a bug -- the same
trap that produced false Geweke failures earlier in this project. Burn-in and
thinning are built into the test now.

**2. The "exact" reference is itself biased at a = 0.1.** Rejection sampling
proposes from Beta(a,a); at a = 0.1, 1.28% of those draws underflow to exactly
1.0 in Float64 and 3.2% fall below 1e-12. The reference skipped them, so it was
not sampling the target, and the resulting KS failures at a = 0.1 said nothing
about the samplers. Conclusions at a = 0.1 from that test are void. a = 0.25 is
clean (0.003% underflow) and a = 0.5 is exact.

## The structural point this exposes

At a = 0.1 the conditional's mass genuinely concentrates within machine epsilon
of the simplex boundary -- that is a property of the target, not of any sampler.
The order statistic models never meet it: their conditional is
Dirichlet(a + counts), so wherever the data allocate any mass the effective
concentration exceeds 1 and the singularity is regularized away. STAR's
conditional keeps the raw `t^(a-1)` factor no matter how informative the data
are, because the Gaussian likelihood multiplies rather than conjugates. That is
a sharper version of the modularity claim than "STAR needs MH".

## Decisions recorded

* Separate model file, so the production STARMFNN stays bit-identical.
* Both samplers implemented, per instruction; slice is the one to headline,
  since fielding the weaker of the two would be a strawman.
* Validate against an INDEPENDENT exact reference, not the two samplers against
  each other, so a shared bug cannot pass.
* The sparse DGP is built but NOT yet needed for these results, which are
  conditional-level. Whether the full fit experiment uses it is still open.

## Next

Full fit comparison at a = c in {1, 0.5, 0.25}, dropping 0.1 as numerically
degenerate (or including it with the underflow caveat stated). Models: MedPois,
Poisson, STAR-NN (slice), STAR-G. Metrics: bulk/tail ESS per second, wall-clock,
rank-normalized R-hat, info rate, cosine. Geweke/Schein on the full model before
production.

---

# Full-model results (dense CMP, 10 seeds, 4 chains x 2000 after 2000 warmup)

## Decision: run on the DENSE CMP data, not the sparse DGP

A first pass on SparseCMP confounded two effects. STAR fits that data badly
whatever the hyperparameters (info rate -1.73 against MedPois -0.97) because 59%
of entries are zero and the STAR zero bin censors heavily, and the control
STAR-G did not converge at baseline. That mixes a FIT story into what is meant
to be a COMPUTATIONAL one. On the dense CMP data all models are competitive at
a = c = 1 (established by the Section 6.3 sweep), so varying a and c changes one
thing only. The sparse DGP is kept for later use; it is not needed for this
claim.

## Headline: ESS per second

Mean over 10 seeds. Every model is given the same a and c.

| a = c | Poisson | MedPois | STAR-NN slice | STAR-NN MH |
|---|---|---|---|---|
| 1.00 | 757 | 67 | 340 | 341 |
| 0.50 | 625 | 55 | 157 | 119 |
| 0.25 | 492 | 43 | 56 | 16 |

Degradation from a = 1 to a = 0.25, paired within seed:

| model | factor |
|---|---|
| Poisson | 1.5x +/- 0.1 |
| MedPois | 1.6x +/- 0.1 |
| STAR-NN slice | 6.1x +/- 0.2 |
| STAR-NN MH | 21.4x +/- 2.4 |

The sparse posterior is harder for EVERY model -- the conjugate ones lose about
1.5x. Isolating the part attributable to losing conjugacy: 6.1/1.6 ~ 3.8x with
the better sampler, 21.4/1.6 ~ 13x with the natural one.

## MH does not merely slow down, it stops working

Rank-normalized R-hat, mean over seeds, and the fraction of seeds exceeding 1.05:

| a = c | Poisson | MedPois | STAR-NN slice | STAR-NN MH |
|---|---|---|---|---|
| 1.00 | 1.008 (0%) | 1.016 (0%) | 1.008 (0%) | 1.008 (0%) |
| 0.50 | 1.010 (0%) | 1.024 (0%) | 1.020 (0%) | 1.073 (30%) |
| 0.25 | 1.018 (0%) | 1.051 (60%) | 1.044 (20%) | 1.821 (100%) |

Independence MH fails to converge on EVERY seed at a = 0.25. Slice stays valid
(mean 1.044) and is the sampler to report; fielding MH as the implementation
would be a strawman, which is why both were built.

## Honest caveat

MedPois exceeds R-hat 1.05 on 60% of seeds at a = 0.25 -- worse than STAR-NN
slice at 20%. Sparse hyperparameters make the posterior harder for the order
statistic models too. What they do NOT pay is the ESS/s penalty: 1.6x against
6.1x. The claim is therefore about the cost of the UPDATE, not about the order
statistic models being immune to sparse priors.

## Validation

* 1-D conditionals vs exact rejection draws: `validate_samplers.jl`
* Whole model, Schein joint test: `validate_schein_sparse.jl` -- 5/5 pass,
  including both samplers at a = c = 0.5 and 0.25
* MH and slice are bit-identical at a = c = 1 (both branch to the exact draw),
  which the results confirm

## Known limitation in this script

`run_sparse_cells.jl` computes cosine from a plain posterior mean with no
per-draw label-switch alignment, so its cosine column is unreliable and swings
between seeds. ESS/s and R-hat are the metrics this experiment is for. Use
`cluster/recompute_cosine.jl` if recovery is wanted here.

---

# Pushing a and c below 0.25

## A real bug the extension exposed

At a = 0.01 the MH branch died with `log(-1.79e-14)`. `truncgauss` can return a
value a rounding error outside [0, s], and the power-factor ratio takes the log
of `s - prop`. Fixed with a clamp to [4*eps(s), s - 4*eps(s)], skipping the move
when the interval is narrower than that. The V branch got the analogous guard on
its lower end.

The clamp is not cosmetic: below roughly a = 0.05 the conditional's mass
genuinely lies within machine epsilon of the simplex boundary, so Float64 cannot
represent it faithfully however the update is written. That is a property of the
TARGET, not of the sampler.

## MH becomes wrong, not merely slow

Schein joint test, small model, 4000 replicates at nthin = 20:

| a = c | MH | slice |
|---|---|---|
| 0.50 | PASS (p = 0.58) | PASS (p = 0.31) |
| 0.25 | PASS (p = 0.29) | PASS (p = 0.45) |
| 0.10 | PASS (p = 0.10) | PASS (p = 0.14) |
| 0.05 | PASS (p = 0.44) | PASS (p = 0.61) |
| 0.01 | **FAIL** (Bonferroni 0.010; var(U_NK) p = 0.001) | PASS (p = 0.28) |

MH is valid down to a = 0.05 and invalid at 0.01. That matches its behaviour:
at a = 0.01 the MH chain wanders to U entries of 1e-163, where the clamp starts
to bias it, while slice stays near 1e-16.

Strictly the failure is of "MH as implementable in Float64" rather than of MH in
exact arithmetic -- but since the clamp was required to stop it crashing, that
distinction does not help a practitioner.

## Consequence for what gets reported

Slice is the sampler to headline: valid at every setting tested, 0.01 included.
MH is reported as the natural implementation that is NOT good enough -- it costs
21x at a = 0.25 and fails validation at 0.01. Fielding only MH would be a
strawman; fielding only slice would hide that the obvious implementation breaks.

## Longer run

The 2000-draw results are kept in `results_short2000/`. The production grid is
a = c in {1, 0.5, 0.25, 0.1, 0.05, 0.01} x {poisson, medpois, starnn_slice,
starnn_mh} x 10 seeds, at 4 chains x 6000 draws after 6000 warmup -- 3x the
earlier budget, so the models being compared have converged rather than being
compared mid-transient.

---

# Extended grid, long run: 240 cells, 10 seeds, 4 chains x 6000 after 6000 warmup

## Where the comparison is valid at all

Fraction of seeds with rank-normalized R-hat > 1.05:

| a = c | Poisson | MedPois | STAR-NN slice | STAR-NN MH |
|---|---|---|---|---|
| 1.00 | 0.0 | 0.0 | 0.0 | 0.0 |
| 0.50 | 0.0 | 0.0 | 0.0 | 0.1 |
| 0.25 | 0.0 | 0.0 | 0.0 | **1.0** |
| 0.10 | 0.0 | 0.6 | 0.2 | 1.0 |
| 0.05 | 0.7 | 1.0 | 1.0 | 1.0 |
| 0.01 | 1.0 | 1.0 | 1.0 | 1.0 |

**Below a = 0.05 NOTHING converges, conjugate or not.** Poisson's mean R-hat is
1.86 at a = 0.01 and MedPois's is 1.98. Tripling the budget did not fix it. At
those settings the posterior itself is hard -- the near-degenerate simplex
geometry, not the update rule -- so results there say nothing about conjugacy
and must not be used for the claim. STAR-NN MH's R-hat at a = 0.01 is 1.2e14,
which is total breakdown and matches its Schein FAIL.

The clean window is **a = c in {1, 0.5, 0.25}**, where Poisson, MedPois and
STAR-NN slice all converge on every seed.

## Cost inside the clean window

ESS/s relative to a = c = 1, paired within seed:

| model | 0.50 | 0.25 |
|---|---|---|
| Poisson | 1.3x | 1.9x |
| MedPois | 1.3x | 1.8x |
| STAR-NN slice | 2.3x | 6.6x |
| STAR-NN MH | 3.1x | 23.1x (does not converge) |

The conjugate models lose about 1.9x at a = 0.25 simply because the posterior is
harder. STAR-NN slice loses 6.6x, so the part attributable to losing conjugacy
is roughly **3.5x**. MH loses 23x and fails to converge on every seed.

MH acceptance over the grid: 0.75, 0.52, 0.27, 0.17, 0.12 at a = 0.5 down to
0.01.

## A limitation to state plainly

On the DENSE CMP data a sparse prior is misspecified, and it shows: MedPois's
info rate degrades monotonically from -1.488 at a = 1 to -1.632 at a = 0.01. A
referee can fairly ask why anyone would impose a prior that hurts.

Answering that needs the sparse DGP after all -- to show a regime where a < 1
IMPROVES fit, so that the computational cost is a cost worth caring about. The
dense data isolates the computational effect cleanly, which is why the headline
numbers come from it; the sparse data is what motivates wanting the prior. Both
are therefore probably needed, contrary to the earlier decision to shelve the
sparse DGP.

## Decisions recorded

* Clean window is a >= 0.25; below 0.05 no model converges and no conjugacy
  claim can be made from that region.
* Slice headlines; MH is reported as the natural implementation that fails,
  both on cost (23x) and on validity (Schein FAIL at 0.01).
* The 2000-draw run is archived in `results_short2000/`; the 6000-draw run in
  `results/` supersedes it.

---

# CORRECTION: the first STAR results used the wrong bins

`STARMFNNsparse.jl` was built on `STARMFNN.jl` (CEIL binning, zero bin
(-inf, g(0)]). Section 6.3 fits `STARMFNNF` (`STARMFNNfloor.jl`, FLOOR binning,
zero bin (-inf, g(1)]). The `f` in the registry name `starnnf_id` is exactly this
distinction, and it was visible in cell_lib.jl when the hyperparameters were
checked there.

Ceil binning with mu constrained non-negative caps
P(Y = 0) = Phi((0 - mu)/sigma) at 1/2. It therefore CANNOT fit data with more
than half zeros at any parameter setting.

## What this invalidated

The claim that STAR degrades on sparse count data. The sparse dataset is 59%
zeros, above the ceil model's structural ceiling, so its info rate of -1.73,
cosine of 0.41 and R-hat of 1.6 measured the wrong bins, not STAR. **Withdrawn.**
Those cells are quarantined in `results_ceilbug/`.

## What survived, and why

The U and V conditionals -- where conjugacy breaks -- are identical under both
conventions; STARMFNNfloor.jl literally reuses STARMFNN's `update_U!` and
`update_V!` through a shim, and binning enters only via `update_Z!` and the pmf.
So the sampler work, the 1-D validation against exact rejection draws, and the
Schein results all stand. Re-running Schein on the corrected model reproduced the
same pattern: PASS to a = 0.05, MH FAIL at 0.01, slice PASS.

Verified after porting: at a = c = 1 the corrected model is bit-identical to
production STARMFNNF -- forward draws equal, U/V/sigma2 differing by exactly 0
after 60 sweeps, log-pmf to 10 decimals. Its forward samples now produce 62%
zeros, which the ceil version structurally could not.

## Corrected numbers (dense CMP, 10 seeds, 4 chains x 6000 after 6000)

ESS/s, with the superseded ceil figures in brackets:

| a = c | Poisson | MedPois | STAR-NN slice | STAR-NN MH |
|---|---|---|---|---|
| 1.00 | 1128 | 57 | 409 [421] | 409 [417] |
| 0.50 | 903 | 46 | 240 [184] | 178 [136] |
| 0.25 | 627 | 33 | 106 [64] | 28 [19] |

Paired degradation from a = 1 to a = 0.25: Poisson 1.9x, MedPois 1.8x,
slice **3.9x** [was 6.6x], MH **15.8x** [was 23.1x].

**The conjugacy penalty in the clean window is therefore about 2x excess over
the conjugate models, not the 3.5x reported before.** MH still fails to converge
on every seed at a <= 0.25. Slice's info rate tracks Poisson (-1.587 against
-1.585 at a = 0.25), consistent with Section 6.3.

## Still open

Whether STAR degrades on genuinely sparse data is now UNANSWERED, not answered
in the negative. It needs re-running with floor binning, which the ceil ceiling
made impossible to assess.

---

# Sparse data, re-run with correct floor binning (10 seeds, 4 chains x 6000)

## The sparse-data claim is withdrawn in full

Info rate at a = c = 1, where every update is exact and no sampler is involved:

| model | ceil (buggy) | floor (correct) |
|---|---|---|
| MedPois | -0.970 | -0.920 |
| Poisson | -1.133 | -1.043 |
| STAR-NN | **-1.726** | **-1.064** |

The gap to MedPois falls from 0.76 nats to 0.14, and STAR-NN lands within 0.02
of Poisson. R-hat on sparse data is 1.005 against 1.002 on dense -- no
degradation. STAR does NOT uniquely struggle on sparse data; the earlier result
was the ceil ceiling on P(Y = 0).

## The re-run fixes the motivation problem

On the sparse DGP a sparse prior IMPROVES fit for every model:

| model | a = 1 | 0.5 | 0.25 |
|---|---|---|---|
| MedPois | -0.920 | -0.884 | **-0.869** |
| Poisson | -1.043 | -0.970 | **-0.943** |
| STAR-NN slice | -1.064 | -1.031 | **-1.014** |

On dense data it hurts (MedPois -1.488 -> -1.548). So the sparse DGP earns its
place: it is the regime where a < 1 is the right modelling choice, which answers
the obvious objection that nobody would impose a prior that costs them fit.

## And the conjugacy penalty is LARGER where the prior is warranted

ESS/s degradation from a = 1 to a = 0.25:

| model | sparse data | dense data |
|---|---|---|
| Poisson | 1.07x | 1.9x |
| MedPois | 1.25x | 1.8x |
| STAR-NN slice | **6.3x** | 3.9x |
| STAR-NN MH | 24x (diverges) | 15.8x |

Excess over the conjugate models is 5-6x on sparse data against about 2x on
dense. All models except MH are converged at a = 0.25 on sparse data
(R-hat 1.005 / 1.017 / 1.019 against MH's 1.796).

## The argument this supports

On data where a sparse prior demonstrably helps, the order statistic models
absorb it at ~1.2x cost while STAR pays ~6x with a well-tuned slice sampler and
fails to converge with the natural MH implementation. Both datasets are needed:
sparse to show the prior is worth wanting, dense to show the cost is not an
artifact of the data.

---

# Making sparse a work: it is an INFORMATION problem

Three hypotheses tested at a = c = 0.05, two wrong:

**1. Prior scale collapse -- WRONG.** E[V] = c/d falls with the shape, so the
prior mean of mu collapses (1.13 at c = 1, 0.06 at c = 0.05 against data mean
1.76). Pinning d = c fixes the mean but not the median (a Gamma(0.05, 0.05) draw
is still ~0), and made STAR's R-hat WORSE at a = 0.25 (1.042 -> 1.271).

**2. Better initialization -- PARTIAL, and harmful elsewhere.** Initializing from
a well-conditioned distribution (U ~ Dir(1), V ~ Gamma(1, scale) with the scale
set so E[mu] = mean(Y)) while keeping the sparse prior for the run helps STAR
(R-hat 1.376 -> 1.148 at a = 0.05; 1.854 -> 1.483 at 0.01) but HURTS the
conjugate models (MedPois 1.120 -> 1.393), because they start dense and must
shrink. Nothing reaches 1.05.

**3. Matching the DGP's sparsity to the prior -- WRONG, and backwards.** Making
the truth sparser (support 4 -> 2 -> 1 rows per factor) monotonically worsened
convergence for every model (STAR 1.746 -> 2.058 -> 2.399), because sparser truth
means more zeros (60% -> 86%) and less information.

## What actually works: more counts

At a = c = 0.05, R-hat on a SCALAR functional (mean of mu) and the 95th
percentile over entries:

| data | Poisson | STAR-NN slice |
|---|---|---|
| 20x20, mean Y 1.26, 60% zero | 1.001 / 1.023 | **2.121 / 1.633** |
| 20x20, 10x counts, mean Y 4.33, 44% zero | 1.002 / 1.148 | **1.017 / 1.081** |
| 40x40, mean Y 0.61, 82% zero | 1.003 / 1.011 | 1.108 / 1.171 |

Raising the count level rescues STAR; adding cells does not, because a bigger
matrix at the same rate is sparser per cell. It is information PER CELL that
binds, not matrix size and not agreement between prior and truth.

**STAR needs roughly 10x the counts the conjugate models need to converge under
the same sparse prior.** That is a further cost of the framework, and one a
practitioner meets directly.

## Correction to an earlier claim

"Below a = 0.05 nothing converges" was partly an artifact of taking MAX R-hat
over all 400 entries -- an extreme order statistic dominated by a few near-zero
cells. On a scalar functional Poisson converges fine at a = 0.05 with base
counts (1.001). Entrywise max R-hat should be reported alongside a quantile, not
alone, and is not comparable across matrix sizes.

## Pipeline

`make_sparse_data.jl` now takes PREFIX and RATE from the environment, so the
higher-count variant is written alongside the base one:

    WRITE=1 PREFIX=SparseHi RATE=0.0045 julia --project=../../.. make_sparse_data.jl

`SparseHi` is registered in run_sparse_cells.jl: 20x20, mean Y 4.38, 45% zeros.

---

# Correction: "10x counts fixes STAR" was overstated, and max R-hat was misleading

## Report the R-hat DISTRIBUTION, not the max

Base sparse data, 20x20, 4 chains x 4000 after 4000:

| model | a = c | R-hat med | q95 | max | % > 1.05 | ESS med |
|---|---|---|---|---|---|---|
| Poisson | 0.05 | 1.001 | 1.014 | 1.038 | 0% | 5988 |
| MedPois | 0.05 | 1.002 | 1.020 | 1.142 | 2% | 1844 |
| STAR-NN slice | 0.05 | 1.093 | 1.446 | 1.669 | 71% | 99 |

At 20x20 everything converges cleanly to a = 0.25 (0% of entries above 1.05 for
every model). At a = 0.05 the conjugate models are still fine -- Poisson has NO
entry above 1.05 -- and STAR is the only failure, in the BULK rather than the
tail: its median R-hat is 1.093 and 71% of entries fail.

Max R-hat over 400 entries is an extreme order statistic dominated by a few
near-zero cells and is not comparable across matrix sizes. `run_sparse_cells.jl`
now records `rhat_med`, `rhat_q95` and `rhat_frac_bad` alongside it.

## The higher-count claim, corrected

The single-cell test suggested 10x counts took STAR from R-hat 2.12 to 1.02, but
that was ONE seed on a scalar functional. The 6-seed grid on SparseHi
(mean Y 4.38, 45% zeros) gives, at a = 0.05: max R-hat 1.669 -> 1.092 and median
ESS 99 -> 230. More counts SUBSTANTIALLY help STAR but do not rescue it -- every
seed still exceeds 1.05 by the max criterion.


---

# THE RESULT (base sparse data, where the sparse prior is warranted)

ESS median per second, 6-10 seeds, 20x20, mean Y 1.30, 59% zeros:

| a = c | Poisson | MedPois | STAR-NN slice | STAR-NN MH |
|---|---|---|---|---|
| 1.00 | 2900 | 50 | 454 | 456 |
| 0.50 | 2851 | 42 | 197 | 160 |
| 0.25 | 2707 | 40 | 72 | 19 |
| 0.10 | 1981 | 47 | 17.7 | 3.9 |
| 0.05 | 1471 | **57** | **9.8** | 3.1 |

**MedPois is FLAT over the whole range, 50 -> 57.** The conjugate update costs
nothing extra as the prior sharpens; the Dirichlet and gamma conditionals absorb
any a and c. Poisson loses 2x. STAR-NN slice collapses **46x** and MH 147x.

Convergence, using the R-hat distribution rather than the max:

| a = c | | Poisson | MedPois | slice | MH |
|---|---|---|---|---|---|
| 0.10 | R-hat med / % entries > 1.05 | 1.001 / 0% | 1.003 / 2% | 1.014 / 5% | 1.345 / 97% |
| 0.05 | R-hat med / % entries > 1.05 | 1.002 / 1% | 1.004 / 7% | 1.034 / 25% | 1.519 / 99% |

At a = 0.05 on data that warrants it: Poisson and MedPois are converged, slice
degrades but keeps a median R-hat of 1.034, MH is broken.

## Why this framing is the right one

Earlier grids ran on DENSE data, where a sparse prior is misspecified and every
model struggles -- that made it look as though sparse a was simply
unconvergeable, and it buried the contrast. On data the prior suits:

* the order statistic model pays NOTHING for sparsity (flat ESS/s),
* STAR pays 46x with a well-tuned slice sampler,
* the natural MH implementation stops working entirely below a = 0.25.

Report ESS/s over the full range on THIS dataset. Reserve the dense-data grid
for showing the cost is not an artifact of one DGP.

## Caveat to keep

At a <= 0.05 STAR's chains are partly unconverged (25% of entries above 1.05),
so its ESS/s there is measured on chains that have not fully mixed. The
conjugate models are converged throughout, so the CONTRAST is sound, but STAR's
absolute number at 0.05 is a lower bound on how bad it is, not a clean estimate.

---

# How low can a go, and what does "well specified" even mean here

## a is not the sparsity knob -- a*N is

Dirichlet(a * 1_N) concentrates on roughly a*N coordinates, so a*N ~ 1 is where a
factor collapses onto a single row. Effective rows per factor (exp of the column
entropy of U):

| N | a | a*N | eff rows/factor | % dead rows (K=3) |
|---|---|---|---|---|
| 20 | 0.25 | 5.0 | 6.09 | 5% |
| 20 | 0.05 | 1.0 | 1.84 | 40% |
| 100 | 0.05 | 5.0 | 10.14 | 47% |
| 100 | 0.01 | 1.0 | 2.43 | 86% |
| 20 | 0.01 | 0.2 | 1.01 | 85% |

**At N = 20 the floor is a = 0.05.** Below it the prior is not sparse, it is
degenerate: at a = 0.01, 85% of rows are explained by NO factor and the matrix is
99% empty.

## A coherent sparse model needs K to grow as 1/a

Coverage requires K * (eff rows per factor) ~ N. Holding K = 3 while shrinking a
leaves most rows unexplained. Dead rows at a = 0.01 fall 85% -> 40% -> 10% -> 0%
as K goes 3 -> 10 -> 20 -> 40. A well-specified a = 0.01 experiment therefore
needs K ~ 100 and a correspondingly larger N -- a different and much bigger
model, not a parameter tweak.

## Consequence: the two claims need different designs

1. **The computational claim** (STAR pays for losing conjugacy) is about the
   t^(a-1) boundary singularity in the conditional. It does NOT need
   well-specified data. Run it on FIXED, well-conditioned data and push a as low
   as we like; misspecification is irrelevant because we are measuring sampler
   cost, not fit. This is what the base-sparse grid does, now extended to
   a = 0.005.
2. **The motivation claim** (a < 1 is worth wanting) needs well-specified data,
   and there a >= 0.05 at N = 20, K = 3 is the coherent range. Already
   established: info rate improves monotonically as a falls to 0.25.

Do not conflate them. An earlier matched-data attempt held E[mu] fixed across a
and still produced 99% zeros at a = 0.01, because sparsity concentrates mu into a
few cells rather than lowering its mean -- holding the count level fixed does not
rescue a design that is degenerate for structural reasons.

## Budget inconsistency, fixed

Earlier grids mixed budgets: dense CMP at 48k sweeps per cell throughout, but
base sparse at 48k for a >= 0.25 and only 32k for a <= 0.1. ESS/s is roughly
budget-invariant (ESS and wall-clock both scale with draws), so the headline
"MedPois flat" comparison survives, but absolute ESS and R-hat do not compare
across those rows. The low-a rows are being re-run at 48k.

---

# FINAL GRID (cluster job 1657295): 300 cells, 10 seeds, 0 failures

Data: SparsePois -- sparse loadings, POISSON counts (so MedPois has no
dispersion advantage; at D = 1 it is Poisson). 20x20, K = 3, mean Y 1.89,
68% zeros. Budget 4 chains x 48000 after 48000 (384k sweeps/cell), chosen by
pilot so the sqrt variant converges at a = 0.01.

## ESS median per second

| a = c | Poisson | MedPois | STAR-NN sqrt | STAR-NN id | STAR-NN MH |
|---|---|---|---|---|---|
| 1.00 | 4527 | 85 | 121 | 52 | 119 |
| 0.50 | 4291 | 73 | 71 | 58 | 57 |
| 0.25 | 4071 | 91 | 31 | 31 | 11 |
| 0.10 | 3628 | 372 | 9 | 8 | 3 |
| 0.05 | 3430 | 471 | 5 | 4 | 2 |
| 0.01 | 2017 | 313 | 3.5 | 3 | 1.5 |

Paired within seed, a = 1 -> 0.01: Poisson 2.6x +/- 0.7, **MedPois 0.3x +/- 0.1
(3.7x FASTER)**, **STAR-NN sqrt 34.8x +/- 4.9**, MH 80.8x +/- 8.5.

The ordering REVERSES by ~124x: at a = 1 STAR-NN is 1.4x faster than MedPois;
at a = 0.01 MedPois is 89x faster.

## The comparison is maximally fair to STAR

Info rate, where STAR-NN sqrt is best or tied at nearly every setting:

| a = c | Poisson | MedPois | STAR-NN sqrt |
|---|---|---|---|
| 1.00 | -1.063 | -1.025 | **-0.946** |
| 0.50 | -0.972 | -0.969 | **-0.935** |
| 0.25 | -0.940 | -0.952 | -0.941 |
| 0.01 | -1.004 | -1.006 | **-1.001** |

STAR fits this data BEST and still collapses computationally. The dataset cannot
be said to favour the order statistic models.

Getting there required fixing a handicap: the first pilot ran STAR only with
g(x) = x, which on this heavy-tailed data (var/mean 10.2, max 28 vs mean 1.89)
scored -1.727 against Poisson's -1.113. With g(x) = sqrt(x) STAR becomes the best
fitting model AND its collapse gets LARGER (34.8x vs 16.8x) -- the handicap was
masking the effect, not creating it.

## Convergence

q95 of entrywise rank-R-hat. 384k sweeps is enough for every model worth
reporting:

| a = c | Poisson | MedPois | STAR-NN sqrt | STAR-NN MH |
|---|---|---|---|---|
| 0.25 | 1.000 | 1.000 | 1.001 | 1.188 |
| 0.05 | 1.001 | 1.001 | 1.007 | 1.720 |
| 0.01 | 1.005 | 1.006 | 1.013 | 3.350 |

MH is broken from a = 0.25 down, which is the point of including it: the natural
implementation -- proposing from the conjugate conditional -- does not work.

## The claim this supports

On data where a sparse prior is appropriate and where STAR fits BEST, the order
statistic model's throughput is unaffected by the prior's sharpness (it improves,
3.7x), while STAR loses 35x with a well-tuned slice sampler and 81x with the
obvious one, which additionally stops converging. The conjugate Dirichlet and
gamma conditionals absorb any concentration; STAR's do not.

# DESIGN B, and the a = 1 sampler bug (runs 2026-09-17, written up 2026-10-19)

The grid the appendix actually reports is NOT the 384k-sweep grid above. Design B matches
the Section 6.3 sweep instead: 4 chains x 5000 after 5000 warmup, nthin = 1 (so ESS is out
of 20,000 draws), 25 replicates, a FRESH dataset per replicate, two count levels
(SparsePois mean 1.78 / 69% zeros, SparsePoisHi mean 6.04 / 60% zeros), 5 models x 6
concentrations = 1500 cells. SLURM 1792031, `results_b/`.

## The a = c = 1 column was reporting the wrong sampler

`STARMFNNsparse.jl` short-circuited to the closed-form truncated-normal draw whenever
`sampler === :exact || a == 1.0`, in BOTH `update_U!` and `update_V!`. So at a = 1 the rows
labelled "STAR-NN slice" and "STAR-NN MH" were the conjugate sampler under assumed names --
which is why both reported an identical ESS of 3488. Only `:exact` short-circuits now. Cells
at a < 1 are unaffected (the `a == 1.0` branch never fired there), so only 150 cells needed
re-measuring: SLURM 1792592, `submit_a1.sbatch`. The superseded cells are kept in
`results_b_a1_closedform/`.

Paired per seed, own sampler vs closed form at a = 1:

| | ESS ratio | what it means |
|---|---|---|
| slice, g = sqrt | 0.915 | the generic kernel costs 8.5% even where conjugacy is available |
| MH, g = sqrt    | 0.999 | accepts 100% of proposals; it IS the closed form plus a probe |
| slice, g = id   | 0.56 (ratio of means; mean of per-seed ratios 2.9) | junk either way -- Rhat 1.22 at a = 1 |

## The node offset, and why MH at a = 1 measures it

The re-run landed on different nodes than the main grid (1792031: n001, i001-ds, h001, h002;
1792592: j002-ds, p003, h001) and `submit_sparse.sbatch` sets no `--constraint`, so node mix
is not reproducible across submissions. This matters ONLY for wall-clock, and therefore only
for ESS/s, not for the ESS and Rhat columns the table prints.

MH at a = 1 accepts every proposal and reproduces the conjugate ESS to 0.1%, so its cost
there is sampler-invariant: it is a hardware probe, and a free one. It puts the a = 1 job at
**1.14x (SparsePois) / 1.16x (SparsePoisHi)** the per-core speed of the main grid.

ESS/s collapse between a = 1 and a = 0.01, same sampler throughout:

| | naive | node-corrected | REPORTED |
|---|---|---|---|
| slice, SparsePois   | 49.2x | 42.9x | **43x** |
| MH, SparsePois      | 99.8x | 87.1x | **87x** |
| slice, SparsePoisHi | 43.5x | 37.4x | 37x |
| MH, SparsePoisHi    | 103.4x | 88.9x | 89x |

MH's corrected 87.1x lands on the 87x that the closed-form-a1 table reported, as it must:
its a = 1 ESS did not change and the correction restores its a = 1 timing. The slice figure
genuinely moves, 48x -> 43x, because slice really does give up 8.5% at a = 1.

If this grid is ever re-run, pin `--constraint` or submit every concentration in ONE array
job, and keep a 100%-acceptance cell in the design as the hardware probe.

## Appendix status

Written up in `draft/sections_revison2/D_sectionSimulation.tex` under
`sec:app_factor_models`; table generated by `make_sparse_table.py` (same-sampler by default,
`--closed-form-a1` for the superseded version). The table's Rhat column is the MEDIAN over
the 400 mu_ij entries, per the decision recorded above, with a dagger where more than 5% of
entries exceed 1.05.
