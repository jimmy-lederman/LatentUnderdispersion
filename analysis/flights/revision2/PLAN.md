# Section 7.1 (flights) — revision plan

> **Status 2026-08-08:** steps 1–4 of §7 are **DONE** — see §9 at the bottom for what
> was changed and the measured results. Steps 5–8 (timing/ESS harness, hierarchical µ_k,
> the rerun, and the text edits) are still open.


Date: 2026-08-08. Covers (i) every review comment that lands on §7.1 and (ii) porting the
`revision2_experiments/perf_review/` speedups into the flights model.

Companion: `revision2_experiments/perf_review/performance_review.md` (the general-algorithm
work these speedups come from) and `review_comments/response_plan.md` (whole-paper plan).

---

## 1. Which review comments are actually §7.1

From **`JASA-T&M-2025-0653.R1_review.pdf`** (the referee with an "Applications" section):

| # | Comment (verbatim gist) | Type |
|---|---|---|
| **2(a)** | "Section 7.1: did the authors consider a hierarchical model for µ_k across routes? I understand this is an illustrative example, but some borrowing across routes would seem appropriate." | New experiment |
| **2(b)** | "Section 7.1: how do computing performances compare among the models? These are reported for the simulated data, but it is more interesting to see them for real data." | New table |
| **3(b)** | "The comment to explain posterior predictive sampling … is not so clear. Perhaps additional details could be added to the supplement when discussing the sampling algorithm (e.g., Section F)." | Text |

From the **Reproducibility Review**:

| # | Comment | Type |
|---|---|---|
| **5** | "In the getting started part of the README.md, it would be helpful to explain what the input values represent, namely: 101 101 3 1 0" | Text (flights example) |
| **2, 3** | dataset licences + codebook links — flights is the one dataset that already has a codebook link; still need the BTS licence note. | ACC form |

**Explicitly out of scope for this plan:** 2(c) and 2(d) of the same report are §7.2 (COVID);
every item in `referee_report.pdf` is §6.2/§6.3 or notation. Those stay in
`review_comments/response_plan.md`.

---

## 2. Things I found in the §7.1 code that no reviewer caught

These are not optional — items 2.1 and 2.2 change the numbers in Table 2, so they have to be
settled before any rerun.

### 2.1 The D-update silently forces D = 1 on some routes (correctness)

`models/flights/flights.jl:220` scores each candidate D with

```julia
logprobs[j] += sum(logpdf.(dist, Ys))     # dist = OrderStatistic(Poisson(mu), d, j)
```

Distributions.jl computes that order-statistic pmf as a **difference of two incomplete-beta
tails**, which underflows to `-Inf` when the parent cdf saturates to 1.0 — i.e. when a route
contains a flight far above its own mean. A single `-Inf` in the sum kills the whole candidate,
so that D value gets **zero posterior probability** for reasons of floating point, not data.

Measured on the real data at µ_r = route mean (`scratchpad` scan, Dmax = 9):

- 12 / 2915 (route, D) candidate pairs evaluate to `-Inf`
- 3 / 583 routes have **every** D > 1 candidate killed → **D_r is deterministically 1**
- e.g. route 205: µ = 84.9, max Y = 202, n = 121

There is no BigFloat guard on this path (unlike `evalulateLogLikelihood` at `flights.jl:36`,
which goes through `logpmfOrderStatPoisson` and *does* have fallbacks). So the model currently
selects D with a less accurate pmf than it uses to evaluate held-out fit.

The cancellation-free grid pmf added in perf_review §4g
(`logpmf_orderstat_grid` in `helper/OrderStatsSampling.jl`) returns correct finite values in
exactly these cases. Verified against a 1024-bit BigFloat reference at flights-realistic values:

| µ | Y | D | grid | Distributions | truth |
|---|---|---|---|---|---|
| 136 | 260 | 3 | −95.27 | **−Inf** | −94.12 |
| 136 | 368 | 9 | −686.12 | **−Inf** | −683.83 |
| 200 | 368 | 3 | −119.44 | **−Inf** | −118.23 |
| 136 | 136 | 9 | −2.4774 | −2.4774 | −2.4774 |

In the bulk the two agree to ~1e-15, so **this is not a wholesale change to Table 2** — but the
D posterior on ~0.5% of routes will move, and Figure 8's D_k map is one of the paper's
substantive claims, so it must be rerun rather than patched.

*(Note: unlike §6.3, for flights the grid is mostly a speed win. The deep-tail inaccuracy that
mattered so much for the small-µ §6.3 data barely fires here — cdf saturation at the route mean
happens for only 3 / 14,511 distinct (route, Y) pairs. Say this honestly in the response.)*

### 2.2 The committed script does not reproduce the paper's design

Paper, §7.1 Inference details: *"we hold out five subsets of **20%** of all flights"*.

- `analysis/flights/runflights_heldout.jl:72` → `mask_NM = rand(N, M) .< .05` (**5%**)
- `analysis/flights/older_runflights/runheldout.jl:45` → `.< .2` (20%, matches the paper)

Someone needs to decide which is the real Table 2. This is a reproducibility-review exposure
regardless of the rest of the plan.

### 2.3 `threadid()` buffer indexing is unsafe (blocks the threading win)

`flights.jl:113-141` builds `Z_R_nt` per thread and accumulates via
`Z_R_nt[Threads.threadid()][r] += z`. Under `@threads`'s default `:dynamic` schedule (default
since Julia 1.8; this repo is on 1.11.2) tasks may migrate between threads, so two tasks can
observe the same `tid` and lose updates. It is invisible today only because **nothing ever
launches Julia with `-t`**. The moment we enable threads for the timing table, this is a live
race. Fix: `@threads :static`, or chunk the range explicitly and index by chunk.

### 2.4 Type instability in the hot loops

`routes_R4` is built as a `Vector{Any}` and `hcat`ed into a `Matrix{Any}`
(`runflights_heldout.jl:33-45`), so `routes_R2[r,1]` (indices) and `routes_R2[r,2]` (count) come
back as `Any` in both `flights.jl` and `flights_STAR.jl` route loops → dynamic dispatch on every
access. Carry typed `Vector{Vector{Int}}` / `Vector{Int}` instead.

### 2.5 STAR is being overcharged, which biases the answer to 2(b)

`flights_STAR.jl:14-15` declares `g::Function` / `g_inv::Function` — untyped fields force
dynamic dispatch per element in the truncation loop. `STARMF.jl` already got the parametric-struct
fix in perf_review §4b (1.7×); `flights_STAR` did not. Also `model.g(0)` and `sqrt(sigma2)` are
recomputed inside the per-observation loop (`flights_STAR.jl:110-129`).

**Since 2(b) asks us to publish a timing comparison against STAR, shipping an unfairly slow STAR
is the worst possible outcome.** Fix STAR first, then time.

### 2.6 Timing methodology

- `runflights_heldout.jl:91` — `t = @elapsed fit(...)` is per-chain here (good; not the §6.3
  multi-chain bug), but it is the **first** call, so JIT compile time is inside `t`. Warm up
  with a `nsamples=1, nburnin=1` fit first.
- Record `Threads.nthreads()` and the Julia version in the saved `.jld`.
- This machine drifts ~35% slower over a long benchmarking session (thermal). **Interleave the
  model order across replicates and report medians**, or whichever model runs last is penalized.

---

## 3. Speedups to port

The general-algorithm work already landed in `helper/`, so flights inherits some of it for free.

**Already inherited** (flights includes `OrderStatsSampling.jl`): the `OSConsts` CDF hoisting,
tuple/scalar-Gumbel classification, finite-sum order-stat CDFs in the Z-step, the `safeTrunc`
fix, and the cancellation-free `logpmfOrderStatPoisson` used by held-out evaluation.
→ *No work; just verify the current per-iteration cost before optimizing further.*

**To port — the D-update.** This was measured at **90% of a flights iteration**. Three stacked
changes:

1. Hoist `cdf(Poisson(µ), y)` / `pdf` / `logpdf` out of the candidate-D loop (computed once per
   distinct Y, reused across all 5 candidates).
2. Aggregate repeated Y values per route and weight by count. Y is fixed across iterations here
   — `fit` is called with `mask=nothing` and the train split is pre-materialized, so nothing is
   imputed — so the unique-Y tables are precomputed **once**. Measured compression on the real
   data: 14,511 distinct (route, Y) pairs vs 42,773 observations = **2.9×**.
3. Score candidates with `logpmf_orderstat_grid` + `orderstat_grid_coefs` (built once per sweep,
   per-thread scratch buffers) instead of `logpdf(OrderStatistic(...))`.

**Measured on the real flights data, single thread, R = 583, Dmax = 9:**

```
full D-update:  current 82.5 ms  →  proposed 2.4 ms   =  35×
total logprob agreement: rel diff 3.7e-16
```

(That is well beyond the 9.3× in the perf review — that prototype used the older
`logsubexp`-of-Binomial-tails form and the now-rejected fast sampler. The grid is both faster
and the one that doesn't return `-Inf`.)

With the D-update at 90% of a 38 ms iteration, this implies roughly **38 ms → ~6 ms/iter, ~6×**
per chain, before threading. Needs confirming end-to-end.

**Also port:** the parametric-struct fix to `flights_STAR` (§2.5), the typed `routes_R2` (§2.4),
and `@threads :static` (§2.3).

**Deliberately not porting:** `OrderStatsSampling_fast.jl` (author reports it broken) and the
direct restricted-multinomial sampler (tried and rejected — see perf_review §4c; do not
re-propose).

---

## 4. Hierarchical µ_k — comment 2(a)

Current model: µ_k ~ Γ(1, rate 0.01) i.i.d., no borrowing.
Conditional: µ_k | · ~ Γ(a + Z_k, rate b + D_k n_k) — `flights.jl:158-162`.

**Proposed:** put a shared prior on the rate and learn the shape.

```
µ_k | a, b ~ Γ(a, rate b),   k = 1..R
b ~ Γ(a₀, rate b₀)
a ~ (grid prior)
```

- **b is conditionally conjugate:** b | · ~ Γ(a₀ + R·a, rate b₀ + Σ_k µ_k). One extra line.
- **a is not conjugate** but is cheap by griddy-Gibbs, since
  log p(a | ·) ∝ (a−1) Σ_k log µ_k + R·a·log b − R·log Γ(a) + log p(a)
  needs only two sufficient statistics (Σ log µ_k, Σ µ_k) over R = 583 routes — negligible next
  to the D-update. The repo already uses griddy steps in the NegBin models; no new machinery.

Learning **both** is what actually delivers "borrowing": with a fixed at 1 the prior is
exponential and a shared rate only rescales, whereas a free shape lets the routes shrink toward
a common mean with a learned spread. This is a ~15-line change to `backward_sample` plus two
state entries.

**Reporting:** add one row/column to Table 2 (hierarchical-µ, D_k inferred). If IG is
statistically indistinguishable from the flat-prior version — likely, since routes have
median 53 observations and little to borrow — that is a perfectly good answer to give the
referee, provided we show it rather than argue it.

---

## 5. Computing-performance table — comment 2(b)

Table 2 has seven configurations: `Dk inferred`, `Dk ∈ {1,3,5,7,9}`, and STAR (g = √·).
Comment 2(b) wants compute for all of them, on real data.

Proposed appendix table, one row per configuration:

| column | definition |
|---|---|
| wall-clock s / chain | median over replicates, interleaved order, JIT warmed up |
| s / 100 iterations | comparable to the "6 seconds for 100 iterations" already in §7.1 |
| ESS | on a **named identifiable functional** — see below |
| ESS / s | the number the referee is really after |
| R̂ | across the 4 chains |

**Choose the ESS functional explicitly** — this is the same trap R1 1(c) sprang on Table D.1,
where ESS was reported without saying what it was computed on. For flights, µ_k is identifiable
(no rotation/label ambiguity — it's a per-route mean), so there is a clean choice, but it is
**not comparable to STAR**, whose µ_k is a latent-Gaussian mean on a transformed scale. Report
on functionals that mean the same thing in every model:

1. held-out log predictive density (the quantity Table 2's IG is built from), and
2. the model-implied mean E[Y_i] per route.

Then µ_k-level ESS can be reported additionally for the MedPois family only, clearly labelled.
The existing "average effective sample size 1325" in §7.1 should be restated this way.

**Also settle the threading convention.** `flights` threads both the N loop and the D loop;
`flights_STAR` threads only the Z loop. Running with `-t auto` therefore flatters our model.
Recommendation: **report single-threaded numbers for all models** in the paper table, and note
separately that the order-statistic sampler parallelizes over observations. Anything else needs
a defensible per-model threading story.

---

## 6. Text / repo items

- **3(b)** — add to Appendix F a short "Posterior predictive sampling" subsection for the
  heterogeneous-D flights model: for each posterior draw (µ_k, D_k), draw D_k i.i.d. Pois(µ_k)
  and take the ⌊D_k/2⌋+1 order statistic; cross-reference from §7.1. The code already does
  exactly this (`flights.jl:43-59`, `sample_likelihood`) — mirror it in the text.
- **Repro 5** — annotate the README getting-started example:
  `101 101 3 1 0` = `maskSeed=101 chainSeed=101 D=3 type=1 g=0`, with what each selects
  (`type` 1 = MedPois, 2 = STAR; `D=0` = infer D_k; `g` 1 = identity, 2 = √, unused when
  type = 1). README lines 58/60 already define the arg order; the getting-started block just
  needs the values spelled out.
- **ACC form** — flights codebook link already present; add the BTS licence/public-domain note.

---

## 7. Suggested order

| # | Step | Blocking? | Est. |
|---|---|---|---|
| 1 | Decide 5% vs 20% mask (§2.2) | **yes — sets Table 2** | decision only |
| 2 | Fix `@threads :static` (§2.3), typed `routes_R2` (§2.4) | yes | small |
| 3 | Port D-update: hoist + unique-Y + grid pmf (§3); validate against current on finite cases, and against BigFloat on the `-Inf` cases | yes | medium |
| 4 | Fix `flights_STAR` parametric struct + loop hoists (§2.5) | yes, before timing | small |
| 5 | Timing/ESS harness: warm-up, interleaved replicates, record threads (§2.6, §5) | | medium |
| 6 | Hierarchical µ_k model + validation (§4) | | medium |
| 7 | Rerun all 7 (+1 hierarchical) configs × 5 masks × 4 chains; rebuild Table 2, Figure 8, new timing table | | compute |
| 8 | Text: Appendix F predictive sampling, §7.1 ESS wording, README, ACC (§6) | | small |

Steps 2–4 are all bitwise-neutral or provably equivalent except the `-Inf` cases, which is
precisely the point. Step 7 is the only expensive one, and after step 3 it should be several
times cheaper than the last run.

## 8. Open questions for the author

1. **5% or 20% held out?** The paper says 20%; the committed script says 5%.
2. **Hierarchical µ_k: new Table 2 row, or response-letter only?** Recommend a row.
3. **Threading convention for the published timing table** — recommend single-threaded for all.
4. Is STAR with g = identity (`g=1` in the script) reported anywhere, or is Table 2's STAR
   column only g = √·? Affects how many configurations the timing table needs.

---

## 9. APPLIED (2026-08-08) — steps 1–4

Author decision: **20% held out** (matching the paper text); the other open questions in §8
deferred.

### What changed

`analysis/flights/runflights_heldout.jl`
- mask fraction `.05` → **`.2`** (§2.2).
- Replaced the `Matrix{Any}` `routes_R2` with typed `route_idx::Vector{Vector{Int}}` and
  `route_n::Vector{Int}` in `datatrain` (§2.4). `info["routes_R2"]` is left in place; nothing
  reads it.
- `mkpath` now creates `output/flights/revisionsamples/` rather than only `output/flights/`.
  **The committed script could not save its results from a fresh clone** — every run died at
  the final `save`. Repro-review relevant on its own.

`models/flights/flights.jl`
- New `route_ycounts`: distinct Y values per route with multiplicities, cached in `data`
  when `mask === nothing` (rebuilt each sweep otherwise, so the imputing path stays correct).
- D-update rewritten: parent `cdf`/`pdf`/`logpdf` evaluated **once per distinct Y** and reused
  across all candidate D, scored with the cancellation-free `logpmf_orderstat_grid`
  (+ `orderstat_grid_coefs` tables built once per sweep), falling back to the BigFloat-guarded
  `logpmfOrderStatPoisson` if the grid underflows.
- `@threads` → `@threads :static` on the Z loop, making the `Z_R_nt[threadid()]` accumulation
  safe (§2.3). Same change on the D loop.
- Dead `Ys = Y_NM[indices,1]` in the µ update removed; the `try/catch` around
  `sampleSumGivenOrderStatistic` printed an undefined `j` (it would have errored inside the
  error handler) — now prints the actual state and rethrows.

`models/flights/flights_STAR.jl`
- `g::Function`/`g_inv::Function` → `struct flights_STAR{F1,F2}` (§2.5), plus an outer
  constructor, since a parametric struct does not inherit the converting default constructor
  and the call site passes `alpha = beta = 1`, `tau2 = 50^2` as `Int`.
- `model.g(0)` hoisted out of the observation loop; `sqrt(sigma2)` computed once per
  observation instead of twice; typed route accessors; `@threads :static`.

### Measured (this machine, single thread, interleaved, medians)

Per-block split of `backward_sample`, pre-change snapshot vs current
(`revision2_experiments/flights/split_flights.jl`):

| block | old | new | speedup |
|---|---|---|---|
| **full iteration** | 130.4 ms | **43.9 ms** | **2.97×** |
| D-update | 86.9 ms | **2.8 ms** | **31.0×** |
| Z-step + µ update | 43.5 ms | 41.1 ms | 1.06× |
| D-update share of iteration | 67% | 6% | — |

`flights_STAR` (`ab_star.jl`): **4.73×** (g = identity, 23.4 → 5.0 ms) and **4.67×**
(g = √·, 23.7 → 5.1 ms). Worth stressing for comment 2(b): had we published the timing table
without this, STAR would have been reported ~4.7× slower than it actually is.

Full script runs (1500 iterations, 20% mask, seed 101/101): MedPois inferred-D **55 s/chain**,
MedPois D = 3 **~70 s/chain**, STAR **~8 s/chain**.

### Equivalence / accuracy evidence

`revision2_experiments/flights/ab_flights.jl`, over all 583 routes × 3 µ multipliers
× 5 candidate D — **217,561 finite terms compared**:

- Largest new-vs-old gap: **2.78e-03** relative, at Y = 234, µ = 131.3, D = 3.
  Adjudicated against a 1024-bit BigFloat reference: **new 7.7e-04, old 2.0e-03** — the new
  path is the accurate one. (Neither is exact there; both inherit error from `cdf` saturating
  in Float64 at ~9 sd out. New is 2.6× closer.)
- **104 candidates that the old code scored as `-Inf` are now finite**, i.e. D values that were
  being excluded from the posterior by floating point rather than by data (§2.1).
- Everywhere else the two agree to ~1e-14.

**Consequence: the D posterior moves slightly.** Mean D over routes after matched burn-in:
old 2.636 → new 2.691. This is expected and is the point of the fix, but it means **Table 2 and
Figure 8 must be regenerated, not patched**.

### Note on the "old" baseline

The snapshot compared against is `git HEAD`, which already carries the shared-helper speedups
from `perf_review` §4e–4j. So 2.97× is the gain *on top of those*, not versus the code as it
stood when the paper was written. Also: per the timing-methodology warning, none of these
numbers are comparable to the 38 ms/iter recorded in `performance_review.md` §1 — different
session, different thermal state, different D state.

### Where the time sits now

The Z-step is **94%** of a flights iteration (42.0 of 43.9 ms), at 982 ns per observation with
mean D = 2.65. The D-update is 6%.

### The gap to STAR is structural — do not chase it further

Measured single-threaded, per iteration: **STAR 5.64 ms vs MedPois 43.9 ms = 7.8×**.
Per observation: **STAR 125 ns vs ours 982 ns**. STAR's iteration is 95% a single
truncated-normal draw per flight (route loop is 1%), with little fat left; our Z-step does
O(D) sequential steps per flight. The ratio is close to what the augmentation intrinsically
costs.

Note the fixes in §9 **widened** the reported gap, from 5.5× to 7.8×, because the STAR
dynamic-dispatch fix was worth 4.7× and the D-update port 3.0×. The old 5.5× was an artifact
of STAR being unfairly slow; 7.8× is the honest number.

**Threading is not a gap-closing strategy** — it multiplies both. Worse, `flights` threads
everything while `flights_STAR`'s route loop is serial, so publishing threaded numbers would
reintroduce exactly the unfairness §2.5 removed. Report single-threaded for both.

### Considered and DECLINED (2026-08-08): per-sweep `OSConsts` caching

`os_consts` is 30% of the Z-step, and 42,773 flights cover only 14,511 distinct (route, Y)
cells — 2.95× redundancy, with 86% of flights in a cell of size ≥ 2. Because µ_r and D_r are
frozen for the whole Z-step (`U_R` is only resampled after `Z_R = sum(Z_R_nt)`), the parent
evaluations could be computed once per cell per sweep and looked up per flight. Keeping the
`for n in 1:N` order makes it bitwise identical. Measured: Z-step 41.98 → 33.59 ms (**1.25×**),
iteration → ~35.5 ms, gap 7.8× → 6.3×.

**Author decision: not worth it.** The saving is flat in D, so across the full Table 2 rerun
(~4 h single-threaded) it is ~25 min — about 10% — in exchange for a new method in a helper
every model includes, a per-observation index array, and a cache-invalidation guard, added
mid-revision. It also does not change how the comparison reads. Do not re-propose.

### The campaign-level lever instead (free)

`runflights_heldout.jl` runs one chain per invocation, so the 140 runs (7 configs × 5 masks ×
4 chains) are independent processes. Running them in parallel on 12 cores turns ~4 h of
wall-clock into ~25 min at zero code risk — an order of magnitude more than any remaining
sampler tuning, and it does not perturb the per-model timing column as long as the *timed*
replicates are run separately and unloaded (see §2.6).

### The gap that can actually move: ESS/s

Per-iteration cost is settled. The axis comment 2(b) really invites is effective samples per
second; §7.1 already claims ESS 1325 of 2000 draws. This must be measured for both models on
the same functionals (§5) — and note `perf_review` §4d found STAR *winning* on ESS/s for the
fitted means in §6.3, so it may go against us here too. Better to know before §7.1 is drafted.

### Artifacts in `revision2_experiments/flights/`

| file | purpose |
|---|---|
| `ab_flights.jl` | worst-case accuracy adjudication vs BigFloat + end-to-end A/B |
| `split_flights.jl` | per-block timing split, old vs new |
| `ab_star.jl` | flights_STAR parametric-struct A/B |
| `validate_flights.jl` | full-route logprob sweep + 200-sweep sanity chain |
| `old_flights_snapshot.jl`, `old_flights_STAR_snapshot.jl` | `git HEAD` copies used as the baseline |
