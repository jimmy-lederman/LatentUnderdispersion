#!/usr/bin/env python3
"""Family-capacity analysis: best-achievable KL(truth || model) for single-cell
distributions, by direct minimization — no priors, no MCMC.

Targets (matching the Section 6.3 DGPs, factordata.Rmd):
  - CMP(lambda, nu=2)              dispersion ~ 0.5
  - gamma-count(alpha=4, rate)     dispersion ~ 0.25-0.33
Model families:
  - MedPois(mu', D): median of D iid Poisson(mu'), D odd (optimize mu', D)
  - floor-STAR sqrt (m, s), m >= 0: P(0)=Phi((1-m)/s),
        P(y)=Phi((sqrt(y+1)-m)/s)-Phi((sqrt(y)-m)/s)
  - floor-STAR id   (m, s), m >= 0: same with identity bins
  - Poisson(mu) baseline

Writes capacity_analysis.png and prints the table."""
import numpy as np
from scipy import stats, optimize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os

HERE = os.path.dirname(os.path.abspath(__file__))
YMAX = 80
Y = np.arange(YMAX)


def cmp_pmf(lam, nu=2.0):
    logw = Y * np.log(lam) - nu * stats.gammaln(Y + 1) if hasattr(stats, "gammaln") else None
    from scipy.special import gammaln
    logw = Y * np.log(lam) - nu * gammaln(Y + 1)
    w = np.exp(logw - logw.max())
    return w / w.sum()


def gc_pmf(beta, alpha=4.0):
    # P(Y >= y) = P(Gamma(y*alpha, beta) <= 1); P(Y=y) = surv(y) - surv(y+1)
    surv = np.array([1.0] + [stats.gamma.cdf(1.0, a=y * alpha, scale=1 / beta) for y in range(1, YMAX + 1)])
    p = surv[:-1] - surv[1:]
    p = np.clip(p, 0, None)
    return p / p.sum()


def medpois_pmf(mu, D):
    r = (D + 1) // 2
    Fp = stats.poisson.cdf(Y, mu)
    F = stats.binom.sf(r - 1, D, Fp)  # P(median <= y)
    p = np.diff(np.concatenate([[0.0], F]))
    return np.clip(p, 1e-300, None)


def star_pmf(m, s, g):
    edges = g(np.arange(YMAX + 1).astype(float))  # g(0)..g(YMAX)
    upper = np.concatenate([[g(1.0)], stats.norm.cdf((edges[2:] - m) / s)])
    F0 = stats.norm.cdf((g(1.0) - m) / s)
    cdf_up = stats.norm.cdf((edges[1:] - m) / s)   # boundaries g(1)..g(YMAX)
    p = np.empty(YMAX)
    p[0] = cdf_up[0]
    p[1:] = np.diff(cdf_up)
    p = np.clip(p, 1e-300, None)
    return p / p.sum()


def kl(t, q):
    mask = t > 0
    return float(np.sum(t[mask] * (np.log(t[mask]) - np.log(q[mask]))))


def best_medpois(t, mu0):
    best = np.inf
    for D in range(1, 42, 2):
        r = optimize.minimize_scalar(lambda mu: kl(t, medpois_pmf(mu, D)),
                                     bounds=(max(mu0 / 4, 1e-3), mu0 * 4 + 5), method="bounded")
        best = min(best, r.fun)
    return best


def best_star(t, mu0, g):
    m0 = g(mu0 + 0.5)
    s0 = max(0.3, np.sqrt(mu0) / 3)
    r = optimize.minimize(lambda p: kl(t, star_pmf(p[0], np.exp(p[1]), g)),
                          x0=[m0, np.log(s0)], method="Nelder-Mead",
                          options=dict(xatol=1e-5, fatol=1e-10, maxiter=2000))
    m, ls = r.x
    if m < 0:  # non-negative latent mean constraint
        r2 = optimize.minimize(lambda ls_: kl(t, star_pmf(0.0, np.exp(ls_[0]), g)),
                               x0=[ls], method="Nelder-Mead")
        return min(r.fun if m >= 0 else np.inf, r2.fun)
    return r.fun


def best_pois(t, mu0):
    r = optimize.minimize_scalar(lambda mu: kl(t, np.clip(stats.poisson.pmf(Y, mu), 1e-300, None)),
                                 bounds=(1e-3, mu0 * 4 + 5), method="bounded")
    return r.fun


targets = {
    "CMP (nu=2, D~0.5)": [("lam", lam, cmp_pmf(lam)) for lam in [1.5, 3, 6, 12, 25, 60, 110]],
    "gamma-count (alpha=4, D~0.25)": [("beta", b, gc_pmf(b)) for b in [2, 4, 8, 12, 20, 28]],
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, (tname, rows) in zip(axes, targets.items()):
    mus, k_mp, k_ss, k_si, k_po = [], [], [], [], []
    print(f"== {tname}")
    print(f"{'param':>8} {'mean':>6} {'disp':>6} | {'MedPois':>9} {'STARsqrt':>9} {'STARid':>9} {'Poisson':>9}")
    for pname, pval, t in rows:
        mu0 = float((Y * t).sum())
        disp = float(((Y - mu0) ** 2 * t).sum() / mu0)
        a = best_medpois(t, mu0)
        b = best_star(t, mu0, np.sqrt)
        c = best_star(t, mu0, lambda x: x)
        d = best_pois(t, mu0)
        mus.append(mu0); k_mp.append(a); k_ss.append(b); k_si.append(c); k_po.append(d)
        print(f"{pval:>8.1f} {mu0:>6.2f} {disp:>6.2f} | {a:>9.5f} {b:>9.5f} {c:>9.5f} {d:>9.5f}")
    ax.plot(mus, k_mp, "o-", label="MedPois family")
    ax.plot(mus, k_ss, "s-", label="floor-STAR sqrt")
    ax.plot(mus, k_si, "^-", label="floor-STAR identity")
    ax.plot(mus, k_po, "d--", color="gray", label="Poisson")
    ax.set_yscale("log")
    ax.set_xlabel("true mean")
    ax.set_ylabel("best achievable KL(truth || model)")
    ax.set_title(tname, fontsize=10)
    ax.legend(fontsize=8)
fig.suptitle("Likelihood-family capacity for underdispersed count targets", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.94))
out = os.path.join(HERE, "capacity_analysis.png")
fig.savefig(out, dpi=150)
print("wrote", out)
