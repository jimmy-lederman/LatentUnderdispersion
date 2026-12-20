#!/usr/bin/env Rscript
# Per-seed dataset generation for the REVISION 2 Section 6.3 factor study
# ("design C": the staircase support geometry).
#
# This is the generator for the design the paper reports. It differs from the
# revision-1 generator in exactly TWO ways, both on Theta:
#
#   1. SUPPORTS. Revision 1 gave factor k the contiguous observation block
#      cut(1:20, breaks=3)[[k]] -- 1:7, 8:13, 14:20, disjoint. Here the three
#      supports OVERLAP in a staircase:
#
#          factor 1 -> 1:11
#          factor 2 -> 6:18
#          factor 3 -> 14:20 and 1:6   (wraps)
#
#      Rows 6:11 load on factors 1 and 2, rows 14:18 on 2 and 3, rows 1:6 on
#      3 and 1; row 6 loads on all three. Average loadings per row rises from
#      1.00 to 1.85.
#
#      WHY: varimax maximises column sparsity. With supports this wide, the
#      DIFFERENCE between two columns is sparser than either column, so varimax
#      strictly prefers a rotation that mixes them and STAR-G's post-hoc
#      rotation lands away from the truth. Non-negativity forbids subtraction,
#      so the non-negative models are unaffected -- KL-NMF worst-restart cosine
#      is 0.995 (8 restarts), above the 0.99 separability bar.
#
#   2. THETA BASE SHAPE. Revision 1 gave CMP theta_shape = 1 and the other
#      three 10. Here all four share one value (default 10), so Lambda =
#      Phi %*% Theta is identically distributed across the four columns and the
#      DGPs differ ONLY in the conditional law of Y -- dispersion .33/.5/1/4,
#      which is the axis Section 6.3 is about. Measured on 20 seeds, dropping
#      CMP to base 1 instead costs the GC column 0.0199 nats of margin.
#
# Phi, the 7/6/7 variable blocks, every gamma constant, the per-DGP likelihood
# parameters (CMP nu=2, NB prob=.25, GC alpha=4) and the seed offsets are as in
# revision 1. Two bugs in the revision-1 notebook are fixed here, both latent at
# I=J=20: its CMP chunk omitted the transpose the other three applied, leaving CMP
# transposed relative to them, and its GC chunk assigned into a Y it never
# allocated, inheriting the matrix left over from the NB chunk. Every DGP here
# allocates its own Y and the transpose is applied uniformly, so rows of Y are
# always observations.
#
# Lambda carries no scale multiplier: each DGP lands on its own
# published count level (CMP Ybar 2.05, GC 1.14, Poisson 6.03, NB 18.09).
#
# Usage: Rscript make_datasets_stair.R <nseeds> <outdir> [theta_base]
suppressPackageStartupMessages(library(COMPoissonReg))

args       <- commandArgs(trailingOnly = TRUE)
NSEEDS     <- if (length(args) >= 1) as.integer(args[1]) else 250L
OUTDIR     <- if (length(args) >= 2) args[2] else "stair_data"
THETA_BASE <- if (length(args) >= 3) as.numeric(args[3]) else 10
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

J <- 20L; I <- 20L; K <- 3L

make_blocks <- function(n, K) split(1:n, cut(1:n, breaks = K, labels = FALSE))
block_vars  <- make_blocks(J, K)              # 1:7, 8:13, 14:20  -- UNCHANGED

# CHANGE 1: overlapping staircase supports on the observation side
block_obs <- list(1:11, 6:18, c(14:20, 1:6))

stopifnot(all(unlist(block_obs) >= 1), all(unlist(block_obs) <= I))

# gamma-count sampler, verbatim from the Rmd (n=100 truncation included)
rgc <- function(alpha, beta, B) {
  x <- rep(0, B)
  for (b in 1:B) {
    tau_n <- rgamma(100, alpha, beta)
    x[b]  <- sum(cumsum(tau_n) <= 1)
  }
  if (B == 1) x[1] else x
}

# CHANGE 2: one theta base shape for all four DGPs (shipped gave CMP 1)
SPEC <- list(
  CMP     = list(phi_shape = 10, theta_shape = THETA_BASE, boost_phi = 100, boost_theta = 100),
  Poisson = list(phi_shape = 10, theta_shape = THETA_BASE, boost_phi = 100, boost_theta = 100),
  NB      = list(phi_shape = 10, theta_shape = THETA_BASE, boost_phi = 100, boost_theta = 100),
  GC      = list(phi_shape = 10, theta_shape = THETA_BASE, boost_phi = 100, boost_theta = 100)
)
OFFSET <- list(CMP = 100000L, Poisson = 200000L, NB = 300000L, GC = 400000L)

draw_factors <- function(sp) {
  Phi   <- matrix(rgamma(J * K, shape = sp$phi_shape,   rate = 1), nrow = J, ncol = K)
  Theta <- matrix(rgamma(K * I, shape = sp$theta_shape, rate = 1), nrow = K, ncol = I)
  for (k in 1:K) {
    Phi[block_vars[[k]], k] <- rgamma(length(block_vars[[k]]), shape = sp$boost_phi,   rate = 1)
    Theta[k, block_obs[[k]]] <- rgamma(length(block_obs[[k]]), shape = sp$boost_theta, rate = 1)
    Theta[k, ] <- Theta[k, ] / sum(Theta[k, ])   # Dirichlet-normalized rows
  }
  list(Phi = Phi, Theta = Theta)
}

draw_Y <- function(tag, Lambda) {
  Y <- matrix(0L, nrow = J, ncol = I)
  if (tag == "Poisson") {
    Y <- matrix(rpois(J * I, Lambda), nrow = J, ncol = I)
  } else if (tag == "NB") {
    Y <- matrix(rnbinom(J * I, size = as.vector(Lambda), prob = .25), nrow = J, ncol = I)
  } else if (tag == "CMP") {
    for (j in 1:J) for (i in 1:I) Y[j, i] <- rcmp(1, Lambda[j, i], nu = 2)
  } else if (tag == "GC") {
    for (j in 1:J) for (i in 1:I) Y[j, i] <- rgc(4, Lambda[j, i], 1)
  }
  t(Y)
}

for (tag in names(SPEC)) {
  tot <- 0; nz <- 0
  for (s in 1:NSEEDS) {
    set.seed(OFFSET[[tag]] + s)
    f <- draw_factors(SPEC[[tag]])
    Lambda <- f$Phi %*% f$Theta
    Y <- draw_Y(tag, Lambda)
    tot <- tot + sum(Y); nz <- nz + sum(Y == 0)
    write.csv(Y,          file.path(OUTDIR, sprintf("%s_Y_%d.csv", tag, s)))
    write.csv(t(f$Theta), file.path(OUTDIR, sprintf("%s_U_NK_%d.csv", tag, s)))
    write.csv(f$Phi,      file.path(OUTDIR, sprintf("%s_V_KM_%d.csv", tag, s)))
  }
  cat(sprintf("%-7s done: %4d datasets   Ybar %6.2f   zeros %5.1f%%\n",
              tag, NSEEDS, tot / (NSEEDS * I * J), 100 * nz / (NSEEDS * I * J)))
}
