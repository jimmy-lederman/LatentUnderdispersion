#!/usr/bin/env Rscript
# Per-seed dataset generation for the Section 6.3 factor study ("design B").
#
# The original generator (revison_experiments/factorexperiment/data/factordata.Rmd)
# produced ONE matrix per DGP from a fixed set.seed(123), so replicates in the
# submitted experiment varied only the heldout mask. This script draws a fresh
# (Theta, Phi, Y) per seed, so replicates vary the dataset itself and the
# reported SE is a sampling SE over datasets rather than Monte Carlo error over
# splits of one matrix.
#
# FAITHFUL TO THE Rmd: block structure, all gamma shape/rate constants, the
# per-DGP likelihood parameters (CMP nu=2, NB prob=.25, GC alpha=4), and CMP's
# distinct Theta base shape of 1 (the other three use 10). The conditional
# dispersions those constants imply -- .33/.5/1/4 -- are properties of the
# likelihood, not of the realized matrix, so they are unchanged by reseeding.
#
# TWO DELIBERATE FIXES to Rmd bugs, both latent at I=J=20:
#   1. ORIENTATION. The Rmd applies `Y <- t(Y)` in the Pois/NB/GC chunks but
#      NOT in the CMP chunk, leaving CMP transposed relative to the other three
#      (its rows index Phi/variables where the others index Theta/observations).
#      Here the transpose is applied uniformly: rows of Y are ALWAYS
#      observations, so truth for the row factors is always t(Theta).
#   2. GC ALLOCATION. The Rmd's GC chunk assigns into a `Y` it never allocates,
#      silently inheriting the 20x20 matrix left over from the NB chunk. Here
#      every DGP allocates its own Y.
#
# Usage: Rscript make_datasets.R <nseeds> <outdir>
suppressPackageStartupMessages(library(COMPoissonReg))

args    <- commandArgs(trailingOnly = TRUE)
NSEEDS  <- if (length(args) >= 1) as.integer(args[1]) else 250L
OUTDIR  <- if (length(args) >= 2) args[2] else "data"
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

J <- 20L; I <- 20L; K <- 3L

make_blocks <- function(n, K) split(1:n, cut(1:n, breaks = K, labels = FALSE))
block_vars  <- make_blocks(J, K)
block_obs   <- make_blocks(I, K)

# gamma-count sampler, verbatim from the Rmd (n=100 truncation included)
rgc <- function(alpha, beta, B) {
  x <- rep(0, B)
  for (b in 1:B) {
    tau_n <- rgamma(100, alpha, beta)
    x[b]  <- sum(cumsum(tau_n) <= 1)
  }
  if (B == 1) x[1] else x
}

# per-DGP gamma hyperparameters; CMP alone uses theta base shape 1
SPEC <- list(
  CMP  = list(phi_shape = 10, theta_shape = 1,  boost_phi = 100, boost_theta = 100),
  Poisson = list(phi_shape = 10, theta_shape = 10, boost_phi = 100, boost_theta = 100),
  NB   = list(phi_shape = 10, theta_shape = 10, boost_phi = 100, boost_theta = 100),
  GC   = list(phi_shape = 10, theta_shape = 10, boost_phi = 100, boost_theta = 100)
)
# distinct seed offset per DGP so the four streams are independent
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
  t(Y)   # FIX 1: uniform transpose -- rows are observations for every DGP
}

for (tag in names(SPEC)) {
  for (s in 1:NSEEDS) {
    set.seed(OFFSET[[tag]] + s)
    f <- draw_factors(SPEC[[tag]])
    Lambda <- f$Phi %*% f$Theta               # J x I
    Y <- draw_Y(tag, Lambda)                  # I x J after transpose
    write.csv(Y,          file.path(OUTDIR, sprintf("%s_Y_%d.csv", tag, s)))
    write.csv(t(f$Theta), file.path(OUTDIR, sprintf("%s_U_NK_%d.csv", tag, s)))  # I x K
    write.csv(f$Phi,      file.path(OUTDIR, sprintf("%s_V_KM_%d.csv", tag, s)))  # J x K
  }
  cat(sprintf("%-5s done: %d datasets\n", tag, NSEEDS))
}
