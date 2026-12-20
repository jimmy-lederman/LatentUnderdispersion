#!/usr/bin/env Rscript
# Section 6.3 data generation: the staircase support design the paper reports.

suppressPackageStartupMessages(library(COMPoissonReg))

args       <- commandArgs(trailingOnly = TRUE)
NSEEDS     <- if (length(args) >= 1) as.integer(args[1]) else 250L
OUTDIR     <- if (length(args) >= 2) args[2] else "stair_data"
THETA_BASE <- if (length(args) >= 3) as.numeric(args[3]) else 10
dir.create(OUTDIR, showWarnings = FALSE, recursive = TRUE)

J <- 20L; I <- 20L; K <- 3L

make_blocks <- function(n, K) split(1:n, cut(1:n, breaks = K, labels = FALSE))
block_vars  <- make_blocks(J, K)              # 1:7, 8:13, 14:20

# Overlapping staircase supports on the observation side
block_obs <- list(1:11, 6:18, c(14:20, 1:6))

stopifnot(all(unlist(block_obs) >= 1), all(unlist(block_obs) <= I))

# gamma-count sampler (n = 100 truncation)
rgc <- function(alpha, beta, B) {
  x <- rep(0, B)
  for (b in 1:B) {
    tau_n <- rgamma(100, alpha, beta)
    x[b]  <- sum(cumsum(tau_n) <= 1)
  }
  if (B == 1) x[1] else x
}

# One theta base shape for all four DGPs, so they differ only in the
# conditional law of Y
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
