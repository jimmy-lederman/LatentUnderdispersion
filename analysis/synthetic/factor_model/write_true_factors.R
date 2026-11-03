# Recover and save the true factor matrices (Theta, Phi) for the Section 6.3
# datasets by replaying each DGP section of factordata.Rmd up to the point
# where the factors are drawn (all sections call set.seed(123) and draw
# Phi/Theta before any Y emission, so no COMPoissonReg needed).
#
# Validation: the CMP replay must reproduce data/CMPU_NK2.csv exactly.
# Note: Poisson, NB, and GC share one seed and one rgamma sequence, so their
# true factors are identical; three identical files are written for clarity.
#
# Usage: Rscript write_true_factors.R

datadir <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))),
                     "../../../revison_experiments/factorexperiment/data")

make_blocks <- function(n, K) split(1:n, cut(1:n, breaks = K, labels = FALSE))

J <- 20; I <- 20; K <- 3

# ---- CMP section (factordata.Rmd lines 17-59) ----
set.seed(123)
block_vars <- make_blocks(J, K)
block_obs  <- make_blocks(I, K)
shape_base_theta <- 1;   rate_base_theta <- 1
shape_base_phi   <- 10;  rate_base_phi   <- 1
shape_boost      <- 100; rate_boost      <- 1
shape_boost_phi  <- 100; rate_boost_phi  <- 1
Phi   <- matrix(rgamma(J*K, shape = shape_base_phi, rate = rate_base_phi), nrow = J, ncol = K)
Theta <- matrix(rgamma(K*I, shape = shape_base_theta, rate = rate_base_theta), nrow = K, ncol = I)
for (k in 1:K) {
  Phi[block_vars[[k]], k]  <- rgamma(length(block_vars[[k]]), shape = shape_boost_phi, rate = rate_boost_phi)
  Theta[k, block_obs[[k]]] <- rgamma(length(block_obs[[k]]), shape = shape_boost, rate = rate_boost)
  Theta[k,] <- Theta[k,] / sum(Theta[k,])
}
# validate against the truth file written by the original Rmd run
ref <- as.matrix(read.csv(file.path(datadir, "CMPU_NK2.csv"), row.names = 1))
stopifnot(max(abs(ref - Theta)) < 1e-12)
cat("CMP replay matches CMPU_NK2.csv exactly -> RNG replay is faithful\n")
write.csv(Phi, file.path(datadir, "CMPV_KM.csv"))

# ---- Poisson / NB / GC sections (identical seed + rgamma sequence) ----
set.seed(123)
block_vars <- make_blocks(J, K)
block_obs  <- make_blocks(I, K)
shape_base <- 10;  rate_base  <- 1
shape_boost <- 100; rate_boost <- 1
Phi   <- matrix(rgamma(J*K, shape = shape_base, rate = rate_base), nrow = J, ncol = K)
Theta <- matrix(rgamma(K*I, shape = shape_base, rate = rate_base), nrow = K, ncol = I)
for (k in 1:K) {
  Phi[block_vars[[k]], k]  <- rgamma(length(block_vars[[k]]), shape = shape_boost, rate = rate_boost)
  Theta[k, block_obs[[k]]] <- rgamma(length(block_obs[[k]]), shape = shape_boost, rate = rate_boost)
  Theta[k,] <- Theta[k,] / sum(Theta[k,])
}
for (name in c("Pois", "NB", "GC")) {
  write.csv(Theta, file.path(datadir, paste0(name, "U_NK.csv")))
  write.csv(Phi,   file.path(datadir, paste0(name, "V_KM.csv")))
}
cat("wrote PoisU_NK/NBU_NK/GCU_NK (identical by construction) + Phi files\n")
