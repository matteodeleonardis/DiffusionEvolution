#=
    build_pca_cache.jl <dataset> <variant> <d_max> <out_file>

Compute the PCA of the natural sequences once and write it, with the projected round
coordinates, to <out_file> (see `build_pca_cache`). The fits at every d <= d_max then
read it instead of recomputing the same PCA: `fit(PCA, ...)` costs the same whatever d
is, since it eigendecomposes the full 21L x 21L covariance and truncates afterwards.

  <dataset>  dhfr | pse1
  <variant>  full | lastout   (the round files differ, so each gets its own cache)
  <d_max>    the largest latent dimension the run will fit
=#

import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using DiffusionEvolution
const DE = DiffusionEvolution

length(ARGS) == 4 || error("usage: build_pca_cache.jl <dhfr|pse1> <full|lastout> <d_max> <out_file>")
dataset, variant, d_max, out = ARGS[1], ARGS[2], parse(Int, ARGS[3]), ARGS[4]
dataset in ("dhfr", "pse1") || error("unknown dataset $(dataset)")
variant in ("full", "lastout") || error("unknown variant $(variant)")

file_nat, file_wt, files, _ = dataset == "dhfr" ? DE.dhfr_files(lastout=(variant == "lastout")) :
                                                 DE.pse1_files(lastout=(variant == "lastout"))

mkpath(dirname(abspath(out)))
DE.build_pca_cache(out, file_nat, file_wt, files; d_max=d_max, weight=false, whiten=false)
