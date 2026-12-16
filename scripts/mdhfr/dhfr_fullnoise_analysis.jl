import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using DiffusionEvolution

# usage: julia dhfr_fullnoise_analysis.jl <d> <output_root> <full|lastout> <warm_root>
#   Fit the full-noise OU model (dx = -MΓ(x-θ)dt + sqrt(2M)dw, M = LL' full),
#   warm-started from the diagonal-mobility fit at <warm_root> (its .pars.jld2 / .settings.jld2 /
#   .optimization.log), with the same hyperparameters and stopping rule.
#   The PCA cache, if any, is read from DE_PCA_CACHE (see scripts/build_pca_cache.jl).
#   DE_FULLNOISE_PRIOR_N sets prior_N (default: prior_J of the warm start).
length(ARGS) in (3, 4) || error("usage: dhfr_fullnoise_analysis.jl <d> <output_root> <full|lastout> [<warm_root>]")
d = parse(Int, ARGS[1])
output_root = ARGS[2]
variant = ARGS[3]
variant in ("full", "lastout") || error("unknown variant $(variant): use full or lastout")
warm_root = length(ARGS) == 4 ? ARGS[4] : nothing   # none: from scratch (isotropic :natural init, M = gamma0 I)
pca_cache = get(ENV, "DE_PCA_CACHE", "")
pca_cache = isempty(pca_cache) ? nothing : pca_cache
prior_N = (v = get(ENV, "DE_FULLNOISE_PRIOR_N", ""); isempty(v) ? nothing : parse(Float64, v))

run_fullnoise_analysis(dataset="dhfr", d=d, output_root=output_root, warm_root=warm_root,
    lastout=(variant == "lastout"), pca_cache=pca_cache, prior_N=prior_N)
