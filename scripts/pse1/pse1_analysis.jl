import Pkg
Pkg.activate(joinpath(@__DIR__, "..", ".."))

using DiffusionEvolution

# usage: julia pse1_analysis.jl <d> <output_root> [full|lastout]
#   full    (default) train on every experimental round
#   lastout train without the last experimental round (round 20)
d = parse(Int, ARGS[1])
output_root = ARGS[2]
variant = length(ARGS) >= 3 ? ARGS[3] : "full"
variant in ("full", "lastout") || error("unknown variant $(variant): use full or lastout")
# optional 4th argument (or DE_PCA_CACHE): a cache written by scripts/build_pca_cache.jl,
# so that the fits at every d share one PCA instead of recomputing it. Missing or stale
# -> the PCA is computed as usual.
pca_cache = length(ARGS) >= 4 ? ARGS[4] : get(ENV, "DE_PCA_CACHE", "")
pca_cache = isempty(pca_cache) ? nothing : pca_cache
contacts_file = joinpath(@__DIR__, "../../data/pse1/contact_map.jld2")

run_analysis_pse1(
    d=d, 
    opt_pkg=:Optim, 
    output_root=output_root,
    contacts_file=contacts_file,
    lastout=(variant == "lastout"),
    pca_cache=pca_cache
)
