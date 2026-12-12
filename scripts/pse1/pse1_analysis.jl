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
contacts_file = joinpath(@__DIR__, "../../data/pse1/contact_map.jld2")

run_analysis_pse1(
    d=d, 
    opt_pkg=:Optim, 
    output_root=output_root,
    contacts_file=contacts_file,
    lastout=(variant == "lastout")
)
