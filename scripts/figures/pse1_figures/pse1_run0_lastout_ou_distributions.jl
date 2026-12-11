# OU model distributions for results/pse1/run0_lastout.
# For every model d: Gaussian of the OU model at each round vs count-weighted data,
# and stationary Gaussian vs unique sequences; the same with the random controls in
# data/random_samples. See ../ou_distributions_common.jl.
# Usage (from this directory): julia pse1_run0_lastout_ou_distributions.jl [d1 d2 ...]   (default: all models)

include(joinpath(@__DIR__, "..", "ou_distributions_common.jl"))

const DATA = joinpath(@__DIR__, "..", "..", "..", "data", "pse1")

run_ou_distributions(;
    run_dir = joinpath(@__DIR__, "..", "..", "..", "results", "pse1/run0_lastout"),
    prefix = "pse1_analysis",
    natural = joinpath(DATA, "PSE1_clean.fasta"),
    wt = joinpath(DATA, "PSE1.fas"),
    rounds = [joinpath(DATA, "Rnd10.fas"), joinpath(DATA, "Rnd20_init.fas")],
    times = [10, 20],
    train_times = [10],   # rounds used for training; the others are shown as held out
    outdir = joinpath(@__DIR__, "ou_distributions_run0_lastout"),
    label = "pse1_run0_lastout",
    dims = isempty(ARGS) ? nothing : parse.(Int, ARGS),
    # same figures with the cached random controls in place of the experimental data
    random_dir = joinpath(@__DIR__, "..", "..", "..", "data", "random_samples", "pse1"),
    random_prefix = "pse1",
)
