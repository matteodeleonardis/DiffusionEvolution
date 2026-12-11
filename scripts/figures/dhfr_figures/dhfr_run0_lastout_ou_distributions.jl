# OU model distributions for results/mdhfr/run0_lastout.
# For every model d: Gaussian of the OU model at each round vs count-weighted data,
# and stationary Gaussian vs unique sequences; the same with the random controls in
# data/random_samples. See ../ou_distributions_common.jl.
# Usage (from this directory): julia dhfr_run0_lastout_ou_distributions.jl [d1 d2 ...]   (default: all models)

include(joinpath(@__DIR__, "..", "ou_distributions_common.jl"))

const DATA = joinpath(@__DIR__, "..", "..", "..", "data", "dhfr")

run_ou_distributions(;
    run_dir = joinpath(@__DIR__, "..", "..", "..", "results", "mdhfr/run0_lastout"),
    prefix = "mdhfr_analysis",
    natural = joinpath(DATA, "mDHFR_clean.fasta"),
    wt = joinpath(DATA, "mDHFR.fasta"),
    rounds = [joinpath(DATA, "Round1_Q15_C10_aa.aln"), joinpath(DATA, "Round2_Q15_C10_aa.aln"),
              joinpath(DATA, "Round3_Q15_C10_aa.aln"), joinpath(DATA, "Round4_Q15_C10_aa.aln"),
              joinpath(DATA, "Round5_Q15_C10_aa.aln"), joinpath(DATA, "Gen15_aa.aln")],
    times = [1, 2, 3, 4, 5, 15],
    train_times = [1, 2, 3, 4, 5],   # rounds used for training; the others are shown as held out
    outdir = joinpath(@__DIR__, "ou_distributions_run0_lastout"),
    label = "mdhfr_run0_lastout",
    dims = isempty(ARGS) ? nothing : parse.(Int, ARGS),
    # same figures with the cached random controls in place of the experimental data
    random_dir = joinpath(@__DIR__, "..", "..", "..", "data", "random_samples", "dhfr"),
    random_prefix = "dhfr",
)
