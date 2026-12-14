# OU model distributions (per-round and stationary Gaussians vs data and random
# controls) for any run directory: the generic form of the *_run0_*_ou_distributions.jl
# scripts. See ou_distributions_common.jl for the figures it draws.
#
# Usage (from any directory):
#   julia scripts/figures/ou_distributions_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d1 d2 ...]
#
#   run_dir   subdirectory of results/<mdhfr|pse1>/ holding the trained models
#   variant   full: every round was used in training; lastout: the last round was
#             held out (it is drawn and flagged as "held out")
#   outdir    output folder
#   d1 ...    only these dimensions (default: every model of the run)

include(joinpath(@__DIR__, "ou_distributions_common.jl"))

length(ARGS) >= 4 || error("usage: julia ou_distributions_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d ...]")
dataset, run_name, variant, outdir = ARGS[1:4]
dims = length(ARGS) > 4 ? parse.(Int, ARGS[5:end]) : nothing
variant in ("full", "lastout") || error("variant must be full or lastout, got $variant")

const REPO = normpath(joinpath(@__DIR__, "..", ".."))

if dataset == "dhfr"
    data = joinpath(REPO, "data", "dhfr")
    sub, prefix, random_prefix = "mdhfr", "mdhfr_analysis", "dhfr"
    natural = joinpath(data, "mDHFR_clean.fasta")
    wt = joinpath(data, "mDHFR.fasta")
    rounds = [joinpath(data, f) for f in ("Round1_Q15_C10_aa.aln", "Round2_Q15_C10_aa.aln",
        "Round3_Q15_C10_aa.aln", "Round4_Q15_C10_aa.aln", "Round5_Q15_C10_aa.aln", "Gen15_aa.aln")]
    times = [1, 2, 3, 4, 5, 15]
elseif dataset == "pse1"
    data = joinpath(REPO, "data", "pse1")
    sub, prefix, random_prefix = "pse1", "pse1_analysis", "pse1"
    natural = joinpath(data, "PSE1_clean.fasta")
    wt = joinpath(data, "PSE1.fas")
    rounds = [joinpath(data, "Rnd10.fas"), joinpath(data, "Rnd20_init.fas")]
    times = [10, 20]
else
    error("dataset must be dhfr or pse1, got $dataset")
end

run_ou_distributions(;
    run_dir = joinpath(REPO, "results", sub, run_name),
    prefix, natural, wt, rounds, times,
    train_times = variant == "full" ? times : times[1:end-1],
    outdir,
    label = "$(sub)_$(run_name)",
    dims,
    random_dir = joinpath(REPO, "data", "random_samples", random_prefix),
    random_prefix,
)
