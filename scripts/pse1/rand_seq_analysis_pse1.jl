import Pkg
Pkg.activate(joinpath(@__DIR__, "../../"))

using DiffusionEvolution

file_wt = joinpath(@__DIR__, "../../data/pse1/PSE1.fas")
file_round1 = joinpath(@__DIR__, "../../data/pse1/Rnd10.fas")
file_round2 = joinpath(@__DIR__, "../../data/pse1/Rnd20_init.fas")
file_nat = joinpath(@__DIR__, "../../data/pse1/PSE1_clean.fasta")

rand_seq = Symbol(ARGS[1])
model_pars = ARGS[2:end]

# pc_weighted / pc_profile: the control depends on d (projector W of the top-d PCs), so
# one control and one analysis per model dimension (named <control>_d<d>); every model
# still votes for the PCA sign alignment
if rand_seq in (:pc_weighted, :pc_profile)
    for d in sort(unique([parse(Int, split(split(basename(p), ".")[1], "_")[end]) for p in model_pars]))
        rand_seq_analysis_pse1(
            file_wt,
            [file_round1, file_round2],
            file_nat,
            Symbol("$(rand_seq)_d$d"),
            model_pars;
            dims=[d])
    end
else
    rand_seq_analysis_pse1(
        file_wt, 
        [file_round1, file_round2], 
        file_nat, 
        rand_seq,
        model_pars
    )
end
