import Pkg
Pkg.activate(joinpath(@__DIR__, ".."))

using Revise
using DiffusionEvolution
const df = DiffusionEvolution
using Flux

file0 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/uniprot/mDHFR.fasta"
file1 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/GenEarly/Oct10_QComp/Round1_Q15_C10_aa.aln"
file2 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/GenEarly/Oct10_QComp/Round2_Q15_C10_aa.aln"
file3 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/GenEarly/Oct10_QComp/Round3_Q15_C10_aa.aln"
file4 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/GenEarly/Oct10_QComp/Round4_Q15_C10_aa.aln"
file5 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/GenEarly/Oct10_QComp/Round5_Q15_C10_aa.aln"
file15 = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/Gen15/Gen15_aa.aln"

file_nat = "/home/matteo/Projects/mDHFR/dhfr_neutral_evolution/DHFR/uniprot/mDHFR_clean.fasta"
file_rounds = [file1, file2, file3, file4, file5, file15]

pca = df.compute_pca([file_nat]; maxoutdim=4, weight=false);
Z, _, _ = df.read_fasta(file_rounds)
x_1hot = Float64.(reshape(Flux.onehotbatch(Z, collect(1:21)), :, size(Z,2)))
d=5
x_pca = zeros(d, size(x_1hot, 2))
d_large = div(d, 2) + (d%2)
d_small = div(d, 2)
extreme_proj = pca.proj[:,vcat(1:d_large, end-d_small+1:end)]
x_pca .= transpose(extreme_proj) * (x_1hot .- pca.mean)





data_maxoutdim = df.process_data(file_nat, file0, [file1, file2, file3, file4, file5, file15], [1,2,3,4,5, 15]; 
    weight=false, whiten=false, extreme=true, d=3)

epsilon_J = 1e-5

d=2
results, model_settings, gamma_min_empirical, data = learn(file_nat, file0, [file1, file2, file3, file4, file5, file15], [1,2,3,4,5, 15];
    whiten=false, weight=false, extreme=true, opt_pkg=:Optim, d=d, initialize=6, epsilon_J=epsilon_J, epsilon_sigma=1e-7)

J_tens, h_tens, gamma = get_params_tens(results.minimizer, pca, d, epsilon_J, 21, 186; whiten=true)

inference = infer_series(results[2][2], results[1])
fit_data = fit_series(results[1])


