# Anisotropic diffusion for the OU model: does the predicted covariance, rather than the
# predicted mean, cost the model its ability to tell experimental sequences from random
# controls?
#
# The fitted model assumes isotropic mutational noise (D = 2γI), which forces the
# predicted cloud to be either a sphere (nothing relaxed) or frozen at its stationary
# shape (everything relaxed). This script re-scores the last round with three diffusion
# matrices, holding the model's mean, J and γ fixed throughout:
#
#   identity     D = 2γI, i.e. the model exactly as fitted — must reproduce its saved AUC
#   mutational   D from the site-independent mutation model, scale fitted
#   fitted       D by closed-form least squares on the covariances of the training rounds
#
# The covariance is linear in D, so "fitted" needs no optimizer and no gradients, and
# because J and γ are held at their fitted values D cannot absorb J's role. Only the
# rounds the model was trained on enter the fit (`n_train_rounds` in its settings), so a
# held-out round is never used to predict itself.
#
# Usage (from any directory):
#   julia scripts/figures/anisotropic_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d1 d2 ...]
#
#   run_dir   subdirectory of results/<mdhfr|pse1>/ holding the trained models
#   variant   full: every round was used in training, so the scored round is in-sample;
#             lastout: the last round was held out and the scoring is a prediction
#   outdir    output folder for the figure and the .jld2 of results
#   d1 ...    only these dimensions (default: every model of the run)

import Pkg
Pkg.activate(@__DIR__)

using DiffusionEvolution
using DiffusionEvolution: get_gamma, compute_J, compute_parameters, lambda_eff,
                          compute_pca, compute_site_mut_stats
using JLD2, LinearAlgebra, StatsBase, Printf, MultivariateStats, PyPlot

length(ARGS) >= 4 || error("usage: julia anisotropic_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d ...]")
dataset, run_name, variant, outdir = ARGS[1:4]
dims = length(ARGS) > 4 ? parse.(Int, ARGS[5:end]) : nothing
variant in ("full", "lastout") || error("variant must be full or lastout, got $variant")

const REPO = normpath(joinpath(@__DIR__, "..", ".."))

if dataset == "dhfr"
    data = joinpath(REPO, "data", "dhfr")
    sub, prefix = "mdhfr", "mdhfr_analysis"
    natural = joinpath(data, "mDHFR_clean.fasta")
    wt = joinpath(data, "mDHFR.fasta")
    rounds = [joinpath(data, f) for f in ("Round1_Q15_C10_aa.aln", "Round2_Q15_C10_aa.aln",
        "Round3_Q15_C10_aa.aln", "Round4_Q15_C10_aa.aln", "Round5_Q15_C10_aa.aln", "Gen15_aa.aln")]
elseif dataset == "pse1"
    data = joinpath(REPO, "data", "pse1")
    sub, prefix = "pse1", "pse1_analysis"
    natural = joinpath(data, "PSE1_clean.fasta")
    wt = joinpath(data, "PSE1.fas")
    rounds = [joinpath(data, "Rnd10.fas"), joinpath(data, "Rnd20_init.fas")]
else
    error("dataset must be dhfr or pse1, got $dataset")
end

run_dir = joinpath(REPO, "results", sub, run_name)
isdir(run_dir) || error("no such run directory: $run_dir")
mkpath(outdir)

# ---------------------------------------------------------------- helpers ----

"AUC: the probability that a data sequence scores above a control one. 0.5 is chance."
function auc(a, b)
    r = tiedrank(vcat(a, b))
    na, nb = length(a), length(b)
    return (sum(r[1:na]) - na * (na + 1) / 2) / (na * nb)
end

"Log-density of the columns of X under N(mu, S), up to a constant common to all columns."
function gaussian_score(X, mu, S)
    C = cholesky(Symmetric(S))
    Xc = X .- mu
    return -0.5 .* vec(sum(Xc .* (C \ Xc), dims=1)) .- sum(log, diag(C.L))
end

"""
PCA of the natural sequences, cached in the run directory. Only `mean` and `proj` are
kept: projecting is `proj'(x - mean)`, which is what `predict` does, so no PCA object
has to be reconstructed from a possibly different MultivariateStats version.
"""
function pca_pieces(cache, natural, wt, d_max)
    if isfile(cache)
        f = JLD2.load(cache)
        if f["d_max"] >= d_max
            println("PCA read from $cache")
            return f["mean"], f["proj"]
        end
    end
    println("Computing PCA at d_max = $d_max (cached to $cache)")
    p = compute_pca([natural], wt; weight=false, maxoutdim=d_max)
    m, P = p.mean, Matrix(p.proj)
    jldsave(cache; mean=m, proj=P, d_max=size(P, 2))
    return m, P
end

"""
One-hot encode and project, in chunks: the full one-hot matrix would be several GB.

The encoding matches `reshape(onehotbatch(Z, 1:21), :, n)` used when the models were
fitted — residue `a` at site `i` sets row `(i-1)*21 + a` — so the coordinates here are on
the same axes as the saved means and covariances.
"""
function project(mean_vec, proj, Z, d_max; chunk=4000)
    L, n = size(Z)
    out = zeros(Float64, d_max, n)
    Pd = proj[:, 1:d_max]
    X = zeros(Float64, 21 * L, min(chunk, n))
    for a in 1:chunk:n
        b = min(a + chunk - 1, n)
        Xv = @view X[:, 1:(b - a + 1)]
        fill!(Xv, 0.0)
        for j in a:b, i in 1:L
            Xv[(i - 1) * 21 + Z[i, j], j - a + 1] = 1.0
        end
        out[:, a:b] = Pd' * (Xv .- mean_vec)
    end
    return out
end

# ------------------------------------------------------------------ setup ----

controls = sort([match(r"rand_seq_analysis_(.+)\.jld2", basename(p))[1]
                 for p in readdir(run_dir, join=true)
                 if occursin(r"rand_seq_analysis_.+\.jld2$", basename(p))])
isempty(controls) && error("no rand_seq_analysis_*.jld2 in $run_dir — run the rand_seq step first")
println("Controls found: ", join(controls, ", "))

model_path(d) = joinpath(run_dir, "$(prefix)_d_$(d)", "$(prefix)_d_$(d).pars.jld2")

# every dimension of the run, unless the caller restricted them
available = sort([parse(Int, split(basename(p), "_")[end])
                  for p in readdir(run_dir, join=true)
                  if occursin(Regex("^$(prefix)_d_\\d+\$"), basename(p))])
dvals = dims === nothing ? available : sort(intersect(dims, available))
isempty(dvals) && error("no models to analyse in $run_dir")
d_max = maximum(dvals)

mean_vec, proj = pca_pieces(joinpath(run_dir, "anisotropic_pca.jld2"), natural, wt, d_max)
fmut, _, _ = compute_site_mut_stats(rounds, wt)

results = Dict{String,Any}()

# ------------------------------------------------------ held-out diagnostics ----
# The shape of the predicted cloud at the scored round, before and after the noise is
# allowed to be anisotropic. These are the quantities the isotropic assumption spoils:
# under it the covariance is either a sphere (nothing relaxed) or the stationary shape
# (everything relaxed), and the observed round is neither. They depend only on the model
# and on the data, not on the random control, so they are computed once; `cov_data` and
# `mean_data` describe the rounds, so any control's file serves.

"Number of directions the variance is really spread over; equals d for a sphere."
eff_dirs(e) = sum(e)^2 / sum(abs2, e)

"""
Generalised eigenvalues of (Σ_empirical, Σ_model): the ratio of observed to predicted
width in each direction, so 1 everywhere is a perfect fit. Below 1 means the model is too
wide there — the damaging case, since control sequences that deviate pay no penalty.
"""
function mismatch(Σ_model, Σ_emp)
    L = cholesky(Symmetric(Matrix(Σ_model))).L
    return eigvals(Symmetric(L \ Matrix(Σ_emp) / L'))
end

f0 = jldopen(joinpath(run_dir, "rand_seq_analysis_$(first(controls)).jld2"))
mean_data0, cov_data0 = f0["mean_data"], f0["cov_data"]
x_pca_wt0, times0 = f0["x_pca_wt"], f0["times"]
close(f0)

diagnostics = let n = length(dvals)
    dg = (d=dvals, relaxed=zeros(Int, n), eff_iso=zeros(n), eff_fit=zeros(n), eff_data=zeros(n),
          mis_iso=zeros(n, 3), mis_fit=zeros(n, 3), mean_err=zeros(n), n_train=zeros(Int, n))

    println("\n=== $dataset / $run_name ($variant) — held-out round diagnostics ===")
    println("Target round $(times0[end]). The empirical covariance of that round is used to")
    println("score the predictions and never to make them.\n")
    println("    d   relaxed    effective directions         covariance mismatch, min/median/max")
    println("          of d    isotropic fitted  data      isotropic              fitted")

    for (i, d) in enumerate(dvals)
        x = JLD2.load(model_path(d))["x_opt"]
        st = JLD2.load(replace(model_path(d), ".pars.jld2" => ".settings.jld2"))["model_settings"]
        γ = get_gamma(x, d, st)
        λ, ϵ = lambda_eff(st), st.epsilon_sigma
        F = eigen(Symmetric(Matrix(compute_J(x, d, st.epsilon_J))))
        U, ev = F.vectors, F.values

        n_train = st.n_train_rounds
        train_covs = [Float64.(cov_data0[1:d, 1:d, k]) for k in 1:n_train]
        t_target = times0[end]

        # the model's own regularisation, applied to the empirical covariance too, so the
        # two are compared on equal terms
        reg(S) = Symmetric((1.0 - λ) * Matrix(S) + (λ + ϵ) * I)
        Σ_iso = reg(ou_covariance(U, ev, γ, isotropic_diffusion(γ, d), t_target))
        Σ_fit = reg(ou_covariance(U, ev, γ,
                    fit_diffusion(U, ev, γ, train_covs, times0[1:n_train]), t_target))
        Σ_emp = reg(Float64.(cov_data0[1:d, 1:d, end]))

        μ, _ = compute_parameters(x, γ, t_target, x_pca_wt0[1:d], d, st.epsilon_J, λ)
        δ = μ .- mean_data0[1:d, end]

        q_iso = mismatch(Σ_iso, Σ_emp)
        q_fit = mismatch(Σ_fit, Σ_emp)
        dg.relaxed[i] = count(>(1), 2 .* γ .* ev .* t_target)
        dg.eff_iso[i] = eff_dirs(eigvals(Σ_iso))
        dg.eff_fit[i] = eff_dirs(eigvals(Σ_fit))
        dg.eff_data[i] = eff_dirs(eigvals(Σ_emp))
        dg.mis_iso[i, :] = [minimum(q_iso), median(q_iso), maximum(q_iso)]
        dg.mis_fit[i, :] = [minimum(q_fit), median(q_fit), maximum(q_fit)]
        dg.mean_err[i] = sqrt(dot(δ, Σ_emp \ δ))
        dg.n_train[i] = n_train

        @printf("  %4d   %4d     %6.0f  %6.0f %6.0f    %6.3f %5.2f %6.2f   %6.3f %5.2f %6.2f\n",
                d, dg.relaxed[i], dg.eff_iso[i], dg.eff_fit[i], dg.eff_data[i],
                dg.mis_iso[i, 1], dg.mis_iso[i, 2], dg.mis_iso[i, 3],
                dg.mis_fit[i, 1], dg.mis_fit[i, 2], dg.mis_fit[i, 3])
    end
    dg
end

for control in controls
    f = jldopen(joinpath(run_dir, "rand_seq_analysis_$control.jld2"))
    Z_data, Z_random = f["Z_data"], f["Z_random"]
    signs, mean_data, cov_data = f["pca_signs"], f["mean_data"], f["cov_data"]
    idx_data, idx_random, x_pca_wt, times = f["idx_data"], f["idx_random"], f["x_pca_wt"], f["times"]
    saved = (ou=f["auc_ou"], static=f["auc_static"], oracle=f["auc_oracle"], dvals=f["dvals"])
    close(f)

    println("\nProjecting sequences for control $control …")
    X_data = signs[1:d_max] .* project(mean_vec, proj, Z_data, d_max)
    X_random = signs[1:d_max] .* project(mean_vec, proj, Z_random, d_max)

    n = length(dvals)
    out = (d=dvals, identity=zeros(n), mutational=zeros(n), fitted=zeros(n),
           static=zeros(n), oracle=zeros(n), saved_ou=zeros(n), n_train=zeros(Int, n))

    println("\n=== $dataset / $run_name ($variant) — control: $control ===")
    println("AUC: 0.5 = chance. D is fitted on the training rounds only.\n")
    println("    d    identity  mutational   fitted  |  static   oracle")

    for (i, d) in enumerate(dvals)
        x = JLD2.load(model_path(d))["x_opt"]
        st = JLD2.load(replace(model_path(d), ".pars.jld2" => ".settings.jld2"))["model_settings"]
        γ = get_gamma(x, d, st)
        λ, ϵ = lambda_eff(st), st.epsilon_sigma
        J = Matrix(compute_J(x, d, st.epsilon_J))
        F = eigen(Symmetric(J))
        U, ev = F.vectors, F.values

        n_train = st.n_train_rounds
        train_covs = [Float64.(cov_data[1:d, 1:d, k]) for k in 1:n_train]
        train_times = times[1:n_train]
        t_target = times[end]

        μ, _ = compute_parameters(x, γ, t_target, x_pca_wt[1:d], d, st.epsilon_J, λ)
        A = X_data[1:d, idx_data[end]]
        B = X_random[1:d, idx_random[end]]

        D_iso = isotropic_diffusion(γ, d)
        D_mut = mutational_diffusion(fmut[end, :], proj, signs, d)
        c = fit_diffusion_scale(U, ev, γ, D_mut, train_covs, train_times)
        D_fit = fit_diffusion(U, ev, γ, train_covs, train_times)

        vals = map((D_iso, c * Matrix(D_mut), D_fit)) do D
            S = ou_covariance(U, ev, γ, D, t_target)
            S = Symmetric((1.0 - λ) * S + (λ + ϵ) * I)
            auc(gaussian_score(A, μ, S), gaussian_score(B, μ, S))
        end

        j = findfirst(==(d), saved.dvals)
        out.identity[i], out.mutational[i], out.fitted[i] = vals
        out.static[i], out.oracle[i] = saved.static[j], saved.oracle[j]
        out.saved_ou[i], out.n_train[i] = saved.ou[j], n_train

        flag = abs(vals[1] - saved.ou[j]) > 2e-3 ? "  <-- MISMATCH vs saved OU $(round(saved.ou[j], digits=3))" : ""
        @printf("  %4d   %.3f     %.3f       %.3f   |  %.3f    %.3f%s\n",
                d, vals[1], vals[2], vals[3], out.static[i], out.oracle[i], flag)
    end

    results[control] = out
end

jldsave(joinpath(outdir, "anisotropic_diffusion.jld2");
        results=results, diagnostics=diagnostics, dataset=dataset, run=run_name, variant=variant)

# how the predicted cloud's shape changes once the noise may be anisotropic
figd = figure(figsize=(10.4, 4.2))
let r = diagnostics
    ax = figd.add_subplot(1, 2, 1)
    ax.plot(r.d, r.eff_iso, "-o", ms=3, color="C3", label="isotropic noise")
    ax.plot(r.d, r.eff_fit, "-o", ms=3, color="C0", label="fitted noise")
    ax.plot(r.d, r.eff_data, "--", color="k", label="data")
    ax.plot(r.d, r.d, ":", color="0.6", label="sphere")
    ax.set_xlabel("PCA dimensions d"); ax.set_ylabel("effective directions")
    ax.set_title("shape of the predicted cloud"); ax.legend(fontsize=7)

    ax = figd.add_subplot(1, 2, 2)
    ax.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax.fill_between(r.d, r.mis_iso[:, 1], r.mis_iso[:, 3], color="C3", alpha=0.2)
    ax.fill_between(r.d, r.mis_fit[:, 1], r.mis_fit[:, 3], color="C0", alpha=0.2)
    ax.plot(r.d, r.mis_iso[:, 2], "-o", ms=3, color="C3", label="isotropic noise")
    ax.plot(r.d, r.mis_fit[:, 2], "-o", ms=3, color="C0", label="fitted noise")
    ax.set_yscale("log")
    ax.set_xlabel("PCA dimensions d")
    ax.set_ylabel("observed / predicted width")
    ax.set_title("covariance mismatch (1 = perfect; band = min to max)")
    ax.legend(fontsize=7)
end
figd.suptitle("$dataset / $run_name ($variant): round $(times0[end]) " *
              (variant == "lastout" ? "held out" : "in sample"), fontsize=10)
figd.tight_layout()
for ext in ("png", "svg")
    figd.savefig(joinpath(outdir, "anisotropic_diagnostics.$ext"), dpi=200, bbox_inches="tight")
end
close(figd)

# ----------------------------------------------------------------- figure ----

fig = figure(figsize=(5.2 * length(controls), 4.2))
for (k, control) in enumerate(controls)
    ax = fig.add_subplot(1, length(controls), k)
    r = results[control]
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.plot(r.d, r.identity, "-o", ms=3, color="C3", label="D = 2γI (as fitted)")
    ax.plot(r.d, r.mutational, "-o", ms=3, color="C1", label="D mutational")
    ax.plot(r.d, r.fitted, "-o", ms=3, color="C0", label="D fitted")
    ax.plot(r.d, r.static, "--", color="0.35", label="static Gaussian")
    ax.plot(r.d, r.oracle, "--", color="k", label="oracle Gaussian")
    ax.set_xlabel("PCA dimensions d")
    ax.set_ylabel("AUC, data vs control")
    ax.set_title("$control")
    ax.set_ylim(0.0, 1.02)
    k == 1 && ax.legend(fontsize=7, loc="upper left")
end
fig.suptitle("$dataset / $run_name ($variant): round $(variant == "lastout" ? "held out" : "in sample") " *
             "scored under three diffusion matrices", fontsize=10)
fig.tight_layout()
for ext in ("png", "svg")
    fig.savefig(joinpath(outdir, "anisotropic_diffusion.$ext"), dpi=200, bbox_inches="tight")
end
close(fig)

println("\nWritten to $outdir")
