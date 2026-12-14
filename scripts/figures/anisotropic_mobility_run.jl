# Anisotropic *mobility* (Einstein form) warm-started from the isotropic fit:
# does promoting the scalar γ to a diagonal M = diag(m_1,…,m_d) improve the fit, and
# does the model still tell experimental sequences from random controls?
#
# Model (see src/anisotropic_mobility.jl and anisotropic_noise.pdf):
#
#     dx = -M J (x - θ) dt + sqrt(2M) dw,      M = γ S² = diag(m_1,…,m_d)
#
# The stationary law stays N(θ, J^{-1}) for every M, so J, h and the whole contact
# pipeline are untouched; what changes is that a PCA direction's relaxation rate m_i J_ii
# is no longer tied to its stationary width 1/J_ii.
#
# For each d the script
#   1. reads the isotropic optimum (J, θ, γ) of the trained model;
#   2. checks that the anisotropic kernel at M = γI reproduces compute_parameters to
#      machine precision — item 1 of §7 of the note;
#   3. fits u (m_i = γ exp(2u_i)) by L-BFGS with J and θ frozen, on the *training*
#      rounds' means and covariances only, penalty prior_noise·Σu²/d;
#   4. re-scores the last round, data vs every random control, under the isotropic and
#      the anisotropic (μ, Σ) — the isotropic column must reproduce the saved AUC.
#
# Usage (from any directory):
#   julia scripts/figures/anisotropic_mobility_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d1 d2 ...]
#
#   run_dir   subdirectory of results/<mdhfr|pse1>/ holding the trained models
#   variant   full: every round was used in training (the scored round is in sample);
#             lastout: the last round was held out, so the scoring is a prediction
#   outdir    output folder for the figures and the .jld2 of results
#   d1 ...    only these dimensions (default: every model of the run)
#
# Environment: PRIOR_NOISE (default 0.0), MAX_ITER (default 300).

import Pkg
Pkg.activate(@__DIR__)

using DiffusionEvolution
using DiffusionEvolution: get_gamma, compute_J, compute_theta, compute_parameters,
                          lambda_eff, compute_pca, MobilityRound
using JLD2, LinearAlgebra, StatsBase, Statistics, Printf, MultivariateStats, PyPlot
const Optim = DiffusionEvolution.Optim   # not a direct dependency of this environment

length(ARGS) >= 4 || error("usage: julia anisotropic_mobility_run.jl <dhfr|pse1> <run_dir> <full|lastout> <outdir> [d ...]")
dataset, run_name, variant, outdir = ARGS[1:4]
dims = length(ARGS) > 4 ? parse.(Int, ARGS[5:end]) : nothing
variant in ("full", "lastout") || error("variant must be full or lastout, got $variant")

const PRIOR_NOISE = parse(Float64, get(ENV, "PRIOR_NOISE", "0.0"))
const MAX_ITER = parse(Int, get(ENV, "MAX_ITER", "300"))
const REPO = normpath(joinpath(@__DIR__, "..", ".."))

if dataset == "dhfr"
    data = joinpath(REPO, "data", "dhfr")
    sub, prefix = "mdhfr", "mdhfr_analysis"
    natural = joinpath(data, "mDHFR_clean.fasta")
    wt = joinpath(data, "mDHFR.fasta")
elseif dataset == "pse1"
    data = joinpath(REPO, "data", "pse1")
    sub, prefix = "pse1", "pse1_analysis"
    natural = joinpath(data, "PSE1_clean.fasta")
    wt = joinpath(data, "PSE1.fas")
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
PCA of the natural sequences, cached in the run directory (shared with
anisotropic_run.jl). Only `mean` and `proj` are kept: projecting is `proj'(x - mean)`.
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

"One-hot encode and project, in chunks (the full one-hot matrix would be several GB)."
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

model_path(d) = joinpath(run_dir, "$(prefix)_d_$(d)", "$(prefix)_d_$(d).pars.jld2")

available = sort([parse(Int, split(basename(p), "_")[end])
                  for p in readdir(run_dir, join=true)
                  if occursin(Regex("^$(prefix)_d_\\d+\$"), basename(p))])
dvals = dims === nothing ? available : sort(intersect(dims, available))
isempty(dvals) && error("no models to analyse in $run_dir")
d_max = maximum(dvals)

controls = sort([match(r"rand_seq_analysis_(.+)\.jld2", basename(p))[1]
                 for p in readdir(run_dir, join=true)
                 if occursin(r"rand_seq_analysis_.+\.jld2$", basename(p))])
isempty(controls) && error("no rand_seq_analysis_*.jld2 in $run_dir — run the rand_seq step first")
println("Controls found: ", join(controls, ", "))
println("prior_noise = $PRIOR_NOISE, max iterations = $MAX_ITER")

# --------------------------------------------------------- the mobility fit ----

# the per-round latent means and covariances are the same in every control file (only
# the random half differs), so the fit is done once per d
ref = jldopen(joinpath(run_dir, "rand_seq_analysis_$(controls[1]).jld2"))
mean_data, cov_data, times = ref["mean_data"], ref["cov_data"], ref["times"]
x_pca_wt, signs = ref["x_pca_wt"], ref["pca_signs"]
close(ref)

println("\n=== $dataset / $run_name ($variant): fitting the mobility ===")
println("objective: data term of the training rounds, J and θ frozen at the isotropic optimum\n")

fits = Dict{Int,Any}()
for d in dvals
    x = JLD2.load(model_path(d))["x_opt"]
    st = JLD2.load(replace(model_path(d), ".pars.jld2" => ".settings.jld2"))["model_settings"]
    γ = get_gamma(x, d, st)
    λ, ϵJ, ϵΣ = lambda_eff(st), st.epsilon_J, st.epsilon_sigma
    J = Matrix(compute_J(x, d, ϵJ))
    θ = compute_theta(x, d)
    x0 = x_pca_wt[1:d]
    n_train = st.n_train_rounds
    t_target = times[end]

    # (2) the anisotropic kernel at M = γI must be the isotropic one
    μ_iso, Σ_iso = compute_parameters(x, γ, t_target, x0, d, ϵJ, λ)
    μ_chk, Σ0_chk, _ = aniso_moments(fill(γ, d), J, θ, x0, t_target)
    Σ_chk = (1 - λ) * Σ0_chk + (λ + ϵJ) * I
    kernel_err = max(maximum(abs, μ_chk - μ_iso) / max(maximum(abs, μ_iso), eps()),
                     maximum(abs, Σ_chk - Σ_iso) / maximum(abs, Σ_iso))

    rounds = [MobilityRound(times[k], mean_data[1:d, k], Float64.(cov_data[1:d, 1:d, k]))
              for k in 1:n_train]
    fit = fit_mobility(J, θ, x0, rounds, γ; λ=λ, ϵ=ϵJ, prior_noise=PRIOR_NOISE,
                       iterations=MAX_ITER)

    μ_ani, Σ0_ani, _ = aniso_moments(fit.m, J, θ, x0, t_target)
    Σ_ani = (1 - λ) * Σ0_ani + (λ + ϵJ) * I

    fits[d] = (γ=γ, m=fit.m, u=fit.u, f0=fit.f0, f1=fit.f1, g0=fit.g0,
               iters=Optim.iterations(fit.res), converged=Optim.converged(fit.res),
               n_train=n_train, kernel_err=kernel_err,
               μ_iso=μ_iso, Σ_iso=Σ_iso, μ_ani=μ_ani, Σ_ani=Σ_ani)

    @printf("d = %4d  kernel check %.1e | f %.6f -> %.6f (Δ = %.3e) | |g0| = %.2e, traceless %.2e | m/γ in [%.3g, %.3g] | %d iters%s\n",
            d, kernel_err, fit.f0, fit.f1, fit.f0 - fit.f1, norm(fit.g0),
            norm(fit.g0 .- mean(fit.g0)), minimum(fit.m) / γ, maximum(fit.m) / γ,
            Optim.iterations(fit.res), Optim.converged(fit.res) ? "" : "  <-- NOT CONVERGED")
end

# ------------------------------------------------------- scoring vs controls ----

mean_vec, proj = pca_pieces(joinpath(run_dir, "anisotropic_pca.jld2"), natural, wt, d_max)

results = Dict{String,Any}()
for control in controls
    f = jldopen(joinpath(run_dir, "rand_seq_analysis_$control.jld2"))
    Z_data, Z_random = f["Z_data"], f["Z_random"]
    idx_data, idx_random = f["idx_data"], f["idx_random"]
    saved = (ou=f["auc_ou"], static=f["auc_static"], oracle=f["auc_oracle"], dvals=f["dvals"])
    close(f)

    println("\nProjecting sequences for control $control …")
    X_data = signs[1:d_max] .* project(mean_vec, proj, Z_data, d_max)
    X_random = signs[1:d_max] .* project(mean_vec, proj, Z_random, d_max)

    n = length(dvals)
    out = (d=dvals, isotropic=zeros(n), anisotropic=zeros(n), static=zeros(n),
           oracle=zeros(n), saved_ou=zeros(n))

    println("\n=== $dataset / $run_name ($variant) — control: $control ===")
    println("AUC: 0.5 = chance. M is fitted on the training rounds only.\n")
    println("    d   isotropic  anisotropic  |  static   oracle")

    for (i, d) in enumerate(dvals)
        F = fits[d]
        A = X_data[1:d, idx_data[end]]
        B = X_random[1:d, idx_random[end]]
        a_iso = auc(gaussian_score(A, F.μ_iso, F.Σ_iso), gaussian_score(B, F.μ_iso, F.Σ_iso))
        a_ani = auc(gaussian_score(A, F.μ_ani, F.Σ_ani), gaussian_score(B, F.μ_ani, F.Σ_ani))

        j = findfirst(==(d), saved.dvals)
        out.isotropic[i], out.anisotropic[i] = a_iso, a_ani
        out.static[i], out.oracle[i] = saved.static[j], saved.oracle[j]
        out.saved_ou[i] = saved.ou[j]

        flag = abs(a_iso - saved.ou[j]) > 2e-3 ? "  <-- MISMATCH vs saved OU $(round(saved.ou[j], digits=3))" : ""
        @printf("  %4d    %.3f       %.3f     |  %.3f    %.3f%s\n",
                d, a_iso, a_ani, out.static[i], out.oracle[i], flag)
    end
    results[control] = out
end

jldsave(joinpath(outdir, "anisotropic_mobility.jld2");
        results=results, dataset=dataset, run=run_name, variant=variant,
        prior_noise=PRIOR_NOISE,
        mobility=Dict(d => fits[d].m for d in dvals), gamma=Dict(d => fits[d].γ for d in dvals),
        objective=Dict(d => (fits[d].f0, fits[d].f1) for d in dvals))

# ----------------------------------------------------------------- figures ----

fig = figure(figsize=(5.2 * length(controls), 4.2))
for (k, control) in enumerate(controls)
    ax = fig.add_subplot(1, length(controls), k)
    r = results[control]
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.plot(r.d, r.isotropic, "-o", ms=3, color="C3", label="M = γI (as fitted)")
    ax.plot(r.d, r.anisotropic, "-o", ms=3, color="C0", label="M anisotropic (fitted)")
    ax.plot(r.d, r.static, "--", color="0.35", label="static Gaussian")
    ax.plot(r.d, r.oracle, "--", color="k", label="oracle Gaussian")
    ax.set_xlabel("PCA dimensions d")
    ax.set_ylabel("AUC, data vs control")
    ax.set_title("$control")
    ax.set_ylim(0.0, 1.02)
    k == 1 && ax.legend(fontsize=7, loc="lower left")
end
fig.suptitle("$dataset / $run_name ($variant): round $(variant == "lastout" ? "held out" : "in sample") " *
             "scored with isotropic vs anisotropic mobility (prior_noise = $PRIOR_NOISE)", fontsize=10)
fig.tight_layout()
for ext in ("png", "svg")
    fig.savefig(joinpath(outdir, "anisotropic_mobility_auc.$ext"), dpi=200, bbox_inches="tight")
end
close(fig)

# fitted spectrum m_i / γ versus PCA index — the relevance-determination claim
fig = figure(figsize=(5.6, 4.2))
ax = fig.add_subplot(1, 1, 1)
for d in dvals
    ax.plot(1:d, fits[d].m ./ fits[d].γ, lw=1.0, label="d = $d")
end
ax.axhline(1.0, color="k", lw=0.8, ls=":")
ax.set_yscale("log")
ax.set_xlabel("PCA index i")
ax.set_ylabel(raw"$m_i / \gamma$")
ax.set_title("$dataset / $run_name ($variant): fitted mobility spectrum")
ax.legend(fontsize=6, ncol=2)
fig.tight_layout()
for ext in ("png", "svg")
    fig.savefig(joinpath(outdir, "anisotropic_mobility_spectrum.$ext"), dpi=200, bbox_inches="tight")
end
close(fig)

println("\nWritten to $outdir")
