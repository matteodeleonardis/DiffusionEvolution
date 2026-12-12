# Shared code for the *_ou_distributions.jl figure scripts.
#
# For every trained OU model (one per latent dimension d) of a run, it draws:
#   1. `<prefix>_d_<d>.rounds.png`: the Gaussian predicted by the OU model at each
#      experimental round vs the empirical distribution of the sequences at that
#      round, weighted by their counts. Rounds not used for training are flagged
#      as "held out".
#   2. `<prefix>_d_<d>.stationary.png`: the stationary Gaussian of the OU model,
#      N(theta, J^-1), vs all the unique experimental sequences (no counts).
#   3. The same two figures with each cached random control (uniform, profile,
#      site_mut; data/random_samples) in place of the experimental sequences, in
#      `random_<control>/`.
#
# Everything is shown in planes of pairs of principal components of the natural
# alignment (PC1/PC2, PC3/PC4, PC5/PC6 by default), with the 1D marginals (data
# histogram vs model pdf) attached to the top and right of each plane. The Gaussian
# marginal of the model on a plane is just the corresponding entries of mu and Sigma.
#
# compute_pca now fixes the sign of each component (largest loading positive), but the
# existing models were trained before that, with signs set by the training machine's
# LAPACK. The signs of the training frame are therefore recovered from the data: see
# `consensus_signs`.

import Pkg
Pkg.activate(@__DIR__)

using JLD2, PyPlot, LinearAlgebra, StatsBase, MultivariateStats, Printf
using DiffusionEvolution: compute_pca, apply_pca, read_fasta, compute_J, compute_theta,
    get_gamma, compute_parameters, lambda_eff
import PyPlot: rc
using PyPlot: matplotlib

const A_ALPHABET = 21
# probability mass contained in the drawn model ellipses
const ELLIPSE_MASS = (0.5, 0.9, 0.99)

"""
    collect_models(run_dir, prefix)

Return the sorted `(d, pars_file, settings_file)` of all models `<prefix>_d_<d>` in `run_dir`.
"""
function collect_models(run_dir::AbstractString, prefix::AbstractString)
    models = Tuple{Int, String, String}[]
    for name in readdir(run_dir)
        m = match(Regex("^$(prefix)_d_([0-9]+)\$"), name)
        m === nothing && continue
        d = parse(Int, m.captures[1])
        pars = joinpath(run_dir, name, "$(name).pars.jld2")
        settings = joinpath(run_dir, name, "$(name).settings.jld2")
        if isfile(pars) && isfile(settings)
            push!(models, (d, pars, settings))
        else
            @warn "Skipping $name: missing .pars.jld2 or .settings.jld2"
        end
    end
    sort!(models, by=first)
    return models
end

"""
Project integer-encoded sequences `Z` (L x N) on the PCA components `pcs`, without
building the full one-hot matrix. Equivalent to `predict(pca, onehot(Z))[pcs, :]`.
"""
function project_sequences(pca, Z::AbstractMatrix{<:Integer}, pcs)
    P = projection(pca)[:, collect(pcs)]
    offset = vec(P' * pca.mean)
    L, N = size(Z)
    X = zeros(length(pcs), N)
    Threads.@threads for n in 1:N
        for i in 1:L
            row = Z[i, n] + A_ALPHABET * (i - 1)
            for k in eachindex(pcs)
                X[k, n] += P[row, k]
            end
        end
        X[:, n] .-= offset
    end
    return X
end

"""
    load_experiment(; natural, wt, rounds, times, d_max, pcs)

Fit the PCA on the natural alignment (same as in training), project the wild type on
the first `d_max` components and every unique experimental sequence on `pcs`.
Returns the experiment and the PCA (to project other sequence sets in the same frame).
"""
function load_experiment(; natural, wt, rounds, times, d_max, pcs)
    pca = compute_pca([natural], wt; weight=false, maxoutdim=d_max)
    @assert outdim(pca) >= d_max "PCA kept only $(outdim(pca)) components (< d_max=$d_max)"
    x0 = apply_pca(pca, [wt]; whiten=false, extreme=false, d=d_max)
    return project_rounds(pca, x0; wt, rounds, times, d_max, pcs), pca
end

"""
    project_rounds(pca, x0; wt, rounds, times, d_max, pcs)

Read the sequence files of `rounds` (FASTA or one sequence per line; duplicates become
counts), project the unique sequences on `pcs`, and compute the count-weighted mean
of every round on the first `d_max` components.
"""
function project_rounds(pca, x0; wt, rounds, times, d_max, pcs)
    Z, counts, wt_int = read_fasta(rounds, wt)
    X = project_sequences(pca, Z, pcs)

    # sanity check: the fast projection must agree with the package one
    x0_check = project_sequences(pca, reshape(wt_int, :, 1), pcs)
    @assert isapprox(vec(x0_check), x0[collect(pcs)]; atol=1e-8) "Projection mismatch"

    # count-weighted mean of every round on all d_max components, computed from the
    # one-hot frequencies (no need to project every sequence on d_max components)
    L = size(Z, 1)
    P = projection(pca)[:, 1:d_max]
    round_means = map(axes(counts, 2)) do r
        f = zeros(A_ALPHABET * L)
        for n in axes(Z, 2)
            c = counts[n, r]
            c == 0 && continue
            for i in 1:L
                f[Z[i, n] + A_ALPHABET * (i - 1)] += c
            end
        end
        f ./= sum(counts[:, r])
        P' * (f .- pca.mean)
    end

    return (; X, counts, x0, times, round_means)
end

"""
    align_signs(ex, x_pars, settings, d, train_times)

Per-model estimate of the PCA signs (combined over models in `consensus_signs`).
The sign of each principal component is arbitrary and can differ between the machine
used for training and this one (different BLAS/LAPACK). Find the sign vector `s` such
that the model, written in the local PCA frame as (D J D, D theta) with D = Diagonal(s),
best reproduces the count-weighted means of the training rounds. Each sign is chosen
by matching model and empirical means component-wise, iterating until stable
(the model mean depends on the signs through x0 in the training frame).
"""
function align_signs(ex, x_pars, settings, d, train_times; maxiter=20)
    gamma = get_gamma(x_pars, d, settings)
    idx = [findfirst(==(t), ex.times) for t in train_times]
    emp = [ex.round_means[r][1:d] for r in idx]
    s = ones(d)
    for it in 1:maxiter
        score = zeros(d)
        for (k, t) in enumerate(train_times)
            mu, _ = compute_parameters(x_pars, gamma, t, s .* ex.x0[1:d], d,
                settings[:epsilon_J], lambda_eff(settings))
            score .+= mu .* emp[k]   # mu in training frame, emp in local frame
        end
        s_new = ifelse.(score .< 0, -1.0, 1.0)
        s_new == s && break
        s = s_new
        it == maxiter && @warn "Sign alignment did not converge for d=$d"
    end
    return s
end

# max |model mean - data mean| over the training rounds, with the model mapped by `s`
function alignment_error(ex, x_pars, settings, d, train_times, s)
    gamma = get_gamma(x_pars, d, settings)
    return maximum(train_times) do t
        r = findfirst(==(t), ex.times)
        mu, _ = compute_parameters(x_pars, gamma, t, s .* ex.x0[1:d], d,
            settings[:epsilon_J], lambda_eff(settings))
        maximum(abs.(s .* mu .- ex.round_means[r][1:d]))
    end
end

"""
    consensus_signs(ex, models, train_times; gamma_min=1e-2)

All models of a run share the same PCA, so the sign of a component is the same for all
of them. The per-model estimate of `align_signs` is unreliable when gamma is tiny (the
model mean then stays at x0 whatever the signs) or for high-index components with mean
close to zero, so each component takes the majority vote of the models with
gamma >= gamma_min that include it (ties and components without votes: +1).
"""
function consensus_signs(ex, models, train_times; gamma_min=1e-2)
    d_max = maximum(first.(models))
    votes = zeros(d_max)
    nvotes = zeros(Int, d_max)
    for (d, pars_file, settings_file) in models
        x_pars = JLD2.load(pars_file)["x_opt"]
        settings = JLD2.load(settings_file)["model_settings"]
        gamma = get_gamma(x_pars, d, settings)
        if gamma < gamma_min
            println(@sprintf("  d = %d: gamma = %.3g < %.3g, not used for the sign vote", d, gamma, gamma_min))
            continue
        end
        votes[1:d] .+= align_signs(ex, x_pars, settings, d, train_times)
        nvotes[1:d] .+= 1
    end
    s = ifelse.(votes .< 0, -1.0, 1.0)
    flipped = findall(<(0), s)
    println("Consensus flipped PCs: ", isempty(flipped) ? "none" : join(flipped, ","))
    # split votes: less than 75% of the voting models agree
    contested = findall(k -> nvotes[k] > 0 && abs(votes[k]) < 0.5 * nvotes[k], 1:d_max)
    isempty(contested) || println("  split sign votes for PCs ", join(contested, ","))
    return s
end

# points on the ellipse containing probability `p` of a 2D Gaussian
function ellipse_points(mu, S, p; n=200)
    r = sqrt(-2.0 * log(1.0 - p))
    F = eigen(Symmetric(S))
    phi = range(0, 2pi, length=n)
    circle = vcat(cos.(phi)', sin.(phi)')
    E = F.vectors * Diagonal(sqrt.(max.(F.values, 0.0))) * circle .* r
    return mu[1] .+ E[1, :], mu[2] .+ E[2, :]
end

gauss_pdf(x, m, v) = exp.(-0.5 .* (x .- m) .^ 2 ./ v) ./ sqrt(2pi * v)

const MODEL_COLOR = "#08519c"
const WT_COLOR = "#ff7f00"

function set_style()
    rc("font", family="sans-serif", size=9)
    rc("axes", linewidth=0.8, labelsize=9, titlesize=10)
    rc("xtick", labelsize=8, direction="out")
    rc("ytick", labelsize=8, direction="out")
    rc("legend", fontsize=8, frameon=false)
    matplotlib.rcParams["svg.fonttype"] = "none"
end

function clean_axis!(ax)
    ax.spines["top"].set_visible(false)
    ax.spines["right"].set_visible(false)
    ax.tick_params(length=3, width=0.8)
end

# axis limits covering the bulk of the data and the outer model ellipses
function plot_limits(x, y, gaussians; q=0.001, pad=0.05)
    lims = map(1:2) do k
        v = k == 1 ? x : y
        lo, hi = quantile(v, q), quantile(v, 1 - q)
        for (m, S) in gaussians
            s = sqrt(-2.0 * log(1.0 - ELLIPSE_MASS[end])) * sqrt(S[k, k])
            lo, hi = min(lo, m[k] - s), max(hi, m[k] + s)
        end
        w = hi - lo
        (lo - pad * w, hi + pad * w)
    end
    return lims[1], lims[2]
end

"""
Joint panel on `ax`: data in the (x, y) plane (weighted 2D histogram, or scatter of unique
points), the model Gaussian as 50/90/99% ellipses, and the two marginals (data histogram
vs model pdf) on extra axes attached to the top and right of `ax`.
"""
function draw_joint!(ax, x, y, w, m, S, wt_xy, xedges, yedges, pc_pair;
        mode=:hist2d, data_color="0.35", cmap="Greys", data_label="data")
    if mode == :hist2d
        ax.hist2d(x, y; bins=[xedges, yedges], weights=w, density=true,
            norm=matplotlib.colors.LogNorm(), cmap=cmap, rasterized=true)
    else
        ax.scatter(x, y; s=1.5, color=data_color, alpha=0.25, lw=0, rasterized=true)
    end
    for (j, p) in enumerate(ELLIPSE_MASS)
        ex, ey = ellipse_points(m, S, p)
        ax.plot(ex, ey; color=MODEL_COLOR, lw=1.1, alpha=1.0 - 0.25 * (j - 1),
            label=j == 1 ? "OU model ($(join(round.(Int, 100 .* ELLIPSE_MASS), "/"))% mass)" : nothing)
    end
    ax.scatter([m[1]], [m[2]]; marker="x", color=MODEL_COLOR, s=25, lw=1.2, zorder=5, label="model mean")
    ax.scatter([wt_xy[1]], [wt_xy[2]]; marker="*", color=WT_COLOR, s=60, edgecolor="k", lw=0.4,
        zorder=6, label="wild type")
    ax.set_xlim(xedges[1], xedges[end])
    ax.set_ylim(yedges[1], yedges[end])
    ax.set_xlabel("PC$(pc_pair[1])")
    ax.set_ylabel("PC$(pc_pair[2])")
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    clean_axis!(ax)

    # marginal axes glued to the top and right of the joint axes (axes coordinates)
    ax_top = ax.inset_axes([0.0, 1.05, 1.0, 0.28]; sharex=ax)
    ax_right = ax.inset_axes([1.05, 0.0, 0.28, 1.0]; sharey=ax)

    ax_top.hist(x; bins=xedges, weights=w, density=true, color=data_color, alpha=0.55,
        edgecolor="none", label=data_label)
    gx = range(xedges[1], xedges[end], length=400)
    ax_top.plot(gx, gauss_pdf(gx, m[1], S[1, 1]); color=MODEL_COLOR, lw=1.2)

    ax_right.hist(y; bins=yedges, weights=w, density=true, color=data_color, alpha=0.55,
        edgecolor="none", orientation="horizontal")
    gy = range(yedges[1], yedges[end], length=400)
    ax_right.plot(gauss_pdf(gy, m[2], S[2, 2]), gy; color=MODEL_COLOR, lw=1.2)

    for a in (ax_top, ax_right)
        clean_axis!(a)
        a.tick_params(labelsize=6)
    end
    ax_top.tick_params(labelbottom=false)
    ax_top.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    ax_right.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(2))
    ax_right.tick_params(labelleft=false)
    ax_top.set_ylim(bottom=0)
    ax_right.set_xlim(left=0)
    return ax_top, ax_right
end

# model mean/covariance on the PC pair, mapped from the training to the local frame
function project_gaussian(mu, S, signs, pc_pair)
    idx = collect(pc_pair)
    sp = signs[idx]
    return sp .* mu[idx], (sp * sp') .* S[idx, idx]
end

function add_legend!(fig, ax, ax_top; y=1.0, loc="lower center")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_top.get_legend_handles_labels()
    fig.legend(vcat(h2, h1), vcat(l2, l1); loc=loc, ncol=length(l1) + length(l2),
        bbox_to_anchor=(0.5, y))
end

"""
Per-round figure: one column per round, one row per PC pair. Model Gaussian at time t
vs count-weighted data at the same round.
"""
function plot_rounds(ex, x_pars, settings, d, train_times, signs; pc_pairs, outfile, title,
        data_label="data (count-weighted)")
    gamma = get_gamma(x_pars, d, settings)
    x0 = signs .* ex.x0[1:d]   # wild type in the training frame
    pairs = filter(p -> maximum(p) <= d, pc_pairs)
    R, P = length(ex.times), length(pairs)

    model = map(ex.times) do t
        compute_parameters(x_pars, gamma, t, x0, d, settings[:epsilon_J], lambda_eff(settings))
    end

    fig, axs = PyPlot.subplots(P, R; figsize=(3.6 * R, 4.2 * P), squeeze=false)
    first_axes = nothing
    for (p, pair) in enumerate(pairs)
        i, j = pair
        gaussians = [project_gaussian(mu, S, signs, pair) for (mu, S) in model]
        xlim, ylim = plot_limits(ex.X[i, :], ex.X[j, :], gaussians)
        xedges = collect(range(xlim..., length=81))
        yedges = collect(range(ylim..., length=81))

        for r in 1:R
            t = ex.times[r]
            held_out = !(t in train_times)
            sel = findall(>(0), ex.counts[:, r])
            w = Float64.(ex.counts[sel, r])
            w ./= sum(w)
            m, S = gaussians[r]
            ax_top, ax_right = draw_joint!(axs[p, r], ex.X[i, sel], ex.X[j, sel], w, m, S,
                ex.x0[[i, j]], xedges, yedges, pair;
                mode=:hist2d, data_color=held_out ? "#cb181d" : "0.35",
                cmap=held_out ? "Reds" : "Greys", data_label=data_label)
            if p == 1
                ax_top.set_title(@sprintf("t = %d%s\n%d seqs, %d unique", t,
                    held_out ? " (held out)" : "", sum(ex.counts[:, r]), length(sel));
                    color=held_out ? "#cb181d" : "k")
            end
            (p == 1 && r == 1) && (first_axes = (axs[p, r], ax_top))
        end
    end
    # room for the marginal axes, which sit outside each joint axes
    fig.subplots_adjust(top=1.0 - 0.33 / P, bottom=0.12 / P, wspace=0.75, hspace=0.75)
    add_legend!(fig, first_axes...; y=0.0, loc="upper center")
    fig.suptitle(title; y=1.0 + 0.02 / P)
    fig.savefig(outfile; dpi=200, bbox_inches="tight")
    plt.close(fig)
end

"""
Stationary figure: N(theta, J^-1) vs all unique experimental sequences (no counts),
one panel per PC pair.
"""
function plot_stationary(ex, x_pars, settings, d, signs; pc_pairs, outfile, title,
        data_label="unique sequences")
    J = compute_J(x_pars, d, settings[:epsilon_J])
    theta = compute_theta(x_pars, d)
    S_eq = cholesky(Symmetric(J)) \ Matrix(I, d, d)
    S_eq = 0.5 * (S_eq + S_eq') + settings[:epsilon_sigma] * I
    pairs = filter(p -> maximum(p) <= d, pc_pairs)
    n = size(ex.X, 2)
    w = fill(1.0 / n, n)

    fig, axs = PyPlot.subplots(1, length(pairs); figsize=(3.9 * length(pairs), 4.6), squeeze=false)
    first_axes = nothing
    for (p, pair) in enumerate(pairs)
        i, j = pair
        m, S = project_gaussian(theta, S_eq, signs, pair)
        xlim, ylim = plot_limits(ex.X[i, :], ex.X[j, :], [(m, S)])
        xedges = collect(range(xlim..., length=81))
        yedges = collect(range(ylim..., length=81))
        ax_top, _ = draw_joint!(axs[1, p], ex.X[i, :], ex.X[j, :], w, m, S, ex.x0[[i, j]],
            xedges, yedges, pair; mode=:scatter, data_label="$data_label (n=$n)")
        p == 1 && (first_axes = (axs[1, p], ax_top))
    end
    fig.subplots_adjust(top=0.72, bottom=0.14, wspace=0.75)
    add_legend!(fig, first_axes...; y=0.0, loc="upper center")
    fig.suptitle(title; y=1.0)
    fig.savefig(outfile; dpi=200, bbox_inches="tight")
    plt.close(fig)
end

"""
    run_ou_distributions(; run_dir, prefix, natural, wt, rounds, times, train_times, outdir, label,
                           pc_pairs=[(1, 2), (3, 4), (5, 6)], dims=nothing,
                           random_dir=nothing, random_prefix=nothing,
                           random_controls=(:uniform, :profile, :site_mut))

Make the per-round and stationary figures for every model of `run_dir` (or only the
dimensions in `dims`). `rounds`/`times` are all the experimental rounds to show;
`train_times` the ones used in training.

If `random_dir` is given, the same figures are also made with the cached random
controls `<random_dir>/<random_prefix>_<control>_round_<t>.txt` in place of the
experimental sequences, in `<outdir>/random_<control>/`. The PCA frame and the sign
alignment always come from the experimental data.
"""
function run_ou_distributions(; run_dir, prefix, natural, wt, rounds, times, train_times,
        outdir, label, pc_pairs=[(1, 2), (3, 4), (5, 6)], dims=nothing,
        random_dir=nothing, random_prefix=nothing, random_controls=(:uniform, :profile, :site_mut))
    set_style()
    all_models = collect_models(run_dir, prefix)
    models = dims === nothing ? all_models : filter(m -> m[1] in dims, all_models)
    isempty(models) && error("No models found in $run_dir")
    println("Models in $run_dir: d = ", join(first.(models), ", "))

    d_max = maximum(first.(all_models))
    pcs = 1:maximum(maximum.(pc_pairs))
    ex, pca = load_experiment(; natural, wt, rounds, times, d_max, pcs)
    signs_all = consensus_signs(ex, all_models, train_times)
    mkpath(outdir)

    # random controls, projected in the same PCA frame
    controls = Pair{Symbol, Any}[]
    if random_dir !== nothing
        for c in random_controls
            files = [joinpath(random_dir, "$(random_prefix)_$(c)_round_$(t).txt") for t in times]
            missing_files = filter(!isfile, files)
            if !isempty(missing_files)
                @warn "Skipping random control $c: missing $(join(basename.(missing_files), ", "))"
                continue
            end
            push!(controls, c => project_rounds(pca, ex.x0; wt, rounds=files, times, d_max, pcs))
            mkpath(joinpath(outdir, "random_$(c)"))
        end
    end

    for (d, pars_file, settings_file) in models
        x_pars = JLD2.load(pars_file)["x_opt"]
        settings = JLD2.load(settings_file)["model_settings"]
        @assert settings[:d] == d
        @assert !settings[:whiten] && !settings[:extreme] "Only whiten=false, extreme=false is supported"
        gamma = get_gamma(x_pars, d, settings)
        signs = signs_all[1:d]
        println(@sprintf("d = %d  (gamma = %.4g, max |model mean - data mean| on training rounds: %.3g)",
            d, gamma, alignment_error(ex, x_pars, settings, d, train_times, signs)))

        base = joinpath(outdir, "$(label)_d_$(d)")
        plot_rounds(ex, x_pars, settings, d, train_times, signs; pc_pairs,
            outfile=base * ".rounds.png",
            title=@sprintf("%s, d = %d, γ = %.3g: OU Gaussian at each round vs data (count-weighted)", label, d, gamma))
        plot_stationary(ex, x_pars, settings, d, signs; pc_pairs,
            outfile=base * ".stationary.png",
            title=@sprintf("%s, d = %d: OU stationary distribution vs unique sequences", label, d))

        for (c, rex) in controls
            cbase = joinpath(outdir, "random_$(c)", "$(label)_d_$(d).random_$(c)")
            plot_rounds(rex, x_pars, settings, d, train_times, signs; pc_pairs,
                outfile=cbase * ".rounds.png", data_label="random $c (count-weighted)",
                title=@sprintf("%s, d = %d, γ = %.3g: OU Gaussian at each round vs random %s sequences", label, d, gamma, c))
            plot_stationary(rex, x_pars, settings, d, signs; pc_pairs,
                outfile=cbase * ".stationary.png", data_label="unique random $c sequences",
                title=@sprintf("%s, d = %d: OU stationary distribution vs unique random %s sequences", label, d, c))
        end
    end
    println("Figures written to $outdir")
end
