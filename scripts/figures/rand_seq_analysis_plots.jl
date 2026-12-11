# Figures of the random-sequence control analysis, rebuilt from the file it saves
# (results/<data>/<run>/rand_seq_analysis_<control>.jld2; see
# src/analysis/rand_seq_analysis_core.jl for its content).
#
# Usage (from any directory):
#   julia scripts/figures/rand_seq_analysis_plots.jl <file.jld2> [<file.jld2> ...]
#
# Options (after the files):
#   --models d1,d2,...   per-model figures only for these d (default: all models)
#   --moments d1,d2,...  PCA moment comparison at these d (default: largest d)
#   --outdir DIR         output folder (default: rand_seq_figures_<control>/ next to the file)
#
# Figures (png):
#   summary_auc.png, summary_pvalue.png       AUC / p-value vs d for OU, Gaussian baselines, pHMM
#   trajectory_reconstruction_pvalue.png      former trajectory_reconstruction_pvalue_<control>.png
#   hamming_from_wt.png                       former d_hamm_init_<control>.png
#   phmm_held_out.png                         former pHMM histogram
#   phmm_unseen_mutations.png                 mutations never seen in the pHMM training rounds
#   moments_d_<d>.png                         former moments_<control>.pca_*_comparison (3 rows)
#   d_<d>/ou_log_likelihood_rounds.png        former rand_seq_log_likelihood_<control>.png
#   d_<d>/trajectory_reconstruction.png       former trajectory_reconstruction_wt_likelihood_<control>.png
#   d_<d>/held_out_scores.png                 OU, static, oracle and pHMM scores on the held-out round
#   d_<d>/ou_vs_phmm.png                      per-sequence OU vs pHMM score, colored by unseen mutations
#   d_<d>/score_vs_hamming.png                OU and pHMM score vs Hamming distance from the wild type
#   d_<d>/pca_visibility.png                  fraction of each variant's mutations in the top-d PCs

import Pkg
Pkg.activate(@__DIR__)

using JLD2, PyPlot, StatsBase, LinearAlgebra, Printf
using PyPlot: matplotlib

const C_DATA = "#d95f02"
const C_RAND = "#7570b3"

function set_style()
    rc = PyPlot.rc
    rc("font", family="sans-serif", size=9)
    rc("axes", linewidth=0.8, labelsize=9, titlesize=10)
    rc("legend", fontsize=8, frameon=false)
    matplotlib.rcParams["axes.spines.top"] = false
    matplotlib.rcParams["axes.spines.right"] = false
end

save!(fig, path) = (fig.savefig(path; dpi=150, bbox_inches="tight"); plt.close(fig); println("  ", path))

function common_bins(a, b; n=50, q=0.001)
    v = vcat(a, b)
    v = v[isfinite.(v)]
    lo, hi = quantile(v, q), quantile(v, 1 - q)
    lo == hi && (lo -= 0.5; hi += 0.5)
    return collect(range(lo, hi, length=n + 1))
end

function two_hist!(ax, a, b; wa=nothing, wb=nothing, la="experimental", lb="random", bins=nothing)
    bins = bins === nothing ? common_bins(a, b) : bins
    ax.hist(a; bins, weights=wa, density=true, alpha=0.55, color=C_DATA, label=la)
    ax.hist(b; bins, weights=wb, density=true, alpha=0.55, color=C_RAND, label=lb)
end

annot!(ax, txt) = ax.text(0.03, 0.97, txt; transform=ax.transAxes, va="top", fontsize=8,
    bbox=Dict("boxstyle" => "round", "facecolor" => "white", "alpha" => 0.8, "lw" => 0))

fmt_p(p) = p == 0 ? "p < 1e-300" : @sprintf("p = %.2g", p)

# p-values that underflow to 0 are drawn at this floor on log axes
const P_FLOOR = 1.0e-300
pfloor(p) = max.(p, P_FLOOR)
function note_floor!(ax, ps...)
    any(p -> any(==(0.0), p), ps) && ax.text(0.98, 0.02, "p = 0 drawn at 1e-300"; transform=ax.transAxes,
        ha="right", va="bottom", fontsize=7, color="0.4")
end

parse_list(s) = parse.(Int, split(s, ","))

function plot_file(path; models=nothing, moments=nothing, outdir=nothing)
    f = JLD2.load(path)
    control = f["control"]
    times, dvals, T = f["times"], f["dvals"], length(f["times"])
    label = "$(f["dataset"]) $(basename(dirname(path))), $control control"
    outdir = outdir === nothing ? joinpath(dirname(path), "rand_seq_figures_$(control)") : outdir
    mkpath(outdir)
    println("Figures for $path -> $outdir")

    counts, w_random = f["counts_data"], f["w_random"]
    idx_data, idx_random = f["idx_data"], f["idx_random"]
    ld, lr = idx_data[T], idx_random[T]
    wdata(t) = Float64.(counts[idx_data[t], t])
    wrand(t) = w_random[idx_random[t], t]

    # ---- summaries vs d ----------------------------------------------------------
    for (kind, key) in (("auc", "auc"), ("pvalue", "p"))
        fig, ax = subplots(figsize=(5.2, 3.6))
        for (name, k, c) in (("OU", "ou", "k"), ("static Gaussian", "static", "tab:green"),
                             ("oracle Gaussian (fit on held-out)", "oracle", "tab:gray"))
            y = f["$(key)_$(k)"]
            ax.plot(dvals, kind == "pvalue" ? pfloor(y) : y; marker="o", ms=3, color=c, label=name)
        end
        yp = f["$(key)_phmm"]
        ax.axhline(kind == "pvalue" ? pfloor(yp) : yp; color="tab:red", ls="--", label="pHMM")
        if kind == "auc"
            ax.axhline(0.5; color="0.6", lw=0.8, ls=":")
            ax.set_ylabel("AUC (experimental > random)")
        else
            ax.set_yscale("log")
            ax.set_ylabel("one-sided Mann-Whitney p-value")
            note_floor!(ax, f["p_ou"], f["p_static"], f["p_oracle"], f["p_phmm"])
        end
        ax.set_xlabel("d")
        ax.set_title("held-out round t = $(times[T])\n$label")
        ax.legend(loc="best")
        save!(fig, joinpath(outdir, "summary_$(kind).png"))
    end

    fig, ax = subplots(figsize=(5.2, 3.6))
    ax.plot(dvals, pfloor(f["p_ou"]); marker="o", ms=3, label="from round 0")
    for t in 1:T-1
        ax.plot(dvals, pfloor(f["p_traj"][:, t]); marker="o", ms=3, label="from round $(times[t])")
    end
    note_floor!(ax, f["p_ou"], f["p_traj"])
    ax.set_yscale("log"); ax.set_xlabel("d"); ax.set_ylabel("p-value")
    ax.set_title("trajectory reconstruction to round $(times[T])\n$label")
    ax.legend()
    save!(fig, joinpath(outdir, "trajectory_reconstruction_pvalue.png"))

    # ---- Hamming distance from the wild type, per round ------------------------------
    fig, axs = subplots(1, T; figsize=(3.2 * T, 2.8), squeeze=false)
    hd, hr = f["hamming_data"], f["hamming_random"]
    for t in 1:T
        hmax = max(maximum(hd[idx_data[t]]), maximum(hr[idx_random[t]]))
        two_hist!(axs[1, t], hd[idx_data[t]], hr[idx_random[t]]; wa=wdata(t), wb=wrand(t),
            bins=collect(-0.5:1:hmax+0.5))
        axs[1, t].set_title("t = $(times[t])"); axs[1, t].set_xlabel("Hamming distance from WT")
    end
    axs[1, 1].set_ylabel("pdf (count-weighted)"); axs[1, 1].legend()
    fig.suptitle(label; y=1.04)
    save!(fig, joinpath(outdir, "hamming_from_wt.png"))

    # ---- pHMM --------------------------------------------------------------------
    pd, pr = f["phmm_data"][ld], f["phmm_random"][lr]
    fig, ax = subplots(figsize=(4.6, 3.4))
    two_hist!(ax, pd, pr)
    ax.set_xlabel("pHMM log-likelihood per site"); ax.set_ylabel("pdf (unique variants)")
    ax.set_title("pHMM, held-out round $(times[T])")
    annot!(ax, "$(fmt_p(f["p_phmm"]))\nAUC = $(round(f["auc_phmm"], digits=3))")
    ax.legend(loc="center left")
    save!(fig, joinpath(outdir, "phmm_held_out.png"))

    ud, ur = f["n_unseen_data"][ld], f["n_unseen_random"][lr]
    fig, ax = subplots(figsize=(4.6, 3.4))
    two_hist!(ax, ud, ur; bins=collect(-0.5:1:max(maximum(ud), maximum(ur))+0.5))
    ax.set_xlabel("mutations to (site, aa) unseen in pHMM training")
    ax.set_ylabel("pdf (unique variants)")
    ax.set_title("held-out round $(times[T])")
    annot!(ax, @sprintf("≥1 unseen: experimental %.1f%%, random %.1f%%", 100 * mean(ud .> 0), 100 * mean(ur .> 0)))
    ax.legend(loc="center right")
    save!(fig, joinpath(outdir, "phmm_unseen_mutations.png"))

    # ---- PCA moments, data vs random -----------------------------------------------
    for d in (moments === nothing ? [maximum(dvals)] : moments)
        d = min(d, size(f["mean_data"], 1))
        fig, axs = subplots(3, T; figsize=(3.0 * T, 8.4), squeeze=false)
        iu = findall(triu(trues(d, d)))
        for t in 1:T
            md, mr = f["mean_data"][1:d, t], f["mean_random"][1:d, t]
            Cd, Cr = Float64.(f["cov_data"][1:d, 1:d, t]), Float64.(f["cov_random"][1:d, 1:d, t])
            for (row, (x, y, what)) in enumerate(((md, mr, "mean"), (diag(Cd), diag(Cr), "variance"),
                                                  (Cd[iu], Cr[iu], "covariance entries")))
                ax = axs[row, t]
                ax.scatter(x, y; s=4, alpha=0.5, lw=0, rasterized=true)
                lo, hi = extrema(vcat(x, y))
                ax.plot([lo, hi], [lo, hi]; ls="--", color="0.5", lw=0.8)
                ax.set_xlabel("experimental PC $what"); ax.set_ylabel("random PC $what")
                txt = "ρ = $(round(cor(x, y), digits=3))"
                row == 1 && (txt *= "\n‖Δμ‖ = $(round(norm(x - y), sigdigits=3))")
                row == 3 && (txt *= "\nrel. dist = $(round(norm(Cd - Cr) / norm(Cd), sigdigits=3))")
                annot!(ax, txt)
                row == 1 && ax.set_title("t = $(times[t])")
            end
        end
        fig.suptitle("PCA moments, d = $d, $label"; y=1.01)
        fig.tight_layout()
        save!(fig, joinpath(outdir, "moments_d_$(d).png"))
    end

    # ---- per model -------------------------------------------------------------------
    for (i, d) in enumerate(dvals)
        models === nothing || d in models || continue
        mdir = joinpath(outdir, "d_$d")
        mkpath(mdir)
        tag = @sprintf("d = %d, γ = %.3g, %s", d, f["gammas"][i], label)

        # OU log-likelihood of the variants of each round
        fig, axs = subplots(1, T; figsize=(3.2 * T, 2.8), squeeze=false)
        for t in 1:T
            two_hist!(axs[1, t], f["ou_ll_data"][i][t], f["ou_ll_random"][i][t]; wa=wdata(t), wb=wrand(t))
            axs[1, t].set_title("round $(times[t])"); axs[1, t].set_xlabel("OU log-likelihood per dim")
        end
        axs[1, 1].set_ylabel("pdf (count-weighted)"); axs[1, 1].legend()
        fig.suptitle(tag; y=1.04)
        save!(fig, joinpath(mdir, "ou_log_likelihood_rounds.png"))

        # trajectory reconstruction (unweighted, unique variants, as before)
        fig, axs = subplots(1, T; figsize=(3.4 * T, 3.0), squeeze=false)
        two_hist!(axs[1, 1], f["ou_ll_data"][i][T], f["ou_ll_random"][i][T])
        axs[1, 1].set_title("round 0 → $(times[T])")
        annot!(axs[1, 1], "$(fmt_p(f["p_ou"][i]))\nAUC = $(round(f["auc_ou"][i], digits=3))")
        axs[1, 1].set_xlabel("OU log-likelihood per dim")
        for t in 1:T-1
            ax = axs[1, t+1]
            two_hist!(ax, f["ou_traj_data"][i][t], f["ou_traj_random"][i][t])
            ax.set_title("round $(times[t]) → $(times[T])")
            ax.set_xlabel("max over round-$(times[t]) ancestors")
            annot!(ax, "$(fmt_p(f["p_traj"][i, t]))\nAUC = $(round(f["auc_traj"][i, t], digits=3))")
        end
        axs[1, 1].set_ylabel("pdf (unique variants)"); axs[1, T].legend(loc="center left")
        fig.suptitle(tag; y=1.04)
        save!(fig, joinpath(mdir, "trajectory_reconstruction.png"))

        # the four scores on the held-out round
        fig, axs = subplots(1, 4; figsize=(13.5, 3.0))
        for (ax, (name, a, b, p, auc)) in zip(axs, (
                ("OU", f["ou_ll_data"][i][T], f["ou_ll_random"][i][T], f["p_ou"][i], f["auc_ou"][i]),
                ("static Gaussian (training rounds)", f["static_ll_data"][i], f["static_ll_random"][i], f["p_static"][i], f["auc_static"][i]),
                ("oracle Gaussian (held-out round)", f["oracle_ll_data"][i], f["oracle_ll_random"][i], f["p_oracle"][i], f["auc_oracle"][i]),
                ("pHMM", pd, pr, f["p_phmm"], f["auc_phmm"])))
            two_hist!(ax, a, b)
            ax.set_title(name); ax.set_xlabel(name == "pHMM" ? "log-likelihood per site" : "log-likelihood per dim")
            annot!(ax, "$(fmt_p(p))\nAUC = $(round(auc, digits=3))")
        end
        axs[1].set_ylabel("pdf (unique variants)"); axs[4].legend(loc="center left")
        fig.suptitle("held-out round $(times[T]), $tag"; y=1.04)
        save!(fig, joinpath(mdir, "held_out_scores.png"))

        # per-sequence OU vs pHMM, colored by unseen mutations
        fig, axs = subplots(1, 2; figsize=(9.5, 3.8), sharex=true, sharey=true)
        vmax = max(1, quantile(vcat(ud, ur), 0.99))
        for (ax, (name, x, y, u)) in zip(axs, (("experimental", pd, f["ou_ll_data"][i][T], ud),
                                               ("random", pr, f["ou_ll_random"][i][T], ur)))
            sc = ax.scatter(x, y; c=u, s=3, lw=0, cmap="viridis", vmin=0, vmax=vmax, rasterized=true)
            ax.set_title(name); ax.set_xlabel("pHMM log-likelihood per site")
            name == "random" && fig.colorbar(sc; ax=ax, label="unseen mutations")
        end
        axs[1].set_ylabel("OU log-likelihood per dim")
        fig.suptitle("held-out round $(times[T]), $tag"; y=1.03)
        save!(fig, joinpath(mdir, "ou_vs_phmm.png"))

        # scores vs Hamming distance (median per distance)
        hdl, hrl = hd[ld], hr[lr]
        fig, axs = subplots(1, 2; figsize=(9.5, 3.4))
        for (ax, (name, a, b)) in zip(axs, (("OU log-likelihood per dim", f["ou_ll_data"][i][T], f["ou_ll_random"][i][T]),
                                            ("pHMM log-likelihood per site", pd, pr)))
            for (h, v, c, l) in ((hdl, a, C_DATA, "experimental"), (hrl, b, C_RAND, "random"))
                hs = sort(unique(h))
                med = [median(v[h .== x]) for x in hs]
                n = [count(==(x), h) for x in hs]
                keep = n .>= 5
                ax.scatter(h, v; s=2, alpha=0.08, color=c, lw=0, rasterized=true)
                ax.plot(hs[keep], med[keep]; color=c, lw=1.6, label="$l (median)")
            end
            ax.set_xlabel("Hamming distance from WT"); ax.set_ylabel(name)
        end
        axs[1].legend()
        fig.suptitle("held-out round $(times[T]), $tag"; y=1.03)
        save!(fig, joinpath(mdir, "score_vs_hamming.png"))

        # PCA visibility of the mutations
        fig, ax = subplots(figsize=(4.6, 3.4))
        a, b = f["insub_frac_data"][i], f["insub_frac_random"][i]
        two_hist!(ax, a[isfinite.(a)], b[isfinite.(b)])
        ax.set_xlabel("fraction of ‖x − x_WT‖² in the top-$d PCs")
        ax.set_ylabel("pdf (unique variants)")
        ax.set_title("held-out round $(times[T]), d = $d")
        ax.legend()
        save!(fig, joinpath(mdir, "pca_visibility.png"))
    end
end

function main(args)
    files = String[]; models = nothing; moments = nothing; outdir = nothing
    k = 1
    while k <= length(args)
        a = args[k]
        if a == "--models"; models = parse_list(args[k+1]); k += 2
        elseif a == "--moments"; moments = parse_list(args[k+1]); k += 2
        elseif a == "--outdir"; outdir = args[k+1]; k += 2
        else push!(files, a); k += 1
        end
    end
    isempty(files) && error("Usage: julia rand_seq_analysis_plots.jl <file.jld2> ... [--models d1,d2] [--moments d1,d2] [--outdir DIR]")
    length(files) > 1 && outdir !== nothing && error("--outdir works with a single file")
    set_style()
    for f in files
        plot_file(f; models, moments, outdir)
    end
end

main(ARGS)
