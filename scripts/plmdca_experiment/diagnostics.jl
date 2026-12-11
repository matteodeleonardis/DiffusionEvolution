# §3 of the plmDCA experiment: diagnostics before inference.
#
# Per protein/round, on the §2 unique-variant sets:
#   * Hamming-from-WT distribution, with the Poisson MLE mean k (= sample mean)
#     and the variance/mean ratio as a Poisson-ness check.
#   * mean pairwise Hamming on a seeded random subsample of ~5,000 variants.
#   * L_var: number of sites carrying any non-WT residue, at count thresholds 1 and 2.
#   * per-column Shannon entropy (natural log), over the q=21 alphabet.
#   * M_eff over theta in {0, 0.02, 0.05, 0.10, 0.15, 0.20}, theta = dissimilarity.
#
# M_eff by sampling
# -----------------
# DCAUtils.compute_weights is O(M^2 L); the deep rounds have ~88k unique variants, so the
# exact computation is run only when M <= MEFF_EXACT_MAX and estimated by sampling otherwise.
# Same convention as DCAUtils: two sequences are neighbours when their Hamming distance is
# strictly below floor(theta * L), n_m counts m itself, and M_eff = sum_m 1/n_m.
# Estimator: draw S reference variants; compare each against R others drawn uniformly;
# phat_m = (# within threshold)/R, nhat_m = 1 + (M-1)*phat_m, M_eff ~= M * mean_m(1/nhat_m).
# Cost is O(S*R*L) per theta instead of O(M^2*L). The estimator is also run on the rounds
# small enough to do exactly, and both numbers are reported so the error is visible.
#
# Seed is fixed and recorded in the output table (working rule §9).
# Artifacts go to results/plmDCA_experiment/, with the git commit hash in the filename.

using Printf, Random, Statistics, DelimitedFiles
using PlmDCA
using PyPlot

# DCAUtils is an indirect dependency (via PlmDCA), so reach its functions through
# PlmDCA rather than adding a direct dep to Project.toml.
const read_fasta_alignment = PlmDCA.read_fasta_alignment
const compute_weights = PlmDCA.compute_weights

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const DATADIR = joinpath(REPO, "data", "plmDCA_experiment")
const OUTDIR = joinpath(REPO, "results", "plmDCA_experiment")
const THETAS = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20]
const SEED = 20261204
const SUBSAMPLE = 5000          # variants used for the pairwise-Hamming distribution
const MEFF_EXACT_MAX = 25_000   # above this, M_eff is estimated by sampling
const MEFF_S = 4_000            # reference variants per theta
const MEFF_R = 20_000           # comparison variants per reference
const Q = 21

githash() = strip(read(`git -C $REPO rev-parse --short HEAD`, String))

"""Sequences and per-variant counts from a §2 unique-variant FASTA."""
function read_unique_fasta(path)
    seqs = String[]
    counts = Int[]
    cur = IOBuffer()
    started = false
    for line in eachline(path)
        if startswith(line, ">")
            started && push!(seqs, String(take!(cur)))
            started = true
            m = match(r"count=(\d+)", line)
            push!(counts, m === nothing ? 1 : parse(Int, m.captures[1]))
        else
            print(cur, strip(line))
        end
    end
    started && push!(seqs, String(take!(cur)))
    return seqs, counts
end

read_wt(path) = uppercase(strip(join(Iterators.filter(l -> !startswith(l, ">"), eachline(path)))))

function mean_pairwise_hamming(Z::Matrix{Int8}, rng, n)
    L, M = size(Z)
    idx = M <= n ? collect(1:M) : randperm(rng, M)[1:n]
    S = Z[:, idx]
    m = length(idx)
    total = 0
    npairs = 0
    @inbounds for a in 1:m-1, b in a+1:m
        d = 0
        for i in 1:L
            d += S[i, a] != S[i, b]
        end
        total += d
        npairs += 1
    end
    return total / npairs, m
end

"""
Sampling estimate of M_eff at dissimilarity `theta`, following the DCAUtils convention
(neighbour iff Hamming distance < floor(theta*L); n counts the sequence itself).
Returns (Meff_hat, stderr_hat).
"""
function meff_sampled(Z::Matrix{Int8}, theta::Real, rng; S = MEFF_S, R = MEFF_R)
    L, M = size(Z)
    theta == 0 && return Float64(M), 0.0
    thresh = floor(Int, theta * L)
    thresh == 0 && return Float64(M), 0.0

    S = min(S, M)
    R = min(R, M - 1)
    refs = randperm(rng, M)[1:S]
    inv_n = Vector{Float64}(undef, S)

    @inbounds for (a, m) in enumerate(refs)
        hits = 0
        for _ in 1:R
            j = rand(rng, 1:M)
            j == m && continue
            d = 0
            for i in 1:L
                d += Z[i, m] != Z[i, j]
                d >= thresh && break
            end
            d < thresh && (hits += 1)
        end
        phat = hits / R
        inv_n[a] = 1.0 / (1.0 + (M - 1) * phat)
    end

    mu = mean(inv_n)
    return M * mu, M * std(inv_n) / sqrt(S)
end

function column_entropy(Z::Matrix{Int8})
    L, M = size(Z)
    H = zeros(L)
    cnt = zeros(Int, Q)
    @inbounds for i in 1:L
        fill!(cnt, 0)
        for m in 1:M
            cnt[Z[i, m]] += 1
        end
        h = 0.0
        for c in cnt
            if c > 0
                p = c / M
                h -= p * log(p)
            end
        end
        H[i] = h
    end
    return H
end

function analyse(protein, round_label, wt, hash)
    tag = "$(protein)_round$(round_label)"
    fasta = joinpath(DATADIR, "$(tag)_unique.fasta")
    seqs, counts = read_unique_fasta(fasta)
    L = length(wt)
    M = length(seqs)

    # Hamming from WT, per unique variant
    hwt = [count(i -> s[i] != wt[i], 1:L) for s in seqs]
    k_mle = mean(hwt)
    vmr = var(hwt) / k_mle

    # L_var at count thresholds 1 and 2
    varied1 = falses(L)
    varied2 = falses(L)
    for (s, c) in zip(seqs, counts), i in 1:L
        if s[i] != wt[i]
            varied1[i] = true
            c >= 2 && (varied2[i] = true)
        end
    end
    Lvar1, Lvar2 = sum(varied1), sum(varied2)

    # numeric alignment, same encoding as the OU pipeline (A=1 … Y=20, gap=21)
    Z = read_fasta_alignment(fasta, 1.0)
    @assert size(Z) == (L, M) "unexpected alignment shape for $tag: $(size(Z)) vs ($L, $M)"

    H = column_entropy(Z)

    rng = MersenneTwister(SEED)
    mean_pw, n_sub = mean_pairwise_hamming(Z, rng, SUBSAMPLE)

    exact_ok = M <= MEFF_EXACT_MAX
    meffs = Float64[]          # reported value: exact where affordable, else sampled
    meffs_sampled = Float64[]  # sampled value, always computed, for the error check
    meff_err = Float64[]
    for th in THETAS
        ms, se = meff_sampled(Z, th, MersenneTwister(SEED + round(Int, 1000 * th)))
        push!(meffs_sampled, ms)
        push!(meff_err, se)
        if exact_ok
            _, me = compute_weights(Z, Q, th)
            push!(meffs, me)
        else
            push!(meffs, ms)
        end
    end

    # Hamming-from-WT histogram
    fig = figure(figsize = (5, 3.5))
    ax = gca()
    ax.hist(hwt, bins = max(10, maximum(hwt) - minimum(hwt) + 1), color = "steelblue")
    ax.axvline(k_mle, color = "red", linestyle = "dashed", label = @sprintf("mean k = %.2f", k_mle))
    ax.set_xlabel("Hamming distance from WT")
    ax.set_ylabel("unique variants")
    ax.set_title("$(uppercase(protein)) round $(round_label)")
    ax.legend()
    fig.savefig(joinpath(OUTDIR, "$(tag)_hamming_wt_$(hash).svg"), format = "svg", bbox_inches = "tight")
    close(fig)

    # per-column entropy
    fig2 = figure(figsize = (7, 3))
    ax2 = gca()
    ax2.plot(1:L, H, linewidth = 0.8, color = "darkgreen")
    ax2.set_xlabel("alignment column")
    ax2.set_ylabel("Shannon entropy (nats)")
    ax2.set_title("$(uppercase(protein)) round $(round_label)")
    fig2.savefig(joinpath(OUTDIR, "$(tag)_column_entropy_$(hash).svg"), format = "svg", bbox_inches = "tight")
    close(fig2)

    writedlm(joinpath(OUTDIR, "$(tag)_column_entropy_$(hash).tsv"),
             hcat(1:L, H, Int.(varied1), Int.(varied2)))

    return (; protein, round = round_label, L, M,
            total_reads = sum(counts), k_mle, vmr, mean_pw,
            div_frac = mean_pw / L, n_sub, Lvar1, Lvar2,
            mean_entropy = mean(H), max_entropy = maximum(H),
            meffs, meffs_sampled, meff_err, exact_ok)
end

function main()
    mkpath(OUTDIR)
    PyPlot.matplotlib.rcParams["svg.fonttype"] = "none"
    hash = githash()
    println("git commit: $hash   seed: $SEED   subsample: $SUBSAMPLE")

    wt_dhfr = read_wt(joinpath(REPO, "data", "dhfr", "mDHFR.fasta"))
    wt_pse1 = read_wt(joinpath(REPO, "data", "pse1", "PSE1.fas"))

    jobs = [("dhfr", r, wt_dhfr) for r in ["1", "2", "3", "4", "5", "15"]]
    append!(jobs, [("pse1", r, wt_pse1) for r in ["10", "20"]])

    rows = [analyse(p, r, wt, hash) for (p, r, wt) in jobs]

    out = joinpath(OUTDIR, "diagnostics_$(hash).tsv")
    open(out, "w") do io
        println(io, "protein\tround\tL\tM_unique\ttotal_reads\tk_poisson_mle\tvar_over_mean\t" *
                    "mean_pairwise_hamming\tpairwise_div_frac\tn_subsample\tL_var_c1\tL_var_c2\t" *
                    "mean_col_entropy\tmax_col_entropy\t" * join(["Meff_theta_$(t)" for t in THETAS], "\t") *
                    "\t" * join(["Meff_sampled_theta_$(t)" for t in THETAS], "\t") *
                    "\tMeff_method\tseed")
        for r in rows
            println(io, join((r.protein, r.round, r.L, r.M, r.total_reads,
                              round(r.k_mle, digits = 3), round(r.vmr, digits = 3),
                              round(r.mean_pw, digits = 2), round(r.div_frac, digits = 4), r.n_sub,
                              r.Lvar1, r.Lvar2,
                              round(r.mean_entropy, digits = 4), round(r.max_entropy, digits = 4),
                              [round(m, digits = 1) for m in r.meffs]...,
                              [round(m, digits = 1) for m in r.meffs_sampled]...,
                              r.exact_ok ? "exact" : "sampled", SEED), "\t"))
        end
    end

    @printf("\n%-5s %-4s %8s %8s %7s %7s %9s %7s %7s %7s\n",
            "prot", "rnd", "M_uniq", "k_mle", "var/m", "pw_H", "pw_div", "Lvar1", "Lvar2", "meanS")
    for r in rows
        @printf("%-5s %-4s %8d %8.2f %7.2f %7.1f %8.3f%% %7d %7d %7.3f\n",
                r.protein, r.round, r.M, r.k_mle, r.vmr, r.mean_pw, 100 * r.div_frac,
                r.Lvar1, r.Lvar2, r.mean_entropy)
    end

    @printf("\n%-5s %-4s %-8s %s\n", "prot", "rnd", "method",
            join([@sprintf("%11s", "Meff(θ=$t)") for t in THETAS]))
    for r in rows
        @printf("%-5s %-4s %-8s %s\n", r.protein, r.round, r.exact_ok ? "exact" : "sampled",
                join([@sprintf("%11.1f", m) for m in r.meffs]))
    end

    println("\nSampling estimator vs exact (rounds where exact was affordable):")
    @printf("%-5s %-4s %s\n", "prot", "rnd", join([@sprintf("%11s", "θ=$t") for t in THETAS]))
    for r in rows
        r.exact_ok || continue
        rel = [e == 0 ? 0.0 : 100 * (s - e) / e for (s, e) in zip(r.meffs_sampled, r.meffs)]
        @printf("%-5s %-4s %s\n", r.protein, r.round,
                join([@sprintf("%10.2f%%", x) for x in rel]))
    end
    println("\nWrote $out")
end

main()
