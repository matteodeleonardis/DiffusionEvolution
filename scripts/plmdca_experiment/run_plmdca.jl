# §4 of the plmDCA experiment: fit plmDCA to one round of evolved sequences.
#
#   julia --project=. -t auto scripts/plmdca_experiment/run_plmdca.jl <protein> <round> [tag]
#
# All arguments to plmdca are explicit. theta=0.0 for the headline runs (user's call:
# theta=0 for every round, so M_eff = M and rounds stay comparable).
#
# What the PlmDCA.jl source says about the conventions (§4.1, §4.2), verified in
# PlmDCA v1.0.4 at ~/.julia/packages/PlmDCA/V28iv:
#
#  * lambda is NOT scaled by M_eff. read_fasta does `rmul!(W, 1.0/Meff)`, so the weights
#    sum to 1 and the pseudolikelihood in pl_site_grad! is the WEIGHT-NORMALIZED (mean)
#    per-sequence log-pseudolikelihood. The L2 term l2norm_asym adds lambdaJ*sum(J^2)
#    (gradient 2*lambdaJ*J) and 2*lambdaH*sum(h^2) (gradient 4*lambdaH*h) on top of that
#    mean. So the regularization strength is relative to the average sequence, not the
#    total, and does not weaken as the alignment deepens. Note the field penalty carries
#    a factor 2 relative to the coupling penalty for the same nominal lambda.
#
#  * res.score IS zero-sum gauge -> Frobenius -> APC. compute_score symmetrizes the two
#    asymmetric estimates of J_ij, applies the zero-sum gauge explicitly, then compute_APC
#    takes norm(J[1:q-1, 1:q-1, i, j]) and correct_APC applies the average-product
#    correction; compute_ranking then drops |i-j| < min_separation.
#
#  * The Frobenius norm in compute_APC excludes the LAST state, index q, where
#    q = maximum(Z) is inferred from the data. Since the input now matches the OU training
#    set, q = 21 for PSE1 (its rounds contain padded truncations, so a gap state exists)
#    but q = 20 for DHFR (no gapped reads at all). PlmDCA's "drop state q" rule is thus
#    correct for PSE1, where state 21 is the gap, and wrong for DHFR, where it would drop
#    Y, a real amino acid.
#
#    UPDATE, 2026-12-04: gapped sequences are now dropped from the PSE1 sets, so q = 20 for
#    both proteins and there is no gap state to exclude anywhere. nstates = min(q, 20) = 20,
#    i.e. the Frobenius norm runs over the FULL 20x20 block and nothing is dropped. PlmDCA's
#    own 1:q-1 is now 1:19 for both proteins and therefore drops Y in both; the persisted
#    `score_plmdca_default` is kept only to measure how much that library default costs, it
#    is not a cross-check of the headline score.
#
#    The rule applied here (user's call, 2026-12-04 — never drop an amino acid): the
#    Frobenius norm runs over the 20 amino-acid states, states 1:20, always. The gap is
#    excluded where it exists and nothing is excluded where it does not. Equivalent to
#    PlmDCA's default for PSE1; differs from it for DHFR. The score is recomputed through
#    the same path the OU scores use: PottsGauge zero-sum gauge -> Frobenius -> corr_APC
#    -> compute_ranking. PlmDCA's own score is persisted as `score_plmdca_default` so the
#    difference stays measurable.
#
#  * res.Jtensor is Jplm, the symmetrized but NON-gauged tensor ("for the energy I do not
#    want to gauge"). The gauged tensor is internal to compute_score and is not returned,
#    so what is persisted here is the ungauged one plus the final score/FN.

using Printf, JLD2, LinearAlgebra
using PlmDCA, PottsGauge
using DiffusionEvolution   # compute_norm, corr_APC — same gauge/APC path as the OU scores

"""
Frobenius norm per pair over the 20 amino-acid states only.
PlmDCA's compute_APC uses 1:q-1, which drops the gap when q=21 but drops Y when q=20.
"""
function frob_norm_aa_states(J::Array{Float64,4}, L::Int, nstates::Int)
    FN = zeros(L, L)
    for i in 1:L-1, j in i+1:L
        FN[i, j] = norm(view(J, 1:nstates, 1:nstates, i, j), 2)
        FN[j, i] = FN[i, j]
    end
    return FN
end

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const DATADIR = joinpath(REPO, "data", "plmDCA_experiment")
const OUTDIR = joinpath(REPO, "results", "plmDCA_experiment")

# headline settings, all explicit
const LAMBDA_J = 0.01
const LAMBDA_H = 0.01
const THETA = 0.0
const REMOVE_DUPS = true
const MIN_SEPARATION = 5
const EPSCONV = 1.0e-5
const MAXIT = 1000
const MAX_GAP_FRACTION = 1.0   # keep every sequence; the default 0.9 would silently drop some

githash() = strip(read(`git -C $REPO rev-parse --short HEAD`, String))

function main()
    length(ARGS) >= 2 || error("usage: run_plmdca.jl <protein> <round> [tag]")
    protein, round_label = ARGS[1], ARGS[2]
    tag = length(ARGS) >= 3 ? ARGS[3] : "headline"

    mkpath(OUTDIR)
    hash = githash()
    fasta = joinpath(DATADIR, "$(protein)_round$(round_label)_unique.fasta")
    isfile(fasta) || error("missing $fasta")

    stem = "$(protein)_round$(round_label)_plmdca_$(tag)_$(hash)"
    @printf("round   : %s round %s\n", protein, round_label)
    @printf("input   : %s\n", fasta)
    @printf("threads : %d\n", Threads.nthreads())
    @printf("settings: lambdaJ=%g lambdaH=%g theta=%g remove_dups=%s min_separation=%d epsconv=%g maxit=%d max_gap_fraction=%g\n",
            LAMBDA_J, LAMBDA_H, THETA, REMOVE_DUPS, MIN_SEPARATION, EPSCONV, MAXIT, MAX_GAP_FRACTION)

    elapsed = @elapsed res = plmdca(fasta;
        lambdaJ = LAMBDA_J,
        lambdaH = LAMBDA_H,
        theta = THETA,
        remove_dups = REMOVE_DUPS,
        min_separation = MIN_SEPARATION,
        epsconv = EPSCONV,
        maxit = MAXIT,
        max_gap_fraction = MAX_GAP_FRACTION,
        verbose = false)

    q, L = size(res.htensor)
    @printf("\ndone in %.1f s   q=%d  L=%d\n", elapsed, q, L)

    # headline score: the 20 amino-acid states, zero-sum gauge, Frobenius, APC, |i-j| >= min_sep
    nstates = min(q, 20)
    @printf("Frobenius over states 1:%d (q=%d, so the gap is %s)\n",
            nstates, q, q == 21 ? "excluded" : "absent from the data")
    FN = compute_norm(res.Jtensor, res.htensor, ZeroSumGauge(),
                      J -> frob_norm_aa_states(J, L, nstates))
    FN_apc = corr_APC(FN)
    score = PlmDCA.compute_ranking(FN_apc, MIN_SEPARATION)

    # how much the state choice actually matters, at top-L
    topL_all = Set((min(i, j), max(i, j)) for (i, j, _) in score[1:min(L, length(score))])
    topL_def = Set((min(i, j), max(i, j)) for (i, j, _) in res.score[1:min(L, length(res.score))])
    @printf("top-L overlap, states 1:%d vs PlmDCA default (1:%d): %d of %d pairs\n",
            nstates, q - 1, length(intersect(topL_all, topL_def)), length(topL_all))

    jld = joinpath(OUTDIR, "$(stem).jld2")
    jldsave(jld;
        Jtensor = res.Jtensor,      # ungauged (Jplm), see header note
        htensor = res.htensor,
        pslike = res.pslike,
        score = score,                       # headline: all q states
        score_plmdca_default = res.score,    # PlmDCA's own: states 1:q-1
        FN = FN, FN_apc = FN_apc,
        q = q, nstates = nstates, L = L,
        protein = protein, round = round_label, tag = tag, githash = hash,
        settings = (lambdaJ = LAMBDA_J, lambdaH = LAMBDA_H, theta = THETA,
                    remove_dups = REMOVE_DUPS, min_separation = MIN_SEPARATION,
                    epsconv = EPSCONV, maxit = MAXIT, max_gap_fraction = MAX_GAP_FRACTION),
        elapsed_seconds = elapsed)

    tsv = joinpath(OUTDIR, "$(stem).scores.tsv")
    open(tsv, "w") do io
        for (i, j, v) in score
            println(io, i, "\t", j, "\t", v)
        end
    end
    open(joinpath(OUTDIR, "$(stem).scores_plmdca_default.tsv"), "w") do io
        for (i, j, v) in res.score
            println(io, i, "\t", j, "\t", v)
        end
    end

    @printf("wrote %s (%.0f MB)\n", jld, filesize(jld) / 1e6)
    @printf("wrote %s\n", tsv)
end

main()
