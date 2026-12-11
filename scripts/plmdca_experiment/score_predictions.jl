# §6 of the plmDCA experiment: score a ranked coupling list against the structural contact map.
#
#   julia --project=. scripts/plmdca_experiment/score_predictions.jl <protein> <scores.tsv> [label]
#
# Uses the repo's existing evaluator (DiffusionEvolution.compute_true_positives); no second
# implementation. Conventions fixed by the user (2026-12-04):
#   * contacts are the existing precomputed maps, binarized with > 0. No PDB is involved.
#     The PSE1 map is stored upper-triangular and is symmetrized as the existing code does.
#   * |i-j| >= 5 is enforced HERE, uniformly, for every method. plmDCA score lists are
#     already filtered by compute_ranking(min_separation=5), so for those this is a no-op;
#     the OU score TSVs from compute_scores are NOT filtered, so this is what makes the
#     budgets comparable across methods.
#   * budgets: top-L/2 and top-L. top-L_var/2 is omitted: L_var is saturated (185-186 of 186
#     for DHFR, 266 of 266 for PSE1), so it is not a distinct budget. See the §3 report.
#   * long-range means |i-j| > 50, counted within top-L.

using DelimitedFiles, JLD2, NPZ, Printf
using DiffusionEvolution

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const MIN_SEP = 5
const LONG_RANGE = 50

function load_contacts(protein::AbstractString)
    if protein == "dhfr"
        C = npzread(joinpath(REPO, "data", "dhfr", "contact_map.npy"))
        return [C[i, j] > 0 ? 1 : 0 for i in axes(C, 1), j in axes(C, 2)]
    elseif protein == "pse1"
        C = JLD2.load(joinpath(REPO, "data", "pse1", "contact_map.jld2"))["contacts"]
        C != C' && (C = C + C')
        return [C[i, j] > 0 ? 1 : 0 for i in axes(C, 1), j in axes(C, 2)]
    else
        error("unknown protein $protein")
    end
end

"""Read an `i \\t j \\t score` ranking, keep |i-j| >= MIN_SEP, preserve the existing order."""
function load_ranking(path::AbstractString)
    rows = readdlm(path, '\t')
    rank = Tuple{Int,Int,Float64}[]
    for r in axes(rows, 1)
        i, j = round(Int, rows[r, 1]), round(Int, rows[r, 2])
        abs(i - j) >= MIN_SEP || continue
        push!(rank, (i, j, Float64(rows[r, 3])))
    end
    return rank
end

"""Precision and TP count at each budget, plus the long-range count within top-L."""
function score_ranking(rank, contacts, L; label = "")
    ppv = compute_true_positives(rank, contacts, x -> x > 0.0)
    budgets = [("top-L/2", L ÷ 2), ("top-L", L)]
    out = NamedTuple[]
    for (name, b) in budgets
        b = min(b, length(ppv))
        push!(out, (budget = name, k = b, precision = ppv[b], tp = round(Int, ppv[b] * b)))
    end
    nlong = count(r -> abs(r[1] - r[2]) > LONG_RANGE, rank[1:min(L, length(rank))])
    nlong_tp = count(r -> abs(r[1] - r[2]) > LONG_RANGE && contacts[r[1], r[2]] > 0,
                     rank[1:min(L, length(rank))])
    return (; label, n_ranked = length(rank), rows = out, nlong, nlong_tp, ppv)
end

function main()
    length(ARGS) >= 2 || error("usage: score_predictions.jl <protein> <scores.tsv> [label]")
    protein, path = ARGS[1], ARGS[2]
    label = length(ARGS) >= 3 ? ARGS[3] : basename(path)

    contacts = load_contacts(protein)
    L = size(contacts, 1)
    rank = load_ranking(path)
    res = score_ranking(rank, contacts, L; label = label)

    @printf("\n%s\n", label)
    @printf("  L = %d, ranked pairs after |i-j| >= %d: %d\n", L, MIN_SEP, res.n_ranked)
    @printf("  contacts in map (upper triangle, |i-j| >= %d): %d\n", MIN_SEP,
            count(((i, j),) -> j - i >= MIN_SEP && contacts[i, j] > 0,
                  [(i, j) for i in 1:L for j in i+1:L]))
    for r in res.rows
        @printf("  %-8s k=%4d   precision = %.4f   TP = %d\n", r.budget, r.k, r.precision, r.tp)
    end
    @printf("  long-range (|i-j| > %d) within top-L: %d predicted, %d correct\n",
            LONG_RANGE, res.nlong, res.nlong_tp)
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && main()
