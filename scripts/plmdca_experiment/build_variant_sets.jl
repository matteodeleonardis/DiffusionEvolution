# §2 of the plmDCA experiment: build per-round unique variant sets.
#
# The sets must be EXACTLY the sequences the OU model is trained on (user's call,
# 2026-12-04). Rather than reimplement the OU filters and risk drifting from them, this
# script calls the OU loader itself, DiffusionEvolution.read_fasta(round_files, wt_file),
# and writes out what it returns. Whatever that function keeps or discards is what plmDCA
# gets, by construction.
#
# What the OU loader does (src/data.jl):
#   1. discards sequences whose length != WT length
#   2. discards sequences containing a symbol outside BioSeqInt.alphabet_aa(),
#      which is "ACDEFGHIKLMNPQRSTVWY-" -- note the gap IS a valid symbol there
#   3. deduplicates, returning unique variants plus a per-round count matrix
#
# Consequence worth recording in the methods text: the PSE1 round files contain a few
# hundred reads that are C-terminally truncated and padded with '-' out to length 266
# (365 in r10, 484 in r20; the gaps occupy only 18 and 23 distinct columns, almost all
# at the very end). Because they are padded they pass filter 1, and because '-' is in
# alphabet_aa() they pass filter 2. They are therefore part of the OU training set and,
# per the decision above, part of the plmDCA input too. DHFR has no gapped reads at all.
# This is why q = 21 for PSE1 and q = 20 for DHFR.
#
# Outputs (deterministic: variants sorted by descending count, ties lexicographic):
#   data/plmDCA_experiment/{protein}_round{t}_unique.fasta
#   data/plmDCA_experiment/{protein}_round{t}_counts.tsv
#   data/plmDCA_experiment/filter_report.tsv

using Printf
using BioSeqInt
using DiffusionEvolution

const REPO = normpath(joinpath(@__DIR__, "..", ".."))
const OUTDIR = joinpath(REPO, "data", "plmDCA_experiment")
const ALPHABET = BioSeqInt.alphabet_aa()   # "ACDEFGHIKLMNPQRSTVWY-", gap = state 21

"""Count raw records in a round file (FASTA or one-sequence-per-line), for the filter report."""
function count_raw(path)
    n = 0
    open(path) do io
        first = readline(io)
        seek(io, 0)
        if startswith(first, ">")
            for line in eachline(io)
                startswith(line, ">") && (n += 1)
            end
        else
            for line in eachline(io)
                isempty(strip(line)) || (n += 1)
            end
        end
    end
    return n
end

int2seq(col) = String([ALPHABET[s] for s in col])

function build(protein, round_label, round_paths::Vector{String}, wt_path; drop_gapped = false)
    # the OU loader: identical filtering and deduplication to the OU training input.
    # Passing several files at once reproduces exactly what the OU model receives: the
    # union of the rounds, deduplicated ACROSS rounds, with one count column per round.
    Z, counts, wt_int = DiffusionEvolution.read_fasta(round_paths, wt_path)
    L, M = size(Z)
    @assert size(counts) == (M, length(round_paths))

    seqs = [int2seq(view(Z, :, m)) for m in 1:M]
    cnt = vec(sum(counts, dims = 2))   # total reads per variant over the merged rounds

    # Gap removal (user's call, 2026-12-04), applied to PSE1 only, where a few hundred
    # padded truncations give the OU-matched set a 21st state. Dropping them leaves q = 20
    # for both proteins, so the Frobenius norm runs over the same 20 states everywhere and
    # PlmDCA's own 1:q-1 default no longer differs from the rule used here. The OU model is
    # NOT retrained; this affects the plmDCA input only.
    n_dropped_gapped = 0
    if drop_gapped
        keep = [m for m in 1:M if !occursin('-', seqs[m])]
        n_dropped_gapped = M - length(keep)
        Z = Z[:, keep]
        seqs = seqs[keep]
        cnt = cnt[keep]
        M = length(keep)
    end
    wt = int2seq(wt_int)
    @assert length(wt) == L

    order = sortperm(collect(1:M), by = m -> (-cnt[m], seqs[m]))

    n_raw = sum(count_raw, round_paths)
    n_kept = sum(cnt)
    n_gapped = count(s -> occursin('-', s), seqs)
    n_ge2 = count(>=(2), cnt)

    tag = "$(protein)_round$(round_label)"
    fasta_path = joinpath(OUTDIR, "$(tag)_unique.fasta")
    counts_path = joinpath(OUTDIR, "$(tag)_counts.tsv")

    open(fasta_path, "w") do io
        for (k, m) in enumerate(order)
            println(io, ">$(tag)_v$(k)|count=$(cnt[m])")
            println(io, seqs[m])
        end
    end

    open(counts_path, "w") do io
        println(io, "variant_id\tcount\thamming_to_wt")
        for (k, m) in enumerate(order)
            h = count(i -> seqs[m][i] != wt[i], 1:L)
            println(io, "$(tag)_v$(k)\t$(cnt[m])\t$(h)")
        end
    end

    return (; protein, round = round_label,
            file = join([relpath(p, REPO) for p in round_paths], ","), L,
            n_raw, n_removed = n_raw - n_kept, n_kept, n_unique = M,
            n_ge2, n_gapped, n_dropped_gapped, q = Int(maximum(Z)))
end

function main()
    mkpath(OUTDIR)
    wt_dhfr = joinpath(REPO, "data", "dhfr", "mDHFR.fasta")
    wt_pse1 = joinpath(REPO, "data", "pse1", "PSE1.fas")

    dhfr_rounds = [joinpath(REPO, "data", "dhfr", f) for f in
        ("Round1_Q15_C10_aa.aln", "Round2_Q15_C10_aa.aln", "Round3_Q15_C10_aa.aln",
         "Round4_Q15_C10_aa.aln", "Round5_Q15_C10_aa.aln", "Gen15_aa.aln")]
    pse1_rounds = [joinpath(REPO, "data", "pse1", f) for f in ("Rnd10.fas", "Rnd20_init.fas")]

    # "merged" is the headline set (user's call, 2026-12-04): every experimental round of a
    # campaign pooled and deduplicated across rounds, which is what the OU model is given.
    # The per-round sets are kept for the round-resolved control (Fantini: is the deepest
    # generation the best one?).
    # drop_gapped is on for PSE1 only (DHFR has no gapped reads at all), so q = 20 everywhere
    jobs = [
        ("dhfr", "merged", dhfr_rounds,    wt_dhfr, false),
        ("pse1", "merged", pse1_rounds,    wt_pse1, true),
        ("dhfr", "1",  [dhfr_rounds[1]], wt_dhfr, false),
        ("dhfr", "2",  [dhfr_rounds[2]], wt_dhfr, false),
        ("dhfr", "3",  [dhfr_rounds[3]], wt_dhfr, false),
        ("dhfr", "4",  [dhfr_rounds[4]], wt_dhfr, false),
        ("dhfr", "5",  [dhfr_rounds[5]], wt_dhfr, false),
        ("dhfr", "15", [dhfr_rounds[6]], wt_dhfr, false),
        ("pse1", "10", [pse1_rounds[1]], wt_pse1, true),
        ("pse1", "20", [pse1_rounds[2]], wt_pse1, true),
    ]

    rows = [build(j[1], j[2], j[3], j[4]; drop_gapped = j[5]) for j in jobs]

    report = joinpath(OUTDIR, "filter_report.tsv")
    open(report, "w") do io
        println(io, "protein\tround\tsource_file\tL\tn_raw\tn_removed\tn_kept\tn_unique\tn_unique_count_ge2\tn_unique_with_gap\tn_dropped_gapped\tq")
        for r in rows
            println(io, join((r.protein, r.round, r.file, r.L, r.n_raw, r.n_removed,
                              r.n_kept, r.n_unique, r.n_ge2, r.n_gapped,
                              r.n_dropped_gapped, r.q), "\t"))
        end
    end

    @printf("\n%-6s %-7s %8s %9s %8s %9s %10s %8s %9s %3s\n",
            "prot", "rnd", "raw", "removed", "kept", "unique", "uniq>=2", "gapped", "gap_drop", "q")
    for r in rows
        @printf("%-6s %-7s %8d %9d %8d %9d %10d %8d %9d %3d\n", r.protein, r.round, r.n_raw,
                r.n_removed, r.n_kept, r.n_unique, r.n_ge2, r.n_gapped, r.n_dropped_gapped, r.q)
    end
    println("\nWrote $(length(rows) * 2 + 1) files to $(OUTDIR)")
end

main()
