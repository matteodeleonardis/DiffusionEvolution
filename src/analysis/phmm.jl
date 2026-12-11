# Profile HMM baseline.
#
# The directed-evolution experiments analysed here do not model insertions or
# deletions, so every read has the same length as the wild-type and carries no
# gaps.  A profile HMM then has a single possible state path for every
# sequence, M_1 -> M_2 -> ... -> M_L through the match states: the insert and
# delete states are never visited.  Two consequences follow.
#
#   1. The transition term prod_i t(M_i, M_{i+1}) is the same for every
#      sequence, so it contributes an additive constant to every log-score and
#      cannot discriminate between sequences.  Only the emissions matter.
#   2. Because the path is known and fixed there is no hidden variable left to
#      marginalise, so training needs no Baum-Welch step: the maximum-likelihood
#      emission probabilities are just the per-column symbol frequencies.
#
# The profile HMM therefore reduces exactly to an independent-site profile
# model (a PSSM), and that is what is implemented below.  The only quantities a
# dedicated tool such as HMMER would add on top are its Dirichlet-mixture
# priors and its sequence weighting; here the regularisation is an explicit
# flat pseudocount and the fit is unweighted (see `fit_phmm`).
#
# That reduction is an *assumption about the data*, not something the fit can
# discover for itself: this code never estimates transition probabilities, so
# it cannot compare them.  `check_phmm_assumptions` therefore tests the
# assumption directly on the raw reads, before any filtering, and
# `run_phmm_analysis` always calls it and records the result.  Two distinct
# things can go wrong.
#
#   * A read whose length differs from the wild-type needs an insert or a
#     delete state: its path is not the all-match path at all, and the profile
#     model cannot represent it.  `read_fasta` silently discards such reads, so
#     without this check a violation would never surface.
#   * A read of the right length that contains a gap character needs a delete
#     state.  `BioSeqInt.alphabet_aa()` contains "-", so such a read survives
#     `read_fasta` and its gaps are fitted as emissions of the 21st symbol.
#     That is *not* what a profile HMM does with a deletion, so this rate is
#     reported too.
#
# Gap-bearing reads are kept by default rather than dropped, because the OU
# model one-hot encodes over the same 21 symbols: keeping them means the two
# models are scored on byte-identical input, which is what makes the
# comparison fair.  `fit_phmm(...; drop_gapped=true)` is available as a
# sensitivity check.

"""
    ProfileHMM

Independent-site profile model, equivalent to a profile HMM fitted on
fixed-length, gap-free sequences (see the note at the top of this file).

Fields:
  * `logf`  : `L x q` matrix of log emission probabilities.
  * `f`     : `L x q` matrix of emission probabilities.
  * `L`     : sequence length.
  * `q`     : alphabet size.
  * `nseq`  : number of (unique) sequences the model was fitted on.
  * `pseudocount` : flat pseudocount added to every (column, symbol) count.
  * `train_files` : the round files used for fitting, recorded for provenance.
"""
struct ProfileHMM
    logf::Matrix{Float64}
    f::Matrix{Float64}
    L::Int
    q::Int
    nseq::Int
    pseudocount::Float64
    train_files::Vector{String}
end


const PHMM_GAP_CHARS = ('-', '.', '~')

"""
    check_phmm_assumptions(round_files, file_wt; tol=1.0e-3, verbose=true)

Test, on the **raw** reads and before any filtering, the assumption that makes
a profile HMM collapse to an independent-site profile: that every read follows
the all-match path `M_1 -> ... -> M_L`.

For each file it reports

  * `frac_wrong_length` — reads whose length differs from the wild-type. These
    require an insert or a delete state and cannot be represented by the
    profile model at all. `read_fasta` discards them silently, so this is the
    number that actually matters for the validity of the reduction.
  * `frac_gapped` / `frac_gap_residues` — reads of the correct length that
    carry a gap character, and the overall gap rate per residue. These require
    delete states. They survive `read_fasta` and are fitted as emissions of
    the 21st symbol rather than routed through delete states.
  * `max_col_gap_freq` — the worst single column's gap frequency, since a
    localised deletion hotspot matters more than a low average suggests.
  * `frac_invalid` — reads carrying symbols outside `alphabet_aa()`, also
    silently discarded by `read_fasta`.

Emits a warning when `frac_wrong_length` or `frac_gap_residues` exceeds `tol`.
Returns a vector of per-file NamedTuples.
"""
function check_phmm_assumptions(round_files, file_wt; tol=1.0e-3, verbose=true)

    wt_seq = uppercase(read_sequences(file_wt)[1][2])
    L = length(wt_seq)
    alphabet = BioSeqInt.alphabet_aa()

    reports = NamedTuple[]

    verbose && println("\n--- Profile HMM assumption check (raw reads, wild-type length L=$L) ---")

    for path in round_files
        seqs = map(x -> uppercase(x[2]), read_sequences(path))
        n = length(seqs)
        if n == 0
            @warn "No sequences read from $path; skipping assumption check for this file."
            continue
        end

        n_wrong = count(s -> length(s) != L, seqs)
        n_invalid = count(s -> any(c -> !occursin(c, alphabet), s), seqs)

        right_length = filter(s -> length(s) == L, seqs)
        n_gapped = count(s -> any(c -> c in PHMM_GAP_CHARS, s), right_length)
        n_gap_res = sum(s -> count(c -> c in PHMM_GAP_CHARS, s), right_length; init=0)
        n_res = L * length(right_length)

        col_gap = zeros(Float64, L)
        for s in right_length
            for (pos, c) in enumerate(s)
                if c in PHMM_GAP_CHARS
                    col_gap[pos] += 1.0
                end
            end
        end
        if !isempty(right_length)
            col_gap ./= length(right_length)
        end
        max_col, max_col_pos = isempty(right_length) ? (0.0, 0) : findmax(col_gap)

        rep = (
            file = basename(path),
            n_reads = n,
            n_wrong_length = n_wrong,
            frac_wrong_length = n_wrong / n,
            n_invalid = n_invalid,
            frac_invalid = n_invalid / n,
            n_gapped = n_gapped,
            frac_gapped = isempty(right_length) ? 0.0 : n_gapped / length(right_length),
            n_gap_residues = n_gap_res,
            frac_gap_residues = n_res == 0 ? 0.0 : n_gap_res / n_res,
            max_col_gap_freq = max_col,
            max_col_gap_position = max_col_pos,
        )
        push!(reports, rep)

        if verbose
            println("  $(rep.file): $(rep.n_reads) reads")
            println("    length != L (needs insert/delete state) : $(rep.n_wrong_length) ($(round(100*rep.frac_wrong_length, sigdigits=3))%)")
            println("    invalid symbols (dropped by read_fasta) : $(rep.n_invalid) ($(round(100*rep.frac_invalid, sigdigits=3))%)")
            println("    gapped reads (needs delete state)       : $(rep.n_gapped) ($(round(100*rep.frac_gapped, sigdigits=3))%)")
            println("    gap residues                            : $(rep.n_gap_residues) ($(round(100*rep.frac_gap_residues, sigdigits=3))%)")
            println("    worst column gap frequency              : $(round(100*rep.max_col_gap_freq, sigdigits=3))% at column $(rep.max_col_gap_position)")
        end

        if rep.frac_wrong_length > tol
            @warn """Profile HMM assumption violated in $(rep.file): $(round(100*rep.frac_wrong_length, sigdigits=3))% of reads \
            differ in length from the wild-type and so require insert/delete states. read_fasta discards these silently, \
            so the profile model is being fitted on a biased subset and is no longer equivalent to a profile HMM. \
            Report this fraction or fit a real pHMM (e.g. hmmbuild) instead."""
        end
        if rep.frac_gap_residues > tol
            @warn """Non-negligible deletion rate in $(rep.file): $(round(100*rep.frac_gap_residues, sigdigits=3))% of residues \
            are gaps (worst column $(round(100*rep.max_col_gap_freq, sigdigits=3))% at position $(rep.max_col_gap_position)). \
            These are fitted as a 21st emission symbol, not routed through delete states."""
        end
    end

    verbose && println("--- end of assumption check ---\n")

    return reports
end


"""
    fit_phmm(train_rounds, file_wt; pseudocount=1.0, q=21, include_wt=true, drop_gapped=false)

Fit the profile model on `train_rounds` only.  The caller is responsible for
leaving the held-out round (round 15 for DHFR, round 20 for PSE1) out of
`train_rounds`.

The fit is **unweighted**: `read_fasta` pools the training rounds and returns
the set of unique variants, and each unique variant contributes exactly one
count per column, regardless of how many reads it had.  This removes the
amplification bias of the read counts at the cost of discarding the abundance
information.  `include_wt` adds the wild-type sequence once, standing in for
round 0 of the experiment (it is a no-op whenever the wild-type already appears
in one of the training rounds).

`drop_gapped=true` excludes variants carrying a gap symbol from the fit. The
default is `false`, which keeps them and fits their gaps as emissions of the
21st symbol: that is not what a profile HMM does with a deletion, but it is
exactly what the OU model sees through its own one-hot encoding, so keeping
them makes the two models agree on their input. Use `drop_gapped=true` as a
sensitivity check once `check_phmm_assumptions` has reported the gap rate.
"""
function fit_phmm(train_rounds::Vector{String}, file_wt; pseudocount=1.0, q=21, include_wt=true,
    drop_gapped=false)

    @assert pseudocount > 0.0 "pseudocount must be strictly positive to keep every log-emission finite."

    Z, _, wt = read_fasta(collect(train_rounds), file_wt)
    L = size(Z, 1)
    gap_symbol = aa2int("-")[1]

    keep = trues(size(Z, 2))
    if drop_gapped
        for s in axes(Z, 2)
            keep[s] = !any(view(Z, :, s) .== gap_symbol)
        end
        println("drop_gapped=true: discarding $(count(.!keep)) of $(size(Z,2)) unique training variants that carry a gap.")
    end

    counts = zeros(Float64, L, q)
    for s in axes(Z, 2)
        keep[s] || continue
        for pos in 1:L
            counts[pos, Z[pos, s]] += 1.0
        end
    end
    nseq = count(keep)

    if include_wt && !isnothing(wt)
        @assert length(wt) == L "Wild-type length ($(length(wt))) does not match the round sequences ($L)."
        for pos in 1:L
            counts[pos, wt[pos]] += 1.0
        end
        nseq += 1
    end

    f = (counts .+ pseudocount) ./ (sum(counts, dims=2) .+ q * pseudocount)

    println("Fitted profile HMM (independent-site profile): L=$L, q=$q, unique training sequences=$nseq, pseudocount=$pseudocount")

    return ProfileHMM(log.(f), f, L, q, nseq, pseudocount, collect(train_rounds))
end


"""
    score_phmm(model, Z; per_site=true)

Log-likelihood of each column of `Z` (an `L x M` matrix of integer-encoded
sequences) under `model`.  With `per_site=true` the score is divided by `L`,
mirroring the OU log-likelihoods, which are reported per latent dimension.
Since the downstream test is rank-based, this normalisation changes the
histogram scale but not the p-value.
"""
function score_phmm(model::ProfileHMM, Z::AbstractMatrix{<:Integer}; per_site=true)

    @assert size(Z, 1) == model.L "Sequence length ($(size(Z,1))) does not match the fitted model ($(model.L))."

    scores = zeros(Float64, size(Z, 2))
    for s in axes(Z, 2)
        acc = 0.0
        for pos in 1:model.L
            acc += model.logf[pos, Z[pos, s]]
        end
        scores[s] = acc
    end

    return per_site ? scores ./ model.L : scores
end


"""
    phmm_output_dir()

`results/pHMM`, created if missing.
"""
function phmm_output_dir()
    dir = normpath(joinpath(@__DIR__, "..", "..", "results", "pHMM"))
    mkpath(dir)
    return dir
end


"""
    phmm_trajectory_reconstruction(model, Z_data, counts_data, Z_random, w_random, rand_seq, label; last_round_label)

Profile-model counterpart of the *trajectory reconstruction* comparison in
`rand_seq_analysis_dhfr` / `rand_seq_analysis_pse1`.

The OU model scores the held-out last round with
`log_likelihood_variants(..., length(times), ...)` and compares the
experimental sequences against the random control with a one-sided
Mann-Whitney U test.  Here the same comparison is made with the profile score,
which is a plain static log-likelihood: the model was fitted on the earlier
rounds only, so the last round is genuinely held out.

The backward and forward ancestor-reconstruction comparisons are deliberately
*not* reproduced.  They are built on `transition_probability`, which scores a
parent -> child transition; the profile model is time-independent and has no
transition term, so `max` over candidate ancestors would select the same
globally highest-scoring ancestor for every child and the quantity would carry
no information.

Writes a `.txt` of the raw scores and a `.txt` with the p-value into `results/pHMM`
(no figure: the histogram can be rebuilt from the scores), and returns the p-value.
"""
function phmm_trajectory_reconstruction(model::ProfileHMM, Z_data, counts_data, Z_random, w_random,
    rand_seq, label; last_round_label)

    outdir = phmm_output_dir()
    tag = "$(label)_phmm_trajectory_reconstruction"

    last_data_idx = vec(counts_data[:, end]) .> 0
    last_random_idx = vec(w_random[:, end]) .> 0.0

    scores_data = score_phmm(model, Z_data[:, last_data_idx])
    scores_random = score_phmm(model, Z_random[:, last_random_idx])

    println("Scoring held-out round $(last_round_label) with the profile HMM: "
        * "$(length(scores_data)) experimental and $(length(scores_random)) random ($(String(rand_seq))) sequences.")

    test = MannWhitneyUTest(scores_data, scores_random)
    p_value = pvalue(test; tail=:right)

    output_scores = joinpath(outdir, "$(tag)_likelihood_$(String(rand_seq)).txt")
    atomic_open(output_scores) do io
        println(io, "# source phmm_log_likelihood_per_site")
        for v in scores_data
            println(io, "experimental $v")
        end
        for v in scores_random
            println(io, "random $v")
        end
    end
    println("Saved values at $output_scores")

    output_pvalue = joinpath(outdir, "$(tag)_pvalue_$(String(rand_seq)).txt")
    atomic_open(output_pvalue) do io
        println(io, "# held_out_round n_experimental n_random pvalue")
        println(io, "$(last_round_label) $(length(scores_data)) $(length(scores_random)) $p_value")
    end
    println("Saved values at $output_pvalue")

    return p_value
end


"""
    run_phmm_analysis(file_wt, file_rounds, Z_data, counts_data, Z_random, w_random, times, rand_seq, label; pseudocount=1.0, drop_gapped=false, tol=1.0e-3)

Check the profile-HMM assumption on the raw reads, fit the profile model on
every round but the last one in `file_rounds`, save both to `results/pHMM`,
and run the trajectory-reconstruction comparison on the held-out last round.

The assumption check covers every round, the held-out one included: a
deletion-rich final round would not bias the fit but would still mean the
model is scoring sequences it cannot properly represent.
"""
function run_phmm_analysis(file_wt, file_rounds, Z_data, counts_data, Z_random, w_random, times, rand_seq, label;
    pseudocount=1.0, drop_gapped=false, tol=1.0e-3)

    @assert length(file_rounds) == length(times) "# of round files and # of times must match."
    @assert length(file_rounds) >= 2 "Need at least one training round and one held-out round."

    train_rounds = collect(file_rounds[1:end-1])
    held_out_round = times[end]

    reports = check_phmm_assumptions(file_rounds, file_wt; tol=tol)

    report_path = joinpath(phmm_output_dir(), "$(label)_phmm_assumptions.txt")
    atomic_open(report_path) do io
        println(io, "# Profile HMM assumption check on the raw reads, before any filtering.")
        println(io, "# A profile HMM reduces to an independent-site profile only if every read")
        println(io, "# follows the all-match path. frac_wrong_length counts reads needing an")
        println(io, "# insert/delete state (silently dropped by read_fasta); frac_gapped and")
        println(io, "# frac_gap_residues count deletions inside right-length reads (kept, and")
        println(io, "# fitted as a 21st emission symbol rather than routed through delete states).")
        println(io, "# tolerance = $tol")
        println(io, "file n_reads n_wrong_length frac_wrong_length n_invalid frac_invalid n_gapped frac_gapped n_gap_residues frac_gap_residues max_col_gap_freq max_col_gap_position")
        for r in reports
            println(io, "$(r.file) $(r.n_reads) $(r.n_wrong_length) $(r.frac_wrong_length) $(r.n_invalid) "
                * "$(r.frac_invalid) $(r.n_gapped) $(r.frac_gapped) $(r.n_gap_residues) $(r.frac_gap_residues) "
                * "$(r.max_col_gap_freq) $(r.max_col_gap_position)")
        end
    end
    println("Saved assumption check at $report_path")

    println("Fitting profile HMM for $label on rounds $(times[1:end-1]) (plus the wild-type as round 0); "
        * "round $(held_out_round) is held out.")

    model = fit_phmm(train_rounds, file_wt; pseudocount=pseudocount, drop_gapped=drop_gapped)

    model_path = joinpath(phmm_output_dir(), "$(label)_phmm.jld2")
    atomic_write(model_path) do tmp_path
        JLD2.jldsave(tmp_path;
            f=model.f, logf=model.logf, L=model.L, q=model.q, nseq=model.nseq,
            pseudocount=model.pseudocount, train_files=model.train_files,
            train_times=collect(times[1:end-1]), held_out_time=held_out_round,
            drop_gapped=drop_gapped,
            assumption_files=[r.file for r in reports],
            assumption_frac_wrong_length=[r.frac_wrong_length for r in reports],
            assumption_frac_gap_residues=[r.frac_gap_residues for r in reports])
    end
    println("Saved profile HMM at $model_path")

    p_value = phmm_trajectory_reconstruction(model, Z_data, counts_data, Z_random, w_random,
        rand_seq, label; last_round_label=held_out_round)

    return model, p_value
end
