import Pkg
Pkg.activate(@__DIR__)

using FastaIO, BioSeqInt

function count_sequences(fasta_files, wt)
    wt_seq = readfasta(wt)[1][2]
    L = length(wt_seq)
    aa = Set(BioSeqInt.alphabet_aa())
    cnt = Dict{String, Int}()
    for fasta_file in fasta_files
        freads =open(fasta_file, "r") 
        is_fasta = startswith(readline(freads), ">")
        close(freads)
        if is_fasta
            for f in readfasta(fasta_file)
                seq = f[2]
                if length(seq) != L
                    continue
                end
                if !all(x -> x in aa, seq)
                    continue
                end
                if haskey(cnt, seq)
                    cnt[seq] += 1
                else
                    push!(cnt, seq => 1)
                end
            end
        else
            freads = open(fasta_file, "r")
            for f in eachline(freads)
                if startswith(f, ">")
                    continue
                end
                seq = strip(f)
                if length(seq) != L
                    continue
                end
                if !all(x -> x in aa, seq)
                    continue
                end
                if haskey(cnt, seq)
                    cnt[seq] += 1
                else
                    push!(cnt, seq => 1)
                end
            end
        end
    end
    return cnt
end

using Statistics
using DataFrames
using Random

# --------------------------------------------------
# Hamming distance
# --------------------------------------------------
function hamming_distance(a::AbstractString, b::AbstractString)
    @assert length(a) == length(b) "Sequences must have the same length"
    d = 0
    @inbounds for (ca, cb) in zip(a, b)
        d += (ca != cb)
    end
    return d
end

# --------------------------------------------------
# Expand dictionary into parallel arrays
# --------------------------------------------------
function dict_to_arrays(seq_counts::AbstractDict{String,<:Integer})
    seqs = collect(keys(seq_counts))
    counts = [seq_counts[s] for s in seqs]
    return seqs, counts
end

# --------------------------------------------------
# Weighted mean/std for distance from WT
# counts are multiplicities
# --------------------------------------------------
function weighted_mean_std(values::Vector{<:Real}, weights::Vector{<:Integer})
    @assert length(values) == length(weights)
    total_w = sum(weights)
    @assert total_w > 0

    μ = sum(v * w for (v, w) in zip(values, weights)) / total_w

    if total_w == 1
        return μ, 0.0
    end

    ss = sum(w * (v - μ)^2 for (v, w) in zip(values, weights))
    σ = sqrt(ss / (total_w - 1))
    return μ, σ
end

function distance_from_reference_stats(seq_counts::AbstractDict{String,<:Integer}, wt::String)
    seqs, counts = dict_to_arrays(seq_counts)
    dists = [hamming_distance(seq, wt) for seq in seqs]
    return weighted_mean_std(dists, counts)
end

# --------------------------------------------------
# Build cumulative weights for weighted sampling
# --------------------------------------------------
function cumulative_weights(weights::Vector{<:Integer})
    cw = Vector{Int}(undef, length(weights))
    s = 0
    @inbounds for i in eachindex(weights)
        s += weights[i]
        cw[i] = s
    end
    return cw
end

# sample one index proportional to weights
function sample_weighted_index(cumw::Vector{<:Integer}, rng::AbstractRNG)
    x = rand(rng, 1:cumw[end])
    return searchsortedfirst(cumw, x)
end

# --------------------------------------------------
# Monte Carlo within-sample pairwise distances
# Excludes identical sequence comparisons
# Also excludes drawing the same physical observation twice
# by sampling second draw from remaining counts
# --------------------------------------------------
function within_sample_pairwise_stats_mc(
    seq_counts::AbstractDict{String,<:Integer};
    nsamples::Int = 10_000,
    rng::AbstractRNG = Random.default_rng(),
    max_tries_factor::Int = 20,
)
    seqs, counts = dict_to_arrays(seq_counts)
    total = sum(counts)
    @assert total >= 2 "Need at least 2 total sequences"

    cumw = cumulative_weights(counts)
    dists = Float64[]

    # If all observed sequences are identical, no valid pairs exist after exclusion
    if length(seqs) == 1
        error("No valid within-sample pairs exist after excluding identical-sequence comparisons.")
    end

    max_tries = nsamples * max_tries_factor
    tries = 0

    while length(dists) < nsamples && tries < max_tries
        tries += 1

        # first draw
        i = sample_weighted_index(cumw, rng)

        # second draw without replacement at the observation level
        # temporarily reduce count[i] by 1
        if total - 1 == 0
            break
        end

        # sample second index from adjusted weights
        x = rand(rng, 1:(total - 1))
        acc = 0
        j = 0
        @inbounds for k in eachindex(counts)
            wk = counts[k] - (k == i ? 1 : 0)
            acc += wk
            if x <= acc
                j = k
                break
            end
        end

        # exclude identical sequence comparisons
        if seqs[i] == seqs[j]
            continue
        end

        push!(dists, hamming_distance(seqs[i], seqs[j]))
    end

    if isempty(dists)
        error("No valid within-sample pairs were found after excluding identical-sequence comparisons.")
    end

    return mean(dists), (length(dists) > 1 ? std(dists) : 0.0), length(dists)
end

# --------------------------------------------------
# Monte Carlo between-sample pairwise distances
# Excludes identical sequence comparisons
# --------------------------------------------------
function between_sample_pairwise_stats_mc(
    seq_counts_a::AbstractDict{String,<:Integer},
    seq_counts_b::AbstractDict{String,<:Integer};
    nsamples::Int = 10_000,
    rng::AbstractRNG = Random.default_rng(),
    max_tries_factor::Int = 20,
)
    seqs_a, counts_a = dict_to_arrays(seq_counts_a)
    seqs_b, counts_b = dict_to_arrays(seq_counts_b)

    @assert sum(counts_a) > 0 "First dataset is empty"
    @assert sum(counts_b) > 0 "Second dataset is empty"

    cumw_a = cumulative_weights(counts_a)
    cumw_b = cumulative_weights(counts_b)

    dists = Float64[]
    max_tries = nsamples * max_tries_factor
    tries = 0

    while length(dists) < nsamples && tries < max_tries
        tries += 1

        i = sample_weighted_index(cumw_a, rng)
        j = sample_weighted_index(cumw_b, rng)

        # exclude identical sequence comparisons
        if seqs_a[i] == seqs_b[j]
            continue
        end

        push!(dists, hamming_distance(seqs_a[i], seqs_b[j]))
    end

    if isempty(dists)
        error("No valid between-sample pairs were found after excluding identical-sequence comparisons.")
    end

    return mean(dists), (length(dists) > 1 ? std(dists) : 0.0), length(dists)
end

# --------------------------------------------------
# Main summary table
# --------------------------------------------------
function sequence_summary_table(
    natural::AbstractDict{String,<:Integer},
    experimental::AbstractDict{String,<:Integer},
    wt::String;
    nsamples_within::Int = 10_000,
    nsamples_between::Int = 10_000,
    rng::AbstractRNG = MersenneTwister(1),
)
    nat_total = sum(values(natural))
    exp_total = sum(values(experimental))

    nat_unique = length(natural)
    exp_unique = length(experimental)

    nat_ref_mean, nat_ref_sd = distance_from_reference_stats(natural, wt)
    exp_ref_mean, exp_ref_sd = distance_from_reference_stats(experimental, wt)

    nat_in_mean, nat_in_sd, nat_in_n =
        within_sample_pairwise_stats_mc(natural; nsamples=nsamples_within, rng=rng)

    exp_in_mean, exp_in_sd, exp_in_n =
        within_sample_pairwise_stats_mc(experimental; nsamples=nsamples_within, rng=rng)

    out_mean, out_sd, out_n =
        between_sample_pairwise_stats_mc(natural, experimental; nsamples=nsamples_between, rng=rng)

    return DataFrame(
        Metric = [
            "Total sequences",
            "Unique sequences",
            "Distance from WT (mean ± sd)",
            "In-sample pairwise distance excl. identical seqs (mean ± sd)",
            "Out-sample pairwise distance excl. identical seqs (mean ± sd)",
            "Accepted MC samples (within/between)"
        ],
        Natural = [
            nat_total,
            nat_unique,
            "$(round(nat_ref_mean, digits=4)) ± $(round(nat_ref_sd, digits=4))",
            "$(round(nat_in_mean, digits=4)) ± $(round(nat_in_sd, digits=4))",
            "$(round(out_mean, digits=4)) ± $(round(out_sd, digits=4))",
            "$(nat_in_n) / $(out_n)"
        ],
        Experimental = [
            exp_total,
            exp_unique,
            "$(round(exp_ref_mean, digits=4)) ± $(round(exp_ref_sd, digits=4))",
            "$(round(exp_in_mean, digits=4)) ± $(round(exp_in_sd, digits=4))",
            "$(round(out_mean, digits=4)) ± $(round(out_sd, digits=4))",
            "$(exp_in_n) / $(out_n)"
        ]
    )
end


fasta_file_natural = "/home/matteo/Projects/DiffusionEvolution/data/dhfr/mDHFR_clean.fasta"
fasta_file_expeirment = [
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Round1_Q15_C10_aa.aln",
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Round2_Q15_C10_aa.aln",
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Round3_Q15_C10_aa.aln",
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Round4_Q15_C10_aa.aln",
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Round5_Q15_C10_aa.aln",
    "/home/matteo/Projects/DiffusionEvolution/data/dhfr/Gen15_aa.aln"
]
fasta_wt = "/home/matteo/Projects/DiffusionEvolution/data/dhfr/mDHFR.fasta"
wt_seq = readfasta(fasta_wt)[1][2]

df = sequence_summary_table(
    count_sequences([fasta_file_natural], fasta_wt),
    count_sequences(fasta_file_expeirment, fasta_wt),
    wt_seq;
    nsamples_within = 1000,
    nsamples_between = 1000,
    rng = MersenneTwister(42),
)

println(df)