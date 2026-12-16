# --------------------------------------------------------------------------
# Caching of the random-sequence controls.
#
# The controls (:uniform, :profile, :site_mut, :pc_weighted_d<d>, :pc_profile_d<d>)
# are drawn from the RNG at
# the start of every analysis run, so two runs of the same command would
# otherwise compare the OU model against two different control sets and give
# slightly different p-values.  The sequences are therefore written to
# data/random_samples/<dataset>/ the first time they are generated and reloaded
# verbatim on every later run.
#
# Caching the sequences themselves, rather than only a seed, is deliberate:
# it survives changes to Julia's RNG stream and lets the controls be shipped
# with the paper and inspected independently.  A seed is still set before
# generation so that the first run is reproducible too.
# --------------------------------------------------------------------------

"""
    random_samples_dir(dataset)

`data/random_samples/<dataset>`, created if missing.  Change the path here to
move every cached control at once.
"""
function random_samples_dir(dataset)
    dir = normpath(joinpath(@__DIR__, "..", "..", "data", "random_samples", String(dataset)))
    mkpath(dir)
    return dir
end


"""
    random_samples_paths(dataset, rand_seq, times)

One plain-text file per round, one sequence per line — the same format as the
DHFR `.aln` round files, so `read_sequences` reads them back directly.
"""
function random_samples_paths(dataset, rand_seq, times)
    dir = random_samples_dir(dataset)
    return [joinpath(dir, "$(dataset)_$(String(rand_seq))_round_$(t).txt") for t in times]
end


"""
    save_random_samples(rand_samples, dataset, rand_seq, times, file_rounds, n_samples, seed)

Write the generated controls plus a small metadata file recording how they
were produced.
"""
function save_random_samples(rand_samples, dataset, rand_seq, times, file_rounds, n_samples, seed; extra=String[])

    paths = random_samples_paths(dataset, rand_seq, times)
    for (i, path) in enumerate(paths)
        atomic_open(path) do io
            for s in rand_samples[i]
                println(io, s)
            end
        end
    end

    meta_path = joinpath(random_samples_dir(dataset), "$(dataset)_$(String(rand_seq))_metadata.txt")
    atomic_open(meta_path) do io
        println(io, "# Cached random-sequence control, reloaded verbatim by later analysis runs.")
        println(io, "dataset $dataset")
        println(io, "control $(String(rand_seq))")
        println(io, "n_samples_per_round $n_samples")
        println(io, "seed $seed")
        println(io, "generated $(Libc.strftime("%Y-%m-%d %H:%M:%S", time()))")
        println(io, "times $(join(times, " "))")
        for f in file_rounds
            println(io, "source_round $(basename(f))")
        end
        foreach(l -> println(io, l), extra)
    end

    println("Saved random samples for control $(String(rand_seq)) in $(random_samples_dir(dataset)) "
        * "($(length(paths)) rounds x $n_samples sequences)")

    return paths
end


"""
    load_random_samples(dataset, rand_seq, times, n_samples, L)

Read back a cached control, or return `nothing` if none of its files exist.

Cached controls are never overwritten implicitly: if only some of the round files
exist, or they do not match the requested shape (sequences per round, sequence
length), this throws an error instead of drawing a new set. Delete the files, or
pass `regenerate=true` to `get_random_samples`, to replace them on purpose.
"""
function load_random_samples(dataset, rand_seq, times, n_samples, L)

    paths = random_samples_paths(dataset, rand_seq, times)
    present = filter(isfile, paths)
    isempty(present) && return nothing
    if length(present) != length(paths)
        error("Cached control $(String(rand_seq)) is incomplete in $(random_samples_dir(dataset)): missing " *
            join(basename.(filter(!isfile, paths)), ", ") * ". Refusing to regenerate over existing files; " *
            "delete them or pass regenerate=true.")
    end

    rand_samples = Vector{Vector{String}}(undef, length(paths))
    for (i, path) in enumerate(paths)
        seqs = map(x -> uppercase(x[2]), read_sequences(path))
        if length(seqs) != n_samples
            error("Cached control $(basename(path)) holds $(length(seqs)) sequences but $n_samples were requested. " *
                "Refusing to regenerate over existing files; pass n_samples=$(length(seqs)), delete them, or pass regenerate=true.")
        end
        if any(s -> length(s) != L, seqs)
            error("Cached control $(basename(path)) holds sequences of the wrong length (expected $L). " *
                "Refusing to regenerate over existing files; delete them or pass regenerate=true.")
        end
        rand_samples[i] = seqs
    end

    return rand_samples
end


"""
    get_random_samples(file_rounds, file_wt, rand_seq, dataset, times; n_samples=10000, seed=1234, regenerate=false)

Return `(rand_samples, d_hamm_init_rand, d_hamm_init_data, weights_data)` for
the requested control. If `data/random_samples/<dataset>/` already holds the
control it is always reused (an incomplete or mismatched cache is an error, never
silently replaced); new samples are drawn only when no file of the control exists.

The data-side statistics (`d_hamm_init_data`, `weights_data`) are deterministic
functions of the round files and are always recomputed; only the random draws
are cached.  `d_hamm_init_rand` is recomputed from the sequences themselves, so
it is consistent whether they were generated or loaded.

Pass `regenerate=true` to deliberately overwrite an existing cache with a fresh draw.
"""
function get_random_samples(file_rounds, file_wt, rand_seq, dataset, times;
    n_samples=10000, seed=1234, regenerate=false, file_nat=nothing)

    wt_seq = uppercase(read_sequences(file_wt)[1][2])
    L = length(wt_seq)

    # Deterministic, always recomputed.
    extra_meta = String[]
    if rand_seq == :uniform
        stats, d_hamm_init_data, weights_data = compute_average_mut_rate(file_rounds, file_wt)
        generate = () -> produce_random_data(stats, file_wt; n_samples=n_samples)
    elseif rand_seq == :profile
        stats, d_hamm_init_data, weights_data = compute_profile_stats(file_rounds, file_wt)
        generate = () -> produce_random_profile_data(stats, file_wt; n_samples=n_samples)
    elseif rand_seq == :site_mut
        stats, d_hamm_init_data, weights_data = compute_site_mut_stats(file_rounds, file_wt)
        generate = () -> produce_site_mut_data(stats, file_wt; n_samples=n_samples)
    elseif !isnothing(pc_weighted_dim(rand_seq))
        isnothing(file_nat) && error("the $(rand_seq) control needs file_nat (the natural alignment of the PCA)")
        stats, d_hamm_init_data, weights_data = compute_pc_weighted_stats(file_rounds, file_wt, file_nat,
            pc_weighted_dim(rand_seq); seed=seed)
        generate = () -> produce_pc_weighted_data(stats, file_wt; n_samples=n_samples)
        extra_meta = ["round_$(t) alpha $(stats[i].alpha) data_insub_frac $(stats[i].target) control_insub_frac $(stats[i].reached) uniform_site_insub_frac $(stats[i].uniform)"
            for (i, t) in enumerate(times)]
    elseif !isnothing(pc_profile_dim(rand_seq))
        isnothing(file_nat) && error("the $(rand_seq) control needs file_nat (the natural alignment of the PCA)")
        stats, d_hamm_init_data, weights_data = compute_pc_profile_stats(file_rounds, file_wt, file_nat,
            pc_profile_dim(rand_seq); seed=seed)
        generate = () -> produce_pc_profile_data(stats, file_wt; n_samples=n_samples)
        extra_meta = ["round_$(t) alpha $(stats[i].alpha) data_insub_frac $(stats[i].target) control_insub_frac $(stats[i].reached) uniform_site_insub_frac $(stats[i].uniform)"
            for (i, t) in enumerate(times)]
    else
        error("Invalid type of random sequence generation: $(rand_seq). Options: :uniform, :profile, :site_mut, :pc_weighted_d<d>, :pc_profile_d<d>.")
    end

    cached = regenerate ? nothing : load_random_samples(dataset, rand_seq, times, n_samples, L)

    if isnothing(cached)
        Random.seed!(seed)
        rand_samples, _ = generate()
        save_random_samples(rand_samples, dataset, rand_seq, times, file_rounds, n_samples, seed;
            extra=extra_meta)
    else
        rand_samples = cached
        println("Reusing cached random samples for control $(String(rand_seq)) from $(random_samples_dir(dataset)). "
            * "Delete that folder or pass regenerate=true to draw a fresh set.")
    end

    wt_chars = collect(wt_seq)
    d_hamm_init_rand = [[sum(collect(s) .!= wt_chars) for s in round_samples] for round_samples in rand_samples]

    return rand_samples, d_hamm_init_rand, d_hamm_init_data, weights_data
end


function compute_average_mut_rate(input::Vector, init)

    Z, counts, wt = read_fasta(input, init)
    L = length(wt)
    dist_from_wt = [zeros(Int, size(Z, 2)) for _ in eachindex(input)]
    avg_mut_rate = zeros(length(input))
    for i in eachindex(input)
        for s in axes(Z, 2)
            dist_from_wt[i][s] = sum(Z[:,s] .!= wt)
        end
    end
    for i in eachindex(input)
        avg_mut_rate[i] = sum(counts[:,i] .* dist_from_wt[i] ./ L) / sum(counts[:,i])
    end

    return avg_mut_rate, dist_from_wt, counts
end

function produce_random_data(avg_mut_rate, init; n_samples=1000)

    init_seq = readfasta(init)[1][2]
    L = length(init_seq)

    rand_samples = [Vector{String}(undef, n_samples) for i in eachindex(avg_mut_rate)]
    dist_from_wt = [zeros(Int, n_samples) for i in eachindex(avg_mut_rate)]

    for i in eachindex(avg_mut_rate)
        println("Generating random samples $i/$(length(avg_mut_rate)))")
        mut_rate = avg_mut_rate[i]
        for s in 1:n_samples
            n_muts = rand(Binomial(L, mut_rate))
            mut_positions = randperm(L)[1:n_muts]
            rand_seq = collect(init_seq)
            for pos in mut_positions
                rand_seq[pos] = rand(collect(replace(alphabet_aa(), "-" => "", rand_seq[pos] => "")))
            end
            rand_samples[i][s] = String(rand_seq)
            dist_from_wt[i][s] = sum(collect(rand_seq) .!= collect(init_seq))
        end
    end

    return rand_samples, dist_from_wt
end

function compute_profile_stats(input::Vector, init)
    
    Z, counts, wt = read_fasta(input, init)
    L = length(wt)
    dist_from_wt = [zeros(Int, size(Z, 2)) for _ in eachindex(input)]
    fi = zeros(length(input), L, 21)
    for i in eachindex(input)
        for s in axes(Z, 2)
            dist_from_wt[i][s] = sum(Z[:,s] .!= wt)
            for pos in axes(Z, 1)
                aa = Z[pos, s]
                fi[i, pos, aa] += counts[s, i]
            end
        end
        
    end
    fi ./= sum(fi, dims=3)

    return fi, dist_from_wt, counts
end

function produce_random_profile_data(fi, init; n_samples=1000)

    init_seq = readfasta(init)[1][2]
    L = length(init_seq)

    rand_samples = [Vector{String}(undef, n_samples) for i in axes(fi, 1)]
    dist_from_wt = [zeros(Int, n_samples) for i in axes(fi,1)]

    for i in axes(fi, 1)
        println("Generating random samples $i/$(size(fi, 1))")
        for s in 1:n_samples
            seq = zeros(Int, L)
            for pos in 1:L
                seq[pos] = sample(1:21, Weights(fi[i, pos, :]))
            end
            rand_seq = String(int2aa.(seq))
            rand_samples[i][s] = rand_seq
            dist_from_wt[i][s] = sum(collect(rand_seq) .!= collect(init_seq))
        end
    end

    return rand_samples, dist_from_wt
end

function compute_site_mut_stats(input::Vector, init)
    
    Z, counts, wt = read_fasta(input, init)
    L = length(wt)
    dist_from_wt = [zeros(Int, size(Z, 2)) for _ in eachindex(input)]
    fmut = zeros(length(input), L)
    for i in eachindex(input)
        for s in axes(Z, 2)
            dist_from_wt[i][s] = sum(Z[:,s] .!= wt)
            for pos in axes(Z, 1)
                aa = Z[pos, s]
                if aa != wt[pos]
                    fmut[i, pos] += counts[s, i]
                end
            end
        end
        
    end
    fmut ./= transpose(sum(counts, dims=1))

    return fmut, dist_from_wt, counts
end

function produce_site_mut_data(fmut, init; n_samples=1000)

    init_seq = readfasta(init)[1][2]
    L = length(init_seq)

    rand_samples = [Vector{String}(undef, n_samples) for i in axes(fmut, 1)]
    dist_from_wt = [zeros(Int, n_samples) for i in axes(fmut,1)]

    for i in axes(fmut, 1)
        println("Generating random samples $i/$(size(fmut, 1))")
        for s in 1:n_samples
            seq = collect(init_seq)
            for pos in 1:L
                if rand() < fmut[i, pos]
                    seq[pos] = rand(collect(replace(alphabet_aa(), "-" => "", seq[pos] => "")))
                end
            end
            rand_samples[i][s] = String(seq)
            dist_from_wt[i][s] = sum(collect(seq) .!= collect(init_seq))
        end
    end

    return rand_samples, dist_from_wt
end


function collect_samples_data(input, init, file_nat, rand_samples, d_max)

    @assert length(input) == length(rand_samples)
    n_times = length(rand_samples)
    # random samples
    random_variants_counts = Dict()
   
    for i in eachindex(rand_samples)
        for s in eachindex(rand_samples[i])
            if haskey(random_variants_counts, rand_samples[i][s])
                random_variants_counts[rand_samples[i][s]][i] += 1
            else
                push!(random_variants_counts, rand_samples[i][s] => zeros(Int, n_times))
                random_variants_counts[rand_samples[i][s]][i] = 1
            end
        end
    end

    random_variants = unique(vcat(rand_samples...))
    w_random = zeros(length(random_variants), n_times)
    for i in eachindex(random_variants)
        w_random[i, :] = random_variants_counts[random_variants[i]]
    end
    w_random = w_random ./ sum(w_random, dims=1)
    Z_random = hcat(aa2int.(random_variants)...)

    # experimental samples
    Z_data, counts_data, wt_data = read_fasta(input, init)

    pca = compute_pca([file_nat], init; weight=false, maxoutdim=d_max)

    return Z_random, w_random, Z_data, counts_data, wt_data, pca
end

function compare_pca_moments(data_data, data_random, times, output_root)

    PyPlot.matplotlib.rcParams["svg.fonttype"] = "none"

    n_times = length(times)

    fig_mean, ax_mean = subplots(1, n_times, 6)
    fig_var, ax_var = subplots(1, n_times, 6)
    fig_cov, ax_cov = subplots(1, n_times, 6)

    for t in eachindex(times)

        x_data = data_data.round[t].x
        x_rand = data_random.round[t].x

        w_data = data_data.round[t].w
        w_rand = data_random.round[t].w

        mu_data = dropdims(mean(x_data, Weights(w_data), dims=2), dims=2)
        mu_rand = dropdims(mean(x_rand, Weights(w_rand), dims=2), dims=2)

        cov_data = cov(x_data, Weights(w_data), 2)
        cov_rand = cov(x_rand, Weights(w_rand), 2)

        var_data = diag(cov_data)
        var_rand = diag(cov_rand)

        mean_corr = cor(mu_data, mu_rand)
        var_corr = cor(var_data, var_rand)
        cov_corr = cor(vec(cov_data), vec(cov_rand))

        mean_dist = norm(mu_data - mu_rand)
        cov_rel_dist = norm(cov_data - cov_rand) / norm(cov_data)

        # Mean comparison
        ax_mean[t].scatter(mu_data, mu_rand, alpha=0.7, edgecolors="none",
    rasterized=true)

        lo = minimum(vcat(mu_data, mu_rand))
        hi = maximum(vcat(mu_data, mu_rand))
        ax_mean[t].plot([lo, hi], [lo, hi], linestyle="--")

        ax_mean[t].set_xlabel("experimental mean PC")
        ax_mean[t].set_ylabel("profile-random mean PC")
        ax_mean[t].set_title("t=$(times[t])")

        ax_mean[t].text(
            0.05, 0.95,
            "ρ = $(round(mean_corr, digits=3))\n‖Δμ‖ = $(round(mean_dist, sigdigits=3))",
            transform=ax_mean[t].transAxes,
            verticalalignment="top",
            bbox=Dict("boxstyle" => "round", "facecolor" => "white", "alpha" => 0.8)
        )

        # Variance comparison
        ax_var[t].scatter(var_data, var_rand, alpha=0.7)

        lo = minimum(vcat(var_data, var_rand))
        hi = maximum(vcat(var_data, var_rand))
        ax_var[t].plot([lo, hi], [lo, hi], linestyle="--")

        ax_var[t].set_xlabel("experimental PC variance")
        ax_var[t].set_ylabel("profile-random PC variance")
        ax_var[t].set_title("t=$(times[t])")

        ax_var[t].text(
            0.05, 0.95,
            "ρ = $(round(var_corr, digits=3))",
            transform=ax_var[t].transAxes,
            verticalalignment="top",
            bbox=Dict("boxstyle" => "round", "facecolor" => "white", "alpha" => 0.8)
        )

        # Full covariance comparison
        upper_indices = findall(triu(trues(size(cov_data)), 0))
        ax_cov[t].scatter(vec(cov_data[upper_indices]), vec(cov_rand[upper_indices]), alpha=0.3, edgecolors="none",
    rasterized=true)

        lo = minimum(vcat(vec(cov_data), vec(cov_rand)))
        hi = maximum(vcat(vec(cov_data), vec(cov_rand)))
        ax_cov[t].plot([lo, hi], [lo, hi], linestyle="--")

        ax_cov[t].set_xlabel("experimental covariance entries")
        ax_cov[t].set_ylabel("profile-random covariance entries")
        ax_cov[t].set_title("t=$(times[t])")

        ax_cov[t].text(
            0.05, 0.95,
            "ρ = $(round(cov_corr, digits=3))\nrel. dist = $(round(cov_rel_dist, sigdigits=3))",
            transform=ax_cov[t].transAxes,
            verticalalignment="top",
            bbox=Dict("boxstyle" => "round", "facecolor" => "white", "alpha" => 0.8)
        )
    end

    fig_mean.savefig(output_root * ".pca_mean_comparison.svg", format="svg", dpi=300, bbox_inches="tight")
    fig_var.savefig(output_root * ".pca_variance_comparison.svg", format="svg", bbox_inches="tight")
    fig_cov.savefig(output_root * ".pca_covariance_comparison.svg", format="svg", dpi=300, bbox_inches="tight")

    close(fig_mean)
    close(fig_var)
    close(fig_cov)

    return nothing
end

# --------------------------------------------------------------------------
# :pc_weighted_d<d> control — random mutations concentrated on the sites the top-d
# PCs of the natural alignment see, with the concentration tuned on the data.
#
# Site weights w_i = Σ_k Σ_a W[k,(i,a)]², with W the d × (L·21) PCA projector. A control
# sequence of round t gets n mutations, n drawn from the Hamming distances (from the
# wild type) of the experimental variants present at t, at n distinct sites drawn with
# probability ∝ w_i^α (α < 0 when the data move less into the top PCs than uniform
# mutations, as for PSE1); the new residue is uniform among the 19 non-wild-type amino acids
# (no gaps), as in the :uniform control. α is chosen per round by bisection so that the
# median in-subspace fraction ‖W(x - x_wt)‖² / ‖x - x_wt‖² of the controls equals that
# of the experimental variants of the round (unique variants, the unit of the tests).
# α = 0 is the :uniform site choice with data-matched mutation numbers.
# --------------------------------------------------------------------------

const PC_WEIGHTED_PREFIX = "pc_weighted_d"

"`d` of a `:pc_weighted_d<d>` control, `nothing` for the other controls."
function pc_weighted_dim(rand_seq)
    s = String(rand_seq)
    startswith(s, PC_WEIGHTED_PREFIX) || return nothing
    return parse(Int, s[length(PC_WEIGHTED_PREFIX)+1:end])
end

"In-subspace fraction of the sequences (columns of `Z`) relative to `wt`, from `W` (d × L·A)."
function insub_fraction(W::AbstractMatrix, Z::AbstractMatrix, wt::AbstractVector; A::Int=21)
    out = fill(NaN, size(Z, 2))
    for s in axes(Z, 2)
        v = zeros(size(W, 1))
        n = 0
        for i in axes(Z, 1)
            a, b = Int(Z[i, s]), Int(wt[i])
            a == b && continue
            v .+= view(W, :, (i - 1) * A + a) .- view(W, :, (i - 1) * A + b)
            n += 1
        end
        n > 0 && (out[s] = sum(abs2, v) / (2n))
    end
    return out
end

"Draw `n_samples` integer-encoded sequences: mutation numbers from `nmut`, sites ∝ `p_site`."
function draw_pc_weighted(rng, wt, nmut, p_site, n_samples; gap::Int=21)
    L = length(wt)
    Z = repeat(Int.(wt), 1, n_samples)
    nonzero = count(>(0.0), p_site)
    for s in 1:n_samples
        n = min(rand(rng, nmut), nonzero)
        for i in sample(rng, 1:L, Weights(p_site), n; replace=false)
            choices = [a for a in 1:gap-1 if a != wt[i]]
            Z[i, s] = rand(rng, choices)
        end
    end
    return Z
end

"""
    compute_pc_weighted_stats(input, init, file_nat, d; n_tune=2000, seed=1234, alpha_max=10.0)

Per round: the data Hamming distances, the data median in-subspace fraction (target),
the site weights `w`, the tuned exponent `alpha` and the median fraction it reaches.
Returns `(stats, dist_from_wt, counts)` like the other `compute_*_stats`.
"""
function compute_pc_weighted_stats(input::Vector, init, file_nat, d::Int;
    n_tune=2000, seed=1234, alpha_max=10.0, A=21)

    Z, counts, wt = read_fasta(input, init)
    L = length(wt)
    pca = compute_pca([file_nat], init; weight=false, maxoutdim=d)
    size(pca.proj, 2) >= d || error("the natural-alignment PCA has fewer than $d components")
    W = Matrix(pca.proj[:, 1:d]')
    w = vec(sum(reshape(vec(sum(abs2, W, dims=1)), A, L), dims=1))
    w ./= maximum(w)

    dist_from_wt = [vec(sum(Z .!= wt, dims=1)) for _ in eachindex(input)]
    stats = NamedTuple[]
    for t in eachindex(input)
        present = findall(>(0), counts[:, t])
        nmut = dist_from_wt[t][present]
        target = median(filter(isfinite, insub_fraction(W, Z[:, present], wt; A=A)))
        f_of(α) = median(filter(isfinite, insub_fraction(W,
            draw_pc_weighted(MersenneTwister(seed), wt, nmut, w .^ α, n_tune), wt; A=A)))
        # f(α) increases with α: α > 0 favours high-leverage sites, α < 0 low-leverage ones
        f0 = f_of(0.0)
        lo, hi = target >= f0 ? (0.0, alpha_max) : (-alpha_max, 0.0)
        f_lo, f_hi = f_of(lo), f_of(hi)
        α = if target <= f_lo
            @warn "round $t: data fraction $(target) below the one reached at α = $lo ($(f_lo)): using α = $lo"
            lo
        elseif target >= f_hi
            @warn "round $t: data fraction $(target) above the one reached at α = $hi ($(f_hi)): using α = $hi"
            hi
        else
            for _ in 1:30
                mid = 0.5 * (lo + hi)
                f_of(mid) < target ? (lo = mid) : (hi = mid)
                hi - lo < 1e-3 && break
            end
            0.5 * (lo + hi)
        end
        reached = f_of(α)
        println(@sprintf("pc_weighted d=%d round %d: data median in-subspace fraction %.4f, uniform sites %.4f, α = %.3f -> %.4f",
            d, t, target, f0, α, reached))
        push!(stats, (alpha=α, target=target, reached=reached, uniform=f0, nmut=nmut, w=w, wt=Int.(wt)))
    end
    return stats, dist_from_wt, counts
end

"Controls of the `:pc_weighted_d<d>` type from `compute_pc_weighted_stats` output."
function produce_pc_weighted_data(stats, init; n_samples=1000)
    rand_samples = [Vector{String}(undef, n_samples) for _ in eachindex(stats)]
    dist_from_wt = [zeros(Int, n_samples) for _ in eachindex(stats)]
    for t in eachindex(stats)
        st = stats[t]
        Z = draw_pc_weighted(Random.default_rng(), st.wt, st.nmut, st.w .^ st.alpha, n_samples)
        for s in 1:n_samples
            rand_samples[t][s] = String(int2aa.(Z[:, s]))
            dist_from_wt[t][s] = count(Z[:, s] .!= st.wt)
        end
    end
    return rand_samples, dist_from_wt
end


# --------------------------------------------------------------------------
# :pc_profile_d<d> control — as :pc_weighted_d<d> (same site choice, same per-round
# mutation numbers, same α tuning), but the substituted residue is drawn from the
# TRAINING rounds' per-site residue distribution instead of uniformly over the 19
# non-wild-type amino acids.
#
# Motivation: with a uniform residue the control places residues never observed at
# that position (≈ 8 per sequence for DHFR, ≈ 13 for PSE1, against a median of 0 in
# the data), which an independent-site profile detects on its own — the profile HMM
# reaches AUC 0.88 (DHFR) and 1.00 (PSE1) on :pc_weighted without using any
# evolutionary information. Drawing the residue from the training profile removes
# that first-order giveaway.
#
# The profile pools every round but the last one, which is the round the analysis
# holds out, so the control never sees the held-out composition (unlike :profile,
# which draws each round's control from that round's own marginals and therefore
# leaves every method at chance).
# --------------------------------------------------------------------------

const PC_PROFILE_PREFIX = "pc_profile_d"

"`d` of a `:pc_profile_d<d>` control, `nothing` for the other controls."
function pc_profile_dim(rand_seq)
    s = String(rand_seq)
    startswith(s, PC_PROFILE_PREFIX) || return nothing
    return parse(Int, s[length(PC_PROFILE_PREFIX)+1:end])
end

"""
    training_residue_profile(Z, counts, wt; pseudocount=1.0, A=21, gap=21)

`L × A` per-site residue distribution of the training rounds (every round but the
held-out last one), count-weighted, restricted to the non-wild-type non-gap residues
and renormalized per site. `pseudocount` keeps a fully conserved site from having no
residue left to draw.
"""
function training_residue_profile(Z, counts, wt; pseudocount=1.0, A::Int=21, gap::Int=21)
    L = length(wt)
    n_train = size(counts, 2) - 1
    n_train >= 1 || error("need at least one training round to build the residue profile")
    p = fill(float(pseudocount), L, A)
    for t in 1:n_train, s in axes(Z, 2)
        c = counts[s, t]
        c > 0 || continue
        for i in 1:L
            p[i, Int(Z[i, s])] += c
        end
    end
    for i in 1:L
        p[i, gap] = 0.0
        p[i, Int(wt[i])] = 0.0
        tot = sum(view(p, i, :))
        tot > 0 ? (view(p, i, :) ./= tot) : (view(p, i, :) .= 0.0)
    end
    return p
end

"Draw `n_samples` sequences: mutation numbers from `nmut`, sites ∝ `p_site`, residues ∝ rows of `p_res`."
function draw_pc_profile(rng, wt, nmut, p_site, p_res, n_samples)
    L = length(wt)
    A = size(p_res, 2)
    Z = repeat(Int.(wt), 1, n_samples)
    nonzero = count(>(0.0), p_site)
    for s in 1:n_samples
        n = min(rand(rng, nmut), nonzero)
        for i in sample(rng, 1:L, Weights(p_site), n; replace=false)
            row = view(p_res, i, :)
            sum(row) > 0 || continue
            Z[i, s] = sample(rng, 1:A, Weights(row))
        end
    end
    return Z
end

"""
    compute_pc_profile_stats(input, init, file_nat, d; n_tune=2000, seed=1234, alpha_max=10.0)

As `compute_pc_weighted_stats`, with the residue drawn from the training-round
profile. Returns `(stats, dist_from_wt, counts)`.
"""
function compute_pc_profile_stats(input::Vector, init, file_nat, d::Int;
    n_tune=2000, seed=1234, alpha_max=10.0, A=21, pseudocount=1.0)

    Z, counts, wt = read_fasta(input, init)
    L = length(wt)
    pca = compute_pca([file_nat], init; weight=false, maxoutdim=d)
    size(pca.proj, 2) >= d || error("the natural-alignment PCA has fewer than $d components")
    W = Matrix(pca.proj[:, 1:d]')
    w = vec(sum(reshape(vec(sum(abs2, W, dims=1)), A, L), dims=1))
    w ./= maximum(w)
    p_res = training_residue_profile(Z, counts, wt; pseudocount=pseudocount, A=A)

    dist_from_wt = [vec(sum(Z .!= wt, dims=1)) for _ in eachindex(input)]
    stats = NamedTuple[]
    for t in eachindex(input)
        present = findall(>(0), counts[:, t])
        nmut = dist_from_wt[t][present]
        target = median(filter(isfinite, insub_fraction(W, Z[:, present], wt; A=A)))
        f_of(α) = median(filter(isfinite, insub_fraction(W,
            draw_pc_profile(MersenneTwister(seed), wt, nmut, w .^ α, p_res, n_tune), wt; A=A)))
        f0 = f_of(0.0)
        lo, hi = target >= f0 ? (0.0, alpha_max) : (-alpha_max, 0.0)
        f_lo, f_hi = f_of(lo), f_of(hi)
        α = if target <= f_lo
            @warn "round $t: data fraction $(target) below the one reached at α = $lo ($(f_lo)): using α = $lo"
            lo
        elseif target >= f_hi
            @warn "round $t: data fraction $(target) above the one reached at α = $hi ($(f_hi)): using α = $hi"
            hi
        else
            for _ in 1:30
                mid = 0.5 * (lo + hi)
                f_of(mid) < target ? (lo = mid) : (hi = mid)
                hi - lo < 1e-3 && break
            end
            0.5 * (lo + hi)
        end
        reached = f_of(α)
        println(@sprintf("pc_profile d=%d round %d: data median in-subspace fraction %.4f, uniform sites %.4f, α = %.3f -> %.4f",
            d, t, target, f0, α, reached))
        push!(stats, (alpha=α, target=target, reached=reached, uniform=f0, nmut=nmut, w=w, wt=Int.(wt), p_res=p_res))
    end
    return stats, dist_from_wt, counts
end

"Controls of the `:pc_profile_d<d>` type from `compute_pc_profile_stats` output."
function produce_pc_profile_data(stats, init; n_samples=1000)
    rand_samples = [Vector{String}(undef, n_samples) for _ in eachindex(stats)]
    dist_from_wt = [zeros(Int, n_samples) for _ in eachindex(stats)]
    for t in eachindex(stats)
        st = stats[t]
        Z = draw_pc_profile(Random.default_rng(), st.wt, st.nmut, st.w .^ st.alpha, st.p_res, n_samples)
        for s in 1:n_samples
            rand_samples[t][s] = String(int2aa.(Z[:, s]))
            dist_from_wt[t][s] = count(Z[:, s] .!= st.wt)
        end
    end
    return rand_samples, dist_from_wt
end
