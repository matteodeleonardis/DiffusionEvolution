struct Sample
    x::Matrix{Float64}
    w::Vector{Float64}
end


"""
    RoundStats(sample, x0)

Sufficient statistics of one round for the Gaussian data term of `ou_data_term`:

    wsum = Σ_s w_s                       (1 for normalized weights)
    m    = Σ_s w_s (x_s - x0)
    C    = Σ_s w_s (x_s - x0)(x_s - x0)'

The likelihood depends on the samples only through these: for any mean μ,

    Σ_s w_s (x_s - μ)(x_s - μ)' = C - m a' - a m' + wsum a a',    a = μ - x0,

so one objective/gradient evaluation costs O(d³) per round instead of O(d²M), whatever
the number of samples M. The statistics are taken about `x0` (not about the origin) so
that the cancellation in that identity is harmless: every round sits close to the wild
type, and `a` is small.

They are built once per `Data` (see the `Data` constructor) over the columns with a
non-zero weight only, in blocks, so that no d×M temporary is ever materialized.
"""
struct RoundStats
    m::Vector{Float64}
    C::Matrix{Float64}
    wsum::Float64
end

function RoundStats(s::Sample, x0::Vector{Float64}; blocksize::Int=4096)
    d = size(s.x, 1)
    idx = findall(!iszero, s.w)
    m = zeros(d)
    C = zeros(d, d)
    wsum = 0.0
    for lo in 1:blocksize:length(idx)
        cols = idx[lo:min(lo + blocksize - 1, length(idx))]
        Y = s.x[:, cols] .- x0
        w = s.w[cols]
        mul!(m, Y, w, 1.0, 1.0)             # m += Y*w
        mul!(C, Y .* w', Y', 1.0, 1.0)      # C += Y*diag(w)*Y'
        wsum += sum(w)
    end
    return RoundStats(m, 0.5 .* (C .+ C'), wsum)
end


struct Data

    x0::Vector{Float64}
    round::Vector{Sample}
    time::Vector{Int} #[t1, ..., tN] we assume t0=0
    M::Int #number of samples
    d::Int
    stats::Vector{RoundStats} #sufficient statistics of each round, see RoundStats
end

"""
    Data(x0, round, time, M, d)

Build the sufficient statistics of every round (`RoundStats`) and keep them with the
samples. Always construct a `Data` this way: the six-field constructor does not check
that `stats` matches `round`.
"""
Data(x0::Vector{Float64}, round::Vector{Sample}, time::Vector{Int}, M::Int, d::Int) =
    Data(x0, round, time, M, d, [RoundStats(r, x0) for r in round])

function collect_data(x0::Vector{Float64}, coordinates::Array{Float64, 3}, counts::Matrix, time::Vector{Int})

    @assert size(counts,2) == length(time) 

    w = Float64.(counts)
    if !prod(sum(w, dims=1) .≈ 1.0)
        w ./= sum(w, dims=1)
    end

    sample = Vector{Sample}(undef, size(counts, 2))
    for t in axes(coordinates, 3)
        sample[t] = Sample(coordinates[:,:,t], w[:,t])
    end

    

    return Data(x0, sample, time, size(w,1), size(coordinates, 1))
end


function collect_data(x0::Vector{Float64}, coordinates::Array{Float64, 2}, counts::Matrix, time::Vector{Int})

    @assert size(counts,2) == length(time) 

    w = Float64.(counts)
    if !prod(sum(w, dims=1) .≈ 1.0)
        w ./= sum(w, dims=1)
    end

    sample = Vector{Sample}(undef, size(counts, 2))
    for t in axes(counts, 2)
        sample[t] = Sample(coordinates, w[:,t])
    end

    

    return Data(x0, sample, time, size(w,1), size(coordinates, 1))
end


function subdata(data::Data, d::Int)

    sub_x0 = data.x0[1:d]
    sub_round = map(x->Sample(x.x[1:d,:], x.w), data.round)

    return Data(sub_x0, sub_round, data.time, data.M, d)
end


function read_sequences(file)

    is_fasta = false
    open(file, "r") do io
        first_line = readline(io)
        if startswith(first_line, ">")
            is_fasta = true
        end
    end

    if is_fasta
        return readfasta(file)
    else
        open(file, "r") do io
            lines = readlines(io)
            return map(x->("", x), lines)
        end
    end
end


function read_fasta(fasta_files::Vector{String}, fasta_file_wt=nothing)

    fasta_files = map(x->read_sequences(x), fasta_files)

    if !isnothing(fasta_file_wt)
        fasta_wt = read_sequences(fasta_file_wt)
        L = length(fasta_wt[1][2])

        println("Filtering out sequences that are not comparable with the wild-type (length=$L)")
        for i in eachindex(fasta_files)
            nseq_before = length(fasta_files[i])
            filter_length_idx = findall(map(x->length(x[2])!=L, fasta_files[i]))
            deleteat!(fasta_files[i], filter_length_idx)
            nseq_after = length(fasta_files[i])
            println("File $i/$(length(fasta_files)): $nseq_before -> $nseq_after")
            println()
        end
    
        println("Filtering out sequences with invalid symbols")
        for i in eachindex(fasta_files)
            nseq_before = length(fasta_files[i])
            filter_gap_idx = findall(map(x->sum(map(y-> occursin(y, BioSeqInt.alphabet_aa()), collect(x[2])))!=L, fasta_files[i]))
            deleteat!(fasta_files[i], filter_gap_idx)
            nseq_after = length(fasta_files[i])
            println("File $i/$(length(fasta_files)): $nseq_before -> $nseq_after")
            println()
        end
    end

    all_variants = []
    for i in eachindex(fasta_files)
        push!(all_variants, map(x->x[2], fasta_files[i]))
    end
    variants = unique(vcat(all_variants...))
    println("Unique sequences: $(length(variants))")
    counts = zeros(Int, length(variants), length(fasta_files))

    for k in eachindex(fasta_files)
        cnt_round = Dict()
        for i in eachindex(fasta_files[k])
            if haskey(cnt_round, fasta_files[k][i][2])
                cnt_round[fasta_files[k][i][2]] += 1
            else
                push!(cnt_round, fasta_files[k][i][2] => 1)
            end
        end

        for m in eachindex(variants)
            if haskey(cnt_round, variants[m])
                counts[m,k] = cnt_round[variants[m]]
            end
        end
        println("File $k/$(length(fasta_files)), unique sequences: $(length(cnt_round))")
    end

    Z = hcat(aa2int.(variants)...)
    wt = isnothing(fasta_file_wt) ? nothing : aa2int(uppercase(fasta_wt[1][2]))

    return Z, counts, wt
end

function compute_pca(fasta_files::Vector{String}, fasta_file_wt=nothing; weight, maxoutdim)
    Z, w, _ = read_fasta(fasta_files, fasta_file_wt) #fasta_file_wt provided to filter out uncompatible sequences
    x_1hot = Float64.(reshape(Flux.onehotbatch(Z, collect(1:21)), :, size(Z,2)))

    if weight
        println("Applaying weights for PCA.")
        x_1hot = transpose(transpose(x_1hot) .* w)
    end

    println("Computing PCA.")

    pca = fit(PCA, x_1hot, maxoutdim=maxoutdim);
    fix_pca_signs!(pca)
    return pca
end

"""
    fix_pca_signs!(pca)

Eigenvectors are defined up to a sign, which depends on the LAPACK/BLAS build. Make it
deterministic: flip each component so that its largest-magnitude loading is positive
(ties broken by the first such index).
"""
function fix_pca_signs!(pca)
    P = projection(pca)   # the matrix stored in the PCA object, modified in place
    for k in axes(P, 2)
        i = argmax(abs.(view(P, :, k)))
        if P[i, k] < 0
            P[:, k] .*= -1
        end
    end
    return pca
end

function apply_pca(pca, fasta_file_variants; whiten, extreme, d, epsilon_rel=1.0e-8)

    Z, _, _ = read_fasta(fasta_file_variants)
    x_1hot = Float64.(reshape(Flux.onehotbatch(Z, collect(1:21)), :, size(Z,2)))

    x_pca = zeros(d, size(x_1hot, 2))
    if !extreme
        x_pca .= predict(pca, x_1hot)[1:d,:]
    else
        d_large = div(d, 2) + (d%2)
        d_small = div(d, 2)
        extreme_proj = pca.proj[:,vcat(1:d_large, end-d_small+1:end)]
        x_pca .= transpose(extreme_proj) * (x_1hot .- pca.mean)
    end

    if whiten
        lambda = principalvars(pca)
        epsilon = epsilon_rel * maximum(lambda)
        x_pca .= (1.0 ./ sqrt.(lambda .+ epsilon)) .* x_pca
    end
    if size(x_pca, 2) == 1
        x_pca = dropdims(x_pca, dims=2)
    end
    return x_pca
end

function project_data(file_nat, file_wt, file_rounds; weight, maxoutdim, whiten, d, extreme)
    
    pca = compute_pca([file_nat], file_wt; weight=weight, maxoutdim=maxoutdim)
    x_pca_variants = apply_pca(pca, file_rounds; whiten=whiten, d=d, extreme=extreme)
    x_pca_wt = apply_pca(pca, [file_wt]; whiten=whiten, d=d, extreme=extreme)

    return x_pca_variants, x_pca_wt, pca
end


"""
    process_data(file_nat, file_wt, file_rounds, times; whiten, weight, d, extreme, cache=nothing)

Project the round sequences on the PCA of the natural sequences and collect them as a
`Data` with its sufficient statistics.

With `cache` set to the path of a file written by `build_pca_cache`, the PCA and the
projected coordinates are read from it instead of being recomputed, as long as the cache
was built from the same files and settings and for a `d_max ≥ d` (`pca_cache_key`). This
is what makes a sweep over many `d` cheap: `fit(PCA, ...)` costs the same ~11 s whatever
`d` is (it eigendecomposes the full 21L × 21L covariance and truncates afterwards), and
the top-`d` projection of a `d_max` fit is bit-identical to a fit made at `d` — see the
"PCA cache" testset. Parsing the round alignments (~3 s) is saved too.

`process_data` never writes the cache: `build_pca_cache` does, once, before the jobs
start, so that parallel jobs cannot race. A missing, stale or too small cache is simply
ignored and everything is recomputed, with a message.

`extreme=true` is never cached: it uses the *last* principal components, so it needs the
full-rank projection, which a `d_max` truncation does not hold.
"""
function process_data(file_nat, file_wt, file_rounds, times; whiten, weight=false, d, extreme=false,
        cache=nothing)

    @assert length(file_rounds) == length(times) "Error: # of rounds and # of times must be equal. ($(length(file_rounds)) != $(length(times)))"

    if !isnothing(cache) && !extreme
        hit = load_pca_cache(cache, pca_cache_key(file_nat, file_wt, file_rounds;
            weight=weight, whiten=whiten), d)
        if !isnothing(hit)
            println("PCA cache hit: ", cache, " (d = ", d, " of d_max = ", hit.d_max, ")")
            return collect_data(hit.x_wt, hit.x_variants, hit.counts, times), hit.pca
        end
    end

    Z, w, wt = read_fasta(file_rounds, file_wt)
    A = 21
    L = length(wt)

    if extreme
        maxoutdim = L*A
        @assert maxoutdim >= d "Error: maxoutdim must be >= d. ($(maxoutdim) < $(d))"
        x_pca_variants, x_pca_wt, pca = project_data(file_nat, file_wt, file_rounds; 
            whiten=whiten, weight=weight, maxoutdim=maxoutdim, extreme=extreme, d=d)
        return collect_data(x_pca_wt, x_pca_variants, w, times), pca
    else
        maxoutdim = d
        @assert maxoutdim >= d "Error: maxoutdim must be >= d. ($(maxoutdim) < $(d))"
        x_pca_variants, x_pca_wt, pca = project_data(file_nat, file_wt, file_rounds; 
            whiten=whiten, weight=weight, maxoutdim=maxoutdim, extreme=extreme, d=d)
        return collect_data(x_pca_wt, x_pca_variants, w, times), pca
    end
end


function data_entropy(data)

    return [-sum(x-> x==0.0 ? 0.0 : x*log(x), r.w) for r in data.round]
end

# ---------------------------------------------------------------------------
# cache of the PCA and of the projected coordinates, shared by the fits at every d
# ---------------------------------------------------------------------------

const PCA_CACHE_VERSION = 1
const PCA_CACHE_CHUNK = 50      # coordinates are stored in blocks of this many dimensions

"""
    file_fingerprint(path)

Path, size and modification time of `path`: what a cache is keyed on, so that editing or
replacing an alignment invalidates it.
"""
file_fingerprint(path) = (path=abspath(path), size=filesize(path), mtime=mtime(path))

"""
    pca_cache_key(file_nat, file_wt, file_rounds; weight, whiten)

Everything the cached coordinates depend on, except `d`: the input files, and the options
of `compute_pca` / `apply_pca`. `d` is deliberately *not* part of the key — a cache built
for `d_max` serves every `d ≤ d_max`.
"""
pca_cache_key(file_nat, file_wt, file_rounds; weight, whiten) =
    (version=PCA_CACHE_VERSION, nat=file_fingerprint(file_nat), wt=file_fingerprint(file_wt),
        rounds=[file_fingerprint(f) for f in file_rounds], weight=weight, whiten=whiten)

"""
    build_pca_cache(path, file_nat, file_wt, file_rounds; d_max, weight=false, whiten=false)

Compute the PCA of the natural sequences at `maxoutdim = d_max`, project the round
variants and the wild type on it, and write everything to `path` (atomically):

- `mean`, `proj`, `prinvars`, `tvar`: the pieces a truncated `PCA` is rebuilt from
- `x_wt`, `counts`: the wild-type coordinates and the per-round counts
- `coords_k`: the variant coordinates, in blocks of `PCA_CACHE_CHUNK` dimensions, so that
  a fit at small `d` reads only the rows it needs instead of the whole `d_max × M` matrix

Returns the path. Run once per (data set, set of rounds) before the fits start.
"""
function build_pca_cache(path, file_nat, file_wt, file_rounds; d_max::Int, weight=false, whiten=false)

    key = pca_cache_key(file_nat, file_wt, file_rounds; weight=weight, whiten=whiten)
    _, counts, _ = read_fasta(file_rounds, file_wt)
    pca = compute_pca([file_nat], file_wt; weight=weight, maxoutdim=d_max)
    x_variants = apply_pca(pca, file_rounds; whiten=whiten, d=d_max, extreme=false)
    x_wt = apply_pca(pca, [file_wt]; whiten=whiten, d=d_max, extreme=false)

    atomic_write(path) do tmp
        JLD2.jldopen(tmp, "w") do f
            f["key"] = key
            f["d_max"] = d_max
            f["chunk"] = PCA_CACHE_CHUNK
            f["mean"] = pca.mean
            f["proj"] = Matrix(pca.proj)
            f["prinvars"] = principalvars(pca)
            f["tvar"] = pca.tvar
            f["x_wt"] = x_wt
            f["counts"] = counts
            for (k, lo) in enumerate(1:PCA_CACHE_CHUNK:d_max)
                f["coords_$k"] = x_variants[lo:min(lo + PCA_CACHE_CHUNK - 1, d_max), :]
            end
        end
    end

    println("PCA cache written: ", path, " (d_max = ", d_max, ", ", size(x_variants, 2), " variants)")
    return path
end

"""
    load_pca_cache(path, key, d)

Read the first `d` dimensions from the cache at `path`, or `nothing` (with a message) when
the file is missing or unreadable, was built from other files or settings, or holds fewer
than `d` dimensions. Returns `(pca, x_variants, x_wt, counts, d_max)` with `pca` the
`d`-component PCA — the same object `fit(PCA, ...; maxoutdim=d)` would return, so
`principalvars`, `tprinvar` (and with it the `ratio_tvar` of the saved model) and
`proj[:, 1:d]` are all the `d` values, not the `d_max` ones.
"""
function load_pca_cache(path, key, d::Int)

    isfile(path) || (println("No PCA cache at ", path, ": computing the PCA."); return nothing)

    return try
        JLD2.jldopen(path, "r") do f
            if !isequal(f["key"], key)
                println("PCA cache ", path, " was built from other files or settings: ignoring it.")
                return nothing
            end
            d_max = f["d_max"]
            if d > d_max
                println("PCA cache ", path, " holds only ", d_max, " dimensions (d = ", d, "): ignoring it.")
                return nothing
            end
            chunk = f["chunk"]
            n_chunks = cld(d, chunk)
            x_variants = reduce(vcat, (f["coords_$k"] for k in 1:n_chunks))[1:d, :]
            prinvars = f["prinvars"][1:d]
            pca = PCA(f["mean"], Matrix(f["proj"][:, 1:d]), prinvars, f["tvar"])
            (pca=pca, x_variants=x_variants, x_wt=f["x_wt"][1:d], counts=f["counts"], d_max=d_max)
        end
    catch e
        @warn "Could not read the PCA cache $path; computing the PCA." exception = e
        nothing
    end
end
