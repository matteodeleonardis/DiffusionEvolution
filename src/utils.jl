function weighted_batch_dot(w, x, M, y)

    return dot(w, sum(x .* (M*y), dims=1))
end


function weighted_batch_dot(w, x, M)

    return weighted_batch_dot(w, x, M, x)
end


"""
    upper_factor(J)

Upper-triangular `U` with positive diagonal such that `U*U' == J` (the factorization
used by `compute_J`, where `J = m*m'` with `m` upper triangular). Obtained from the
Cholesky factor of `J` with rows and columns reversed: if `P*J*P = L*L'` (P the
reversal permutation) then `U = P*L*P` is upper triangular and `U*U' = P*L*L'*P = J`.
"""
function upper_factor(J::AbstractMatrix)
    d = size(J, 1)
    rev = d:-1:1
    L = cholesky(Symmetric(Matrix(J[rev, rev]))).L
    return Matrix(L)[rev, rev]
end


"""
    set_J_parameters!(x0, J_target, d)

Write in `x0` the coupling parameters such that `compute_J(x0, d, 0) ≈ J_target`:
the upper triangle of `upper_factor(J_target)`, with the diagonal stored through the
inverse softplus `log(expm1(u))` (since `get_Jparameter` applies `log1pexp`).
"""
function set_J_parameters!(x0::AbstractVector, J_target::AbstractMatrix, d::Int)
    U = upper_factor(J_target)
    for j in 1:d
        for i in 1:j
            x0[Jindex(i, j, d)] = (i == j) ? logexpm1(U[i, i]) : U[i, j]
        end
    end
    return x0
end


"""
    init_cov!(x0, Xdata, w; d, init_gamma)

Round-based initialization (option `initialize = k > 0`): J is the inverse of the
weighted covariance of round k (i.e. round k is treated as the equilibrium), θ its mean.
`init_gamma` is the value of the *unconstrained* γ parameter x[γ].
"""
function init_cov!(x0::Pars, Xdata::Matrix{Float64}, w::Vector{Float64}; d, init_gamma = -1.0)

    m = mean(Xdata, Weights(w), dims=2)
    C = cov(Xdata, Weights(w), 2)
    
    @assert isapprox(C,C')
    J = svd_inv(C)
    J = 0.5 * (J + J')
    set_J_parameters!(x0, J, d)

    for i in 1:d
        x0[Hindex(i, d)] = m[i]
    end  
    
    if length(x0) == npars_gamma(d)
        x0[gamma_index(d)] = init_gamma
    end
    return x0
end

function init_id!(x0::Pars; d, init_gamma = -1.0)

    set_J_parameters!(x0, Matrix(1.0I, d, d), d)
    for i in 1:d
        x0[Hindex(i, d)] = 0.0
    end  
    
    if length(x0) == npars_gamma(d)
        x0[gamma_index(d)] = init_gamma
    end
    return x0
end


"""
    natural_variances(pca, d; whiten=false, extreme=false, epsilon_rel=1.0e-8)

Variances of the natural sequences along the d PCA coordinates used by `apply_pca`
(the top-d components, or the top/bottom ones when `extreme`), in the same units as
the projected data (≈ 1 when `whiten`).
"""
function natural_variances(pca, d; whiten=false, extreme=false, epsilon_rel=1.0e-8)
    lam_all = principalvars(pca)
    if extreme
        d_large = div(d, 2) + (d % 2)
        d_small = div(d, 2)
        idx = vcat(1:d_large, size(pca.proj, 2)-d_small+1:size(pca.proj, 2))
    else
        idx = 1:d
    end
    lam = lam_all[idx]
    if whiten
        epsilon = epsilon_rel * maximum(lam_all)
        lam = lam ./ (lam .+ epsilon)
    end
    return lam
end


"""
    init_natural!(x0, nat_var; d, init_gamma)

Natural-sequence initialization (option `initialize = :natural`): the equilibrium of the
OU process is the distribution of the natural sequences in PCA space, i.e.
J = Diagonal(1 ./ nat_var) (PCA decorrelates the natural sequences) and θ = 0 (PCA
coordinates are centred on the natural mean). `init_gamma` is the value of the
*unconstrained* γ parameter x[γ].
"""
function init_natural!(x0::Pars, nat_var::AbstractVector; d, init_gamma = -1.0)
    @assert length(nat_var) == d
    fill!(view(x0, 1:n_couplings(d)), 0.0)
    for i in 1:d
        x0[Jindex(i, i, d)] = logexpm1(1.0 / sqrt(nat_var[i]))
        x0[Hindex(i, d)] = 0.0
    end
    if length(x0) == npars_gamma(d)
        x0[gamma_index(d)] = init_gamma
    end
    return x0
end


function compute_energy(x_c::Matrix{Float64}, J::Matrix{Float64}, θ::Vector{Float64})
    
    xm = (x_c .- θ)
    return vec(sum(xm .* (J*xm), dims=1))
end

function compute_energy(x_c::Matrix{Float64}, x::Vector{Float64}, ϵ::Float64)

    d = size(x_c, 1)
    J = compute_J(x, d, ϵ)
    θ = compute_theta(x, d)

    return compute_energy(x_c, J, θ)
end


function compute_weight(x_c::Matrix{Float64}, x::Vector{Float64}, t::Int, x0::Vector{Float64},
    ϵ::Float64, λ::Float64; gamma_param::Symbol)

    μ, Σ = compute_parameters(x, t, x0, size(x_c, 1), ϵ, λ; gamma_param=gamma_param)
    return compute_energy(x_c, inv(Σ), μ)
end


function safe_log(x::Float64, ϵ::Float64)

    return log(x + ϵ)
end


function get_potts_params(x::Pars, Wproj::Matrix{Float64}, x_mean::Vector{Float64}; d::Int, epsilon::Float64, 
    A::Int, L::Int, eps_warn = 1.0e-4, set_zero=false, gamma_param::Symbol)

    @assert size(Wproj, 1) <= size(Wproj, 2) #projects on a smaller space
    @assert L*A == size(Wproj, 2)

    J_embedding = compute_J(x, d, epsilon)
    θ_embedding = compute_theta(x, d)
    J_potts = -(Wproj')*J_embedding*Wproj
    h_potts = vec(2 * ((Wproj*x_mean)' + θ_embedding') * J_embedding * Wproj)
    h_potts_tens = reshape(h_potts, A, L)
    J_potts_tens = permutedims(reshape(J_potts, A, L, A, L), (1,3,2,4))
    flag_warning = false

    for i in axes(J_potts_tens, 3)
        for a in 1:A
            h_potts_tens[a,i] += J_potts_tens[a,a,i,i]
            J_potts_tens[a,a,i,i] = 0.0
        end

        if set_zero
            if (!flag_warning) && (maximum(abs.(J_potts_tens[:,:,i,i])) > eps_warn)
                println("Warning: possibly large value neglected in couplings J (>= $(eps_warn))")
                flag_warning = true
            end
            J_potts_tens[:,:,i,i] .= 0.0
        end
    end
     
    if length(x)==npars_gamma(d)
        γ = get_gamma(x, d; param=gamma_param)
    else
        γ = 1.0
    end

    return (J_potts_tens, h_potts_tens, γ)
end


function svd_inv(m::Matrix{Float64})
    dec = svd(m)
    return dec.V*diagm(inv.(dec.S))*transpose(dec.U)
end


function compute_entropy(x, d, ϵ, times; gamma_param::Symbol)

    J = compute_J(x,d,ϵ)
    γ = get_gamma(x, d; param=gamma_param)   # was x[gamma_index(d)]: the raw parameter, not γ
    s = zeros(length(times))
    for (i,t) in pairs(times)
        Λt = compute_lambda(J, γ, t)
        Σt = compute_sigma(J, Λt, d)
        s[i] = 0.5*d*log(2.0*π*exp(1.0))+0.5*logdet(Σt)
    end

    return s
end


function safe_cholesky(M; jitter=0.0, max_tries=5)
    for k in 0:max_tries-1
        t = jitter * (2.0^k)
        try
            return cholesky(Symmetric(M + t*I), check=true)
        catch e
            if !(e isa PosDefException)
                rethrow(e)
            end
        end
    end
    return nothing
end

#plot
function hist2d_with_marginals(x, y; bins=60, figsize=(8,8))

    fig = figure(figsize=figsize)

    # Create GridSpec layout
    gs = PyPlot.matplotlib[:gridspec][:GridSpec](
        2, 2,
        Dict(
            :width_ratios  => [4, 1],
            :height_ratios => [1, 4],
            :hspace => 0.05,
            :wspace => 0.05
        )
    )

    ax_top   = fig[:add_subplot](gs[0, 0])
    ax_main  = fig[:add_subplot](gs[1, 0], sharex=ax_top)
    ax_right = fig[:add_subplot](gs[1, 1], sharey=ax_main)

    # 2D histogram
    h = ax_main[:hist2d](x, y, bins=bins)
    fig[:colorbar](h[4], ax=ax_main)

    ax_main[:set_xlabel]("Component 1")
    ax_main[:set_ylabel]("Component 2")

    # Marginals
    ax_top[:hist](x, bins=bins)
    ax_right[:hist](y, bins=bins, orientation="horizontal")

    # Clean appearance
    ax_top[:tick_params](labelbottom=false)
    ax_right[:tick_params](labelleft=false)

    ax_top[:spines][:right][:set_visible](false)
    ax_top[:spines][:top][:set_visible](false)
    ax_right[:spines][:right][:set_visible](false)
    ax_right[:spines][:top][:set_visible](false)

    fig[:tight_layout]()

    return fig
end


function derivative_nonuniform(x, y)
    n = length(x)
    dy = similar(y)

    # Forward difference (first point)
    dy[1] = (y[2] - y[1]) / (x[2] - x[1])

    # Central differences (non-uniform grid)
    for i in 2:n-1
        h1 = x[i] - x[i-1]
        h2 = x[i+1] - x[i]

        dy[i] =
            (-h2/(h1*(h1+h2))) * y[i-1] +
            ((h2-h1)/(h1*h2))  * y[i]   +
            (h1/(h2*(h1+h2)))  * y[i+1]
    end

    # Backward difference (last point)
    dy[n] = (y[n] - y[n-1]) / (x[n] - x[n-1])

    return dy
end


"""
    atomic_write(f, path)

Call `f(tmp)` to write a temporary file in the same folder as `path`, then rename it
to `path`. The rename is atomic, so readers and concurrent writers of `path` (e.g.
several analyses run in parallel that save the same file) never see, or crash on, a
partially written file: the last complete write wins. The temporary file keeps the
extension of `path`, and is removed if `f` throws.
"""
function atomic_write(f, path::AbstractString)
    dir, base = splitdir(path)
    stem, ext = splitext(base)
    tmp = joinpath(dir, ".$(stem).$(getpid()).$(string(rand(UInt32), base=16)).tmp$(ext)")
    try
        f(tmp)
        mv(tmp, path; force=true)
    catch
        isfile(tmp) && rm(tmp; force=true)
        rethrow()
    end
    return path
end

"""
    atomic_open(f, path)

Like `open(f, path, "w")`, but written atomically through `atomic_write`.
"""
atomic_open(f, path::AbstractString) = atomic_write(tmp -> open(f, tmp, "w"), path)


"""
    mark_training_done(output_root)

Write `<output_root>.done` and remove the optimization checkpoint
`<output_root>.checkpoint.jld2`. Called as the last step of a training script, so the
`.done` file marks a model whose outputs are all written; `scripts/run_revision.sh
--resume` skips exactly those models.
"""
function mark_training_done(output_root::AbstractString)
    atomic_open(io -> println(io, "training completed ", Libc.strftime("%Y-%m-%d %H:%M:%S", time())),
        output_root * ".done")
    rm(output_root * ".checkpoint.jld2"; force=true)
    return nothing
end
