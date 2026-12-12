function n_couplings(d::Int)

    return div(d*(d+1), 2)
end


function npars(d::Int)

    n_couplings(d) + d
end


function npars_gamma(d::Int)

    n_couplings(d) + d + 1
end


function Jindex(i::Int, j::Int, d::Int)
    #assume i <= j
    return div(j*(j-1), 2) + i 
end


function Hindex(i::Int, d::Int)

    return n_couplings(d) + i
end


function gamma_index(d::Int)

    return n_couplings(d) + d + 1
end


function get_Jparameter(x::Pars, i::Int, j::Int, d::Int)

    if i > j 
        return 0.0
    elseif i == j
        return log1pexp(x[Jindex(i,j,d)])
    else
        return x[Jindex(i,j,d)]
    end
end


function get_Hparameter(x::Pars, i::Int, d::Int)

    return x[Hindex(i, d)]
end


"""
    gamma_from_x(xg, param)

Map the unconstrained parameter `xg` to the rate γ.
`param = :logistic` (old models, γ = logistic(x) ∈ (0, 1)) or `:exp` (γ = exp(x) > 0).
"""
function gamma_from_x(xg, param::Symbol)
    if param === :exp
        return exp(xg)
    elseif param === :logistic
        return logistic(xg)
    else
        error("Unknown gamma parametrization $(param). Use :logistic or :exp.")
    end
end

"""
    gamma_to_x(γ, param)

Inverse of `gamma_from_x`.
"""
function gamma_to_x(γ, param::Symbol)
    if param === :exp
        return log(γ)
    elseif param === :logistic
        return logit(γ)
    else
        error("Unknown gamma parametrization $(param). Use :logistic or :exp.")
    end
end

"""
    get_gamma(x, d; param)
    get_gamma(x, d, settings)

γ of the parameter vector `x`. The parametrization `param` (:logistic or :exp) has no
default on purpose, so that every caller states it; with a `model_settings`, it is read
by `gamma_param(settings)` (:logistic for models saved before the option existed).
"""
function get_gamma(x::AbstractVector, d::Int; beta=1.0, param::Symbol)

    return gamma_from_x(beta*x[gamma_index(d)], param)
end

get_gamma(x::AbstractVector, d::Int, settings) = get_gamma(x, d; param=gamma_param(settings))


# ---- reading model_settings, with fallbacks for models saved by older versions ----

"""γ parametrization of a saved model (:logistic when the field is absent)."""
gamma_param(settings) = hasproperty(settings, :gamma_param) ? settings.gamma_param : :logistic

"""Effective λ of the likelihood floor (`settings.lambda` when `lambda_eff` is absent)."""
lambda_eff(settings) = hasproperty(settings, :lambda_eff) ? settings.lambda_eff : settings.lambda

"""Number of rounds used for training (old models stored it in `initialize`)."""
n_train_rounds(settings) = hasproperty(settings, :n_train_rounds) ? settings.n_train_rounds : settings.initialize


function which_par(i::Int, d)
    if i == npars_gamma(d)
        return (:gamma, 0)
    elseif i > n_couplings(d)
        return (:field, i - n_couplings(d))
    else
        j_minus_1 = (i ÷ d)
        return (:coupling, j_minus_1 + 1, i - j_minus_1*d)
    end
end

        
"""
    j_layout(d)

Constants describing how the upper-triangular factor `m` of `J` is packed in `x`:
`idx` (flat `Jindex` of every entry, 1 where the entry is structurally zero),
`offdiag` and `ondiag` masks. Built once per `d` and cached, since they do not
depend on the parameters.
"""
const J_LAYOUT_CACHE = Dict{Int,Tuple{Vector{Int},Matrix{Float64},Matrix{Float64}}}()
const J_LAYOUT_LOCK = ReentrantLock()

function j_layout(d::Int)
    # the layout is a constant of d: never differentiate through building/caching it
    # (the lock and the Dict are not differentiable anyway)
    Zygote.ignore_derivatives() do
        _j_layout(d)
    end
end

function _j_layout(d::Int)
    lock(J_LAYOUT_LOCK) do
        get!(J_LAYOUT_CACHE, d) do
            idx = vec([i <= j ? Jindex(i, j, d) : 1 for i in 1:d, j in 1:d])
            offdiag = [i < j ? 1.0 : 0.0 for i in 1:d, j in 1:d]
            ondiag = [i == j ? 1.0 : 0.0 for i in 1:d, j in 1:d]
            (idx, offdiag, ondiag)
        end
    end
end


"""
    upper_factor_matrix(x, d)

The upper-triangular matrix `m` with `J = m*m'`: `m[i,j] = x[Jindex(i,j,d)]` above the
diagonal, `log1pexp(x[Jindex(i,i,d)])` on it and 0 below. Written as a single gather
`x[idx]` plus masked broadcasts: reading `x` entry by entry (the earlier comprehension)
makes the reverse pass of the autodiff allocate one gradient vector per entry, which
costs O(d^4) in time and memory.
"""
function upper_factor_matrix(x::AbstractVector, d::Int)
    idx, offdiag, ondiag = j_layout(d)
    v = reshape(x[idx], d, d)

    return v .* offdiag .+ log1pexp.(v) .* ondiag
end


function compute_J(x::Pars, d::Int, ϵ::Float64)

    m = upper_factor_matrix(x, d)
    J = m * m'

    return J + ϵ*I(d)
end


function compute_theta(x::Pars, d::Int)

    return x[Hindex(1, d):Hindex(d, d)]
end


function compute_lambda(J, γ::Float64, t)

    return exp(-γ*t*J)
end


function compute_mu(x0::Vector{Float64}, Λt, θ::Vector{Float64}, d::Int)

    return Λt*x0 .+ (I(d)-Λt)*θ  
end


function compute_sigma(J, Λt, d::Int)

    # Symmetric(): J = m*m' + ϵI is symmetric only up to rounding, and `cholesky` on a
    # plain matrix rejects it as not Hermitian (seen from d ≈ 100 on)
    C = cholesky(Symmetric(J))
    sigma = C \ (I(d) - Λt^2)
    return 0.5*(sigma + sigma')
end


function compute_parameters(x::Pars, γ::Float64, t::Int, x0::Vector{Float64}, d::Int,
    ϵ::Float64, λ::Float64)

    J = compute_J(x, d, ϵ)
    θ = compute_theta(x, d)
    Λt = compute_lambda(J, γ, t)
    μ = compute_mu(x0, Λt, θ, d)
    Σ = (1.0-λ)*compute_sigma(J, Λt, d)
    Σ += λ*I(d)
    Σ = 0.5 * (Σ + Σ')
    Σ += ϵ*I(d)

    return μ, Σ
end


function compute_parameters(x::Pars, t::Int, x0::Vector{Float64}, d::Int, 
    ϵ::Float64, λ::Float64; gamma_param::Symbol)

    J = compute_J(x, d, ϵ)
    θ = compute_theta(x, d)
    Λt = compute_lambda(J, get_gamma(x, d; param=gamma_param), t)
    μ = compute_mu(x0, Λt, θ, d)
    Σ = (1.0-λ)*compute_sigma(J, Λt, d)
    Σ += λ*I(d)
    Σ = 0.5 * (Σ + Σ')
    Σ += ϵ*I(d)

    return μ, Σ
end


function compute_parameters(J, θ, γ, t, x0, d, λ, ϵ)

    Λt = compute_lambda(J, γ, t)
    μ = compute_mu(x0, Λt, θ, d)
    Σ = (1.0-λ)*compute_sigma(J, Λt, d)
    Σ += λ*I(d)
    Σ = 0.5 * (Σ + Σ')
    Σ += ϵ*I(d)

    return μ, Σ
end


"""
    spectrum_is_separated(J, rtol)

Whether the eigenvalues of the symmetric `J` are separated enough for the reverse pass of
`eigen` to be accurate: the smallest gap between consecutive eigenvalues is larger than
`rtol * max|ω|`. The derivative of the eigenvectors carries a factor `1/(ω_i - ω_j)`, so
it is `Inf`/`NaN` for a degenerate spectrum (`J = I`, i.e. `initialize = 0`) and
inaccurate just above it. Not differentiated through: it only selects the code path, and
both paths return the same value.
"""
function spectrum_is_separated(J, rtol::Float64)
    Zygote.ignore_derivatives() do
        ω = eigvals(Symmetric(J))         # sorted ascending
        length(ω) < 2 && return true
        scale = maximum(abs, ω)
        return minimum(diff(ω)) > rtol * max(scale, eps())
    end
end


"""
    ou_data_term(J, θ, γ, data, λ, ϵ_Σ; gap_rtol=1e-8)

Sum over the rounds of `(log det Σ_t + d log 2π + Σ_s w_s (x_s-μ_t)' Σ_t^{-1} (x_s-μ_t)) / d`,
the data part of the objective of `log_likelihood_gamma` / `log_likelihood_fixed`.

Computed from a single symmetric eigendecomposition `J = V diag(ω) V'`, which every round
shares. In that basis `Λ_t = V diag(e_t) V'` with `e_t = exp(-γ t ω)` and

    Σ_t = V diag( (1-λ)(1 - e_t²)/ω + λ + ϵ_Σ ) V'

exactly (V is orthogonal, so the `λI` and `ϵ_Σ I` floors are diagonal in it too), so the
log-determinant and the quadratic form are sums over the d modes. This replaces one matrix
exponential and two Cholesky factorizations per round — and, in the reverse pass, the
derivative of the matrix exponential — by one eigendecomposition per evaluation.

The samples enter only through the sufficient statistics `data.stats` (`RoundStats`, built
once when the `Data` is created): with `a_t = μ_t - x0 = (I-Λ_t)(θ - x0)`,

    Σ_s w_s (x_s-μ_t)(x_s-μ_t)' = C_t - m_t a_t' - a_t m_t' + wsum a_t a_t'

and only the diagonal of that matrix in the eigenbasis is needed. One evaluation therefore
costs O(d³) per round instead of O(d² M) — independent of the number of samples. This is
exact, not an approximation: there is nothing a minibatch of the samples could save.

When the spectrum of `J` is degenerate (see `spectrum_is_separated`) the eigendecomposition
has no usable derivative, and `ou_data_term_dense` is used instead: same value, same
gradient, only slower.
"""
function ou_data_term(J, θ, γ, data::Data, λ::Float64, ϵ_Σ::Float64; gap_rtol::Float64=1.0e-8)

    spectrum_is_separated(J, gap_rtol) || return ou_data_term_dense(J, θ, γ, data, λ, ϵ_Σ)

    E = eigen(Symmetric(J))
    ω, V = E.values, E.vectors
    Vθ0 = V' * (θ .- data.x0)        # θ - x0 in the eigenbasis

    ll = 0.0
    for t in eachindex(data.round)
        s = data.stats[t]
        e = exp.((-γ * data.time[t]) .* ω)
        σ = (1.0 - λ) .* (1.0 .- e .^ 2) ./ ω .+ (λ + ϵ_Σ)
        a = (1.0 .- e) .* Vθ0        # μ_t - x0 in the eigenbasis
        q = diag_rotated(V, s.C) .- 2.0 .* ((V' * s.m) .* a) .+ s.wsum .* a .^ 2
        ll += (sum(log, σ) + data.d*log2pi)/data.d
        ll += sum(q ./ σ)/data.d
    end

    return ll
end


"""
    diag_rotated(V, C)

`diag(V' * C * V)` without forming the product: `Σ_j (V'C)_kj V_jk`.
"""
diag_rotated(V, C) = vec(sum((V' * C) .* V', dims=2))


"""
    ou_data_term_dense(J, θ, γ, data, λ, ϵ_Σ)

`ou_data_term` through a matrix exponential and a Cholesky factorization per round (the
original formulation). Kept as the fallback for a degenerate spectrum of `J`, and as the
reference the eigenvalue path is tested against.
"""
function ou_data_term_dense(J, θ, γ, data::Data, λ::Float64, ϵ_Σ::Float64)

    ll = 0.0
    for t in eachindex(data.round)
        μ, Σ = compute_parameters(J, θ, γ, data.time[t], data.x0, data.d, λ, ϵ_Σ)
        C = cholesky(Σ)
        ll += (2*sum(log, diag(C.U)) + data.d*log2pi)/data.d
        x_μ = data.round[t].x .- μ
        inv_Σ_x = C \ x_μ
        ll += sum((data.round[t].w' .* x_μ) .* inv_Σ_x)/data.d
    end

    return ll
end


function compute_mu_small_gamma(x0::Vector{Float64}, J::Matrix{Float64}, θ::Vector{Float64},
    γ::Float64, t::Int)

    return x0 + γ*t*J*(θ-x0)
end


function compute_sigma_small_gamma(J::Matrix{Float64}, γ::Float64, t::Int, d::Int)

    return inv(2.0*γ*t)*I(d)+0.5*J
end


function compute_parameters_small_gamma(x::Pars, γ::Float64, t::Int, x0::Vector{Float64}, d::Int,
    ϵ::Float64, λ::Float64)

    J = compute_J(x, d, ϵ)
    θ = compute_theta(x, d)
    μ = compute_mu_small_gamma(x0, J, θ, γ, t)
    invΣ = (1.0-λ)*compute_sigma_small_gamma(J, γ, t, d)
    invΣ += λ*I(d)

    return μ, invΣ
end


function compute_parameters_small_gamma(x::Pars, t::Int, x0::Vector{Float64}, d::Int, 
    ϵ::Float64, λ::Float64; gamma_param::Symbol=:logistic)

    J = compute_J(x, d, ϵ)
    θ = compute_theta(x, d)
    γ = get_gamma(x, d; param=gamma_param)
    μ = compute_mu_small_gamma(x0, J, θ, γ, t)
    invΣ = (1.0-λ)*compute_sigma_small_gamma(J, γ, t, d)
    invΣ += λ*I(d)

    return μ, invΣ
end