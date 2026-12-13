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
    ou_data_term(J, θ, γ, data, λ, ϵ_Σ)

Sum over the rounds of `(log det Σ_t + d log 2π + Σ_s w_s (x_s-μ_t)' Σ_t^{-1} (x_s-μ_t)) / d`,
the data part of the objective of `log_likelihood_gamma` / `log_likelihood_fixed`.

Computed from a single symmetric eigendecomposition `J = V diag(ω) V'`, which every round
shares. With `u = γ t` every round-`t` quantity is a scalar function of `J`, diagonal in
that basis:

    Σ_t        = g_t(J),   g_t(ω) = (1-λ)(1 - e^{-2uω})/ω + λ + ϵ_Σ
    μ_t - x0   = h_t(J) b, h_t(ω) = 1 - e^{-uω},      b = θ - x0

so the log-determinant and the quadratic form are sums over the d modes. The samples enter
only through the sufficient statistics `data.stats` (`RoundStats`): with `a_t = μ_t - x0`,

    Σ_s w_s (x_s-μ_t)(x_s-μ_t)' = C_t - m_t a_t' - a_t m_t' + wsum a_t a_t'

and the data term of round t is (`k = 1/g`, `p = k h`, `r = k h²`)

    log det g(J) + tr(k(J) C) - 2 m' p(J) b + wsum b' r(J) b.

One evaluation costs O(d³) per round, independent of the number of samples, and is exact.

The gradient is not obtained by differentiating `eigen` (its reverse pass carries
`1/(ω_i - ω_j)` and breaks down when two eigenvalues of `J` come close, which the fits do
reach at large d: a couple of modes collapse onto the `ϵ_J` floor). It is given by the
adjoint below (`ou_data_term_eval`) through the Daleckii–Krein formula
`∂ tr(f(J) M) / ∂J = V (F ∘ V'MV) V'`, with the Loewner matrix
`F_ij = (f(ω_i) - f(ω_j)) / (ω_i - ω_j)` (`f'` on and near the diagonal), which is
well defined for any spectrum, degenerate included (`J = I`).
"""
ou_data_term(J, θ, γ, data::Data, λ::Float64, ϵ_Σ::Float64) =
    first(ou_data_term_eval(J, θ, γ, data, λ, ϵ_Σ; grad=false))

Zygote.@adjoint function ou_data_term(J, θ, γ, data::Data, λ::Float64, ϵ_Σ::Float64)
    ll, g = ou_data_term_eval(J, θ, γ, data, λ, ϵ_Σ; grad=true)
    return ll, Δ -> (Δ .* g.J, Δ .* g.θ, Δ * g.γ, nothing, nothing, nothing)
end


# Taylor coefficients of φ(z) = (1 - e^{-z})/z = Σ_n (-z)^n/(n+1)! and of φ'(z)
const PHI_COEF = Tuple((-1.0)^n / factorial(n + 1) for n in 0:12)
const DPHI_COEF = Tuple(n * PHI_COEF[n+1] for n in 1:12)

"""
    phi_and_derivative(z)

`φ(z) = (1 - e^{-z})/z` and `φ'(z)`, accurate also for small |z| (series below 0.1).
"""
function phi_and_derivative(z::Float64)
    abs(z) < 0.1 && return evalpoly(z, PHI_COEF), evalpoly(z, DPHI_COEF)
    em = expm1(-z)
    return -em / z, (z * exp(-z) + em) / z^2
end


"""
    ou_mode_functions(ω, u, λ, c)

Per-mode values of `g(ω) = (1-λ)(1 - e^{-2uω})/ω + c` and `h(ω) = 1 - e^{-uω}` with their
derivatives in ω and in u.
"""
function ou_mode_functions(ω::AbstractVector{Float64}, u::Float64, λ::Float64, c::Float64)
    n = length(ω)
    g, gω, gu, h, hω, hu = (Vector{Float64}(undef, n) for _ in 1:6)
    @inbounds for k in 1:n
        w = ω[k]
        φ, φp = phi_and_derivative(2u * w)
        e = exp(-u * w)
        g[k] = (1 - λ) * 2u * φ + c
        gω[k] = (1 - λ) * (2u)^2 * φp
        gu[k] = 2 * (1 - λ) * e^2
        h[k] = -expm1(-u * w)
        hω[k] = u * e
        hu[k] = w * e
    end
    return (; g, gω, gu, h, hω, hu)
end


"""
    ou_data_term_eval(J, θ, γ, data, λ, ϵ_Σ; grad)

Value of `ou_data_term` and, with `grad = true`, its gradient `(J=, θ=, γ=)` (the J one as
a symmetric matrix, `dL = tr(J̄ dJ)`).
"""
function ou_data_term_eval(J, θ, γ, data::Data, λ::Float64, ϵ_Σ::Float64; grad::Bool)

    d = data.d
    E = eigen(Symmetric(Matrix{Float64}(J)))
    ω, V = E.values, E.vectors
    β = V' * (θ .- data.x0)                  # b = θ - x0 in the eigenbasis
    c = λ + ϵ_Σ
    γf = Float64(γ)

    ll = 0.0
    Mbar = grad ? zeros(d, d) : nothing      # J̄ in the eigenbasis
    θbar = zeros(d)
    γbar = 0.0
    for t in eachindex(data.round)
        s = data.stats[t]
        u = γf * data.time[t]
        f = ou_mode_functions(ω, u, λ, c)
        m̂ = V' * s.m
        Ĉ = grad ? V' * (s.C * V) : nothing
        Cd = grad ? diag(Ĉ) : diag_rotated(V, s.C)
        k = 1.0 ./ f.g
        p = k .* f.h
        r = p .* f.h
        ll += (sum(log, f.g) + dot(k, Cd) - 2.0 * sum(p .* β .* m̂) + s.wsum * dot(r, β .^ 2) + d * log2pi) / d
        grad || continue

        kω = -f.gω .* k .^ 2
        ku = -f.gu .* k .^ 2
        pω = kω .* f.h .+ k .* f.hω
        pu = ku .* f.h .+ k .* f.hu
        rω = pω .* f.h .+ p .* f.hω
        ru = pu .* f.h .+ p .* f.hu
        γbar += data.time[t] * (dot(f.gu, k) + dot(ku, Cd) - 2.0 * sum(pu .* β .* m̂) + s.wsum * dot(ru, β .^ 2))
        θbar .+= -2.0 .* p .* m̂ .+ (2.0 * s.wsum) .* r .* β
        accumulate_loewner!(Mbar, ω, u > 0 ? inv(u) : Inf, f.gω .* k, k, kω, p, pω, r, rω, Ĉ, β, m̂, s.wsum)
    end
    grad || return ll, nothing

    Jbar = V * Mbar * V'
    Jbar = (Jbar .+ Jbar') ./ (2d)
    return ll, (J=Jbar, θ=(V * θbar) ./ d, γ=γbar / d)
end


"""
    accumulate_loewner!(Mbar, ω, scale, logdiag, k, kω, p, pω, r, rω, Ĉ, β, m̂, W)

Add to `Mbar` the eigenbasis gradient of one round,
`Diag(g'/g) + K∘Ĉ - P∘(β m̂' + m̂ β') + W R∘(β β')`, where K, P, R are the Loewner matrices
of k, p, r. A divided difference is used when `|ω_i - ω_j| > 1e-5 s`, with
`s = max(|ω_i|, |ω_j|, scale)` the scale on which the mode functions vary (`scale = 1/u`),
and the mean of the two derivatives otherwise; both are accurate to ~1e-10 relative.
"""
function accumulate_loewner!(Mbar, ω, scale, logdiag, k, kω, p, pω, r, rω, Ĉ, β, m̂, W)
    n = length(ω)
    @inbounds for j in 1:n, i in 1:n
        if i == j
            Mbar[i, i] += logdiag[i] + kω[i] * Ĉ[i, i] - 2.0 * pω[i] * β[i] * m̂[i] + W * rω[i] * β[i]^2
            continue
        end
        Δ = ω[i] - ω[j]
        if abs(Δ) > 1.0e-5 * max(abs(ω[i]), abs(ω[j]), scale)
            K = (k[i] - k[j]) / Δ
            P = (p[i] - p[j]) / Δ
            R = (r[i] - r[j]) / Δ
        else
            K = 0.5 * (kω[i] + kω[j])
            P = 0.5 * (pω[i] + pω[j])
            R = 0.5 * (rω[i] + rω[j])
        end
        Mbar[i, j] += K * Ĉ[i, j] - P * (β[i] * m̂[j] + m̂[i] * β[j]) + W * R * β[i] * β[j]
    end
    return Mbar
end


"""
    diag_rotated(V, C)

`diag(V' * C * V)` without forming the product: `Σ_j (V'C)_kj V_jk`.
"""
diag_rotated(V, C) = vec(sum((V' * C) .* V', dims=2))


"""
    ou_data_term_dense(J, θ, γ, data, λ, ϵ_Σ)

`ou_data_term` through a matrix exponential and a Cholesky factorization per round (the
original formulation). Much slower, kept only as the reference `ou_data_term` is tested
against.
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