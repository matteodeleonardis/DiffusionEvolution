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

        
function compute_J(x::Pars, d::Int, ϵ::Float64)

    m = [get_Jparameter(x, i, j,d) for i in 1:d, j in 1:d]
    J = m * m'

    return J + ϵ*I(d)
end


function compute_theta(x::Pars, d::Int)

    θ = [get_Hparameter(x, i, d) for i in 1:d]

    return θ
end


function compute_lambda(J, γ::Float64, t)

    return exp(-γ*t*J)
end


function compute_mu(x0::Vector{Float64}, Λt, θ::Vector{Float64}, d::Int)

    return Λt*x0 .+ (I(d)-Λt)*θ  
end


function compute_sigma(J, Λt, d::Int)

    C = cholesky(J)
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