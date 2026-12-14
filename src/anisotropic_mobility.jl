"""
Anisotropic *mobility* for the latent OU model (Einstein form).

This is the extension of `anisotropic_noise.pdf`: the scalar rate `γ` of

    dx = -γJ(x - θ)dt + sqrt(2γ) dw

is promoted to a diagonal mobility matrix `M = diag(m_1,…,m_d)`,

    dx = -MJ(x - θ)dt + sqrt(2M) dw.                                        (Einstein)

This is the *only* anisotropy that leaves the stationary law equal to `N(θ, J^{-1})`:
with drift `B = MJ` and diffusion `D = M`, the Lyapunov equation `BC + CB' = 2D` is
solved by `C = J^{-1}` for every `M`, detailed balance holds, and the induced Potts
parameters `J`, `h` are untouched. The submitted model is `M = γI`.

Contrast with `anisotropic_diffusion.jl`, which keeps the drift `γJ` and makes the
*diffusion* anisotropic (case (A) of the note): there the stationary precision stops
being `J`, the contact prediction changes, and detailed balance is lost. Here nothing
downstream of the fit changes — only how fast each PCA direction relaxes.

Transition kernel. With `Λ^t = exp(-t M J)` (not symmetric) and

    A := M^{1/2} J M^{1/2} = V Ξ V'   (symmetric positive definite),                (A)

no non-symmetric eigendecomposition is needed:

    Λ^t  = M^{1/2} V e^{-tΞ} V' M^{-1/2}
    Σ(t) = M^{1/2} V Ξ^{-1}(I - e^{-2tΞ}) V' M^{1/2}
    μ(t) = Λ^t x0 + (I - Λ^t)θ

which reduce to `compute_lambda` / `compute_sigma` at `M = γI` (the `M^{1/2}` prefactors
contribute the γ that cancels the γ inside Ξ). Same cost, same symmetric eigensolver.

Parametrisation (option 2 of §5 of the note): `m_i = γ0 exp(2 u_i)` with `γ0` the
isotropic fit, penalised by `prior_noise Σ_i u_i^2 / d`. `u = 0` is the isotropic model
exactly — so the warm start reproduces the existing objective value to machine precision
— positivity needs no clipping, and `prior_noise → ∞` recovers the submitted fit. The
likelihood depends on `γ` and the noise scale `S` only through `M = γS^2`, so `M` is
parametrised directly and no flat direction is left.

`fit_mobility` fits `u` with `J` and `θ` frozen at the isotropic optimum (the warm-started
diagnostic of §6: the start is a stationary point of the restriction `M ∝ I`, so the
initial gradient lives entirely in the anisotropy directions). `aniso_cost` returns an
analytic gradient — the Daleckii–Krein (Loewner) rule applied to `A`, as in
`ou_data_term_eval`, so a degenerate spectrum is harmless — which
`check_mobility_gradient` compares against finite differences.
"""

"""
    MobilityRound(t, mean, cov; w=1.0)

One round as the Gaussian data term sees it: time `t`, weighted mean and covariance of
the latent coordinates, and `w = Σ_n w_n` (1 for the per-round normalised weights of the
fit). The data enters the objective only through these, since

    Σ_n w_n (x_n - μ)(x_n - μ)' = w (cov + Δ Δ'),   Δ = mean - μ.
"""
struct MobilityRound
    t::Int
    mean::Vector{Float64}
    cov::Matrix{Float64}
    w::Float64
end

MobilityRound(t::Integer, mean::AbstractVector, cov::AbstractMatrix; w::Real=1.0) =
    MobilityRound(Int(t), Vector{Float64}(mean), Matrix{Float64}(cov), Float64(w))


"""
    mobility_from_u(u, γ0)

`m_i = γ0 exp(2 u_i)`; `u = 0` is the isotropic model.
"""
mobility_from_u(u::AbstractVector, γ0::Real) = γ0 .* exp.(2.0 .* u)

"""
    u_from_mobility(m, γ0)

Inverse of `mobility_from_u`.
"""
u_from_mobility(m::AbstractVector, γ0::Real) = 0.5 .* log.(m ./ γ0)


"""
    aniso_moments(m, J, θ, x0, t)

`μ(t)`, `Σ(t)` (before the `(1-λ)Σ + (λ+ϵ)I` floor) and `Λ^t` of the anisotropic model,
by Eq. (A) above. `m` is the diagonal of the mobility, `J` the (symmetric, positive
definite) coupling matrix. At `m = γ*ones(d)` this reproduces `compute_lambda` and
`compute_sigma` to rounding.
"""
function aniso_moments(m::AbstractVector, J::AbstractMatrix, θ::AbstractVector,
    x0::AbstractVector, t::Real)

    ws = mobility_workspace(m, J, t)
    Λ = ws.Λ
    μ = x0 .+ (I - Λ) * (θ .- x0)
    return μ, ws.Σ0, Λ
end


# φ(z) = (1 - e^{-z})/z, stable at small |z|; `phi_and_derivative` lives in parameters.jl
_phi(z::Float64) = first(phi_and_derivative(z))


"""
    mobility_workspace(m, J, t)

Everything one round needs from `(m, J, t)`: the eigendecomposition of
`A = M^{1/2} J M^{1/2}`, the matrix functions `f(A) = e^{-tA}` and
`g(A) = A^{-1}(I - e^{-2tA})`, and `Λ^t`, `Σ(t)` built from them. Shared by the value and
the gradient so that the eigensolve happens once.
"""
function mobility_workspace(m::AbstractVector, J::AbstractMatrix, t::Real)

    sm = sqrt.(m)
    A = Symmetric((sm .* Matrix(J)) .* sm')
    E = eigen(A)
    V, ξ = E.vectors, E.values
    e = exp.(-t .* ξ)
    # g(ξ) = (1 - e^{-2tξ})/ξ = 2t φ(2tξ), and g'(ξ) = (2t)^2 φ'(2tξ)
    gv = similar(ξ)
    gp = similar(ξ)
    for i in eachindex(ξ)
        φ, φ′ = phi_and_derivative(2.0 * t * ξ[i])
        gv[i] = 2.0 * t * φ
        gp[i] = (2.0 * t)^2 * φ′
    end
    Fm = V * Diagonal(e) * V'
    GA = V * Diagonal(gv) * V'
    Λ = (sm .* Fm) ./ sm'
    Σ0 = (sm .* GA) .* sm'
    Σ0 = 0.5 .* (Σ0 .+ Σ0')
    return (; sm, A=Matrix(A), V, ξ, e, gv, gp, Fm, GA, Λ, Σ0)
end


"""
    loewner(vals, derivs, ξ, scale)

The Loewner matrix `F_ij = (f(ξ_i) - f(ξ_j))/(ξ_i - ξ_j)` of a scalar function given by
its values and derivatives on the spectrum, with the mean of the two derivatives where
the eigenvalues are too close for the divided difference. `scale` is the scale on which
the function varies (`1/t` here). Same device as `accumulate_loewner!`.
"""
function loewner(vals::Vector{Float64}, derivs::Vector{Float64}, ξ::Vector{Float64},
    scale::Float64)

    n = length(ξ)
    L = Matrix{Float64}(undef, n, n)
    @inbounds for j in 1:n, i in 1:n
        Δ = ξ[i] - ξ[j]
        if i != j && abs(Δ) > 1.0e-5 * max(abs(ξ[i]), abs(ξ[j]), scale)
            L[i, j] = (vals[i] - vals[j]) / Δ
        else
            L[i, j] = 0.5 * (derivs[i] + derivs[j])
        end
    end
    return L
end


"""
    aniso_cost(m, J, θ, x0, rounds; λ, ϵ, grad=false)

Data part of the objective of the anisotropic model,

    Σ_t [ w_t (log det Σ_t + d log 2π) + tr(Σ_t^{-1} S_t) ] / d,
    Σ_t = (1-λ) Σ(t) + (λ+ϵ) I,   S_t = w_t (cov_t + Δ_t Δ_t'),  Δ_t = mean_t - μ(t),

in the normalisation of `ou_data_term` (so at `m = γ*ones(d)` it equals
`ou_data_term(J, θ, γ, …)` on the same rounds). With `grad = true` it also returns
`∂/∂m`.

The gradient is analytic. Writing `Λ^t = M^{1/2} f(A) M^{-1/2}` and
`Σ(t) = M^{1/2} g(A) M^{1/2}` with `A = M^{1/2} J M^{1/2}`, the adjoints of `f` and `g`
are the Daleckii–Krein rule `Ā = V (L ∘ (V' X V)) V'` with `L` the Loewner matrix
(`loewner`); `m` then enters both through `A` and through the two `M^{1/2}` prefactors,
each of which contributes a diagonal term. Differentiating `eigen` directly is avoided
for the same reason as in `ou_data_term_eval`: its reverse pass carries `1/(ξ_i - ξ_j)`.
"""
function aniso_cost(m::AbstractVector, J::AbstractMatrix, θ::AbstractVector,
    x0::AbstractVector, rounds::Vector{MobilityRound}; λ::Float64, ϵ::Float64,
    grad::Bool=false)

    d = length(x0)
    b = θ .- x0
    val = 0.0
    gm = grad ? zeros(d) : nothing

    for r in rounds
        ws = mobility_workspace(m, J, r.t)
        Σ = (1.0 - λ) .* ws.Σ0 + (λ + ϵ) * I
        C = cholesky(Symmetric(Σ))
        iΣ = inv(C)
        logdetΣ = 2.0 * sum(log, diag(C.U))

        a = b .- ws.Λ * b                      # μ - x0
        Δ = (r.mean .- x0) .- a
        S = r.w .* (r.cov .+ Δ * Δ')
        val += (r.w * (logdetΣ + d * log2pi) + sum(iΣ .* S)) / d
        grad || continue

        # ∂L/∂Σ, ∂L/∂Δ, ∂L/∂Λ
        G = (r.w .* iΣ .- iΣ * S * iΣ) ./ d
        gΔ = (2.0 * r.w / d) .* (iΣ * Δ)
        P = gΔ * b'                            # ∂L/∂Λ  (a = (I-Λ)b)
        Q = (1.0 - λ) .* G                     # ∂L/∂Σ(t)

        # adjoint of A through f(A) (inside Λ) and g(A) (inside Σ)
        sm = ws.sm
        XF = (sm .* P) ./ sm'
        XG = (sm .* Q) .* sm'
        scale = r.t > 0 ? 1.0 / r.t : 1.0
        LF = loewner(ws.e, -r.t .* ws.e, ws.ξ, scale)
        LG = loewner(ws.gv, ws.gp, ws.ξ, scale)
        Ā = ws.V * (LF .* (ws.V' * XF * ws.V) .+ LG .* (ws.V' * XG * ws.V)) * ws.V'
        Ā = 0.5 .* (Ā .+ Ā')

        # the three places M^{1/2} appears: Λ = Sm f Sm^{-1}, Σ = Sm g Sm, A = Sm J Sm
        PΛ = P .* ws.Λ
        dsm = (vec(sum(PΛ, dims=2)) .- vec(sum(PΛ, dims=1))) ./ sm
        dsm .+= 2.0 .* vec(sum(Q .* ws.Σ0, dims=2)) ./ sm
        dsm .+= 2.0 .* vec(sum(Ā .* ws.A, dims=2)) ./ sm
        gm .+= dsm ./ (2.0 .* sm)              # dm = 2 sm dsm
    end

    return grad ? (val, gm) : (val, nothing)
end


"""
    aniso_objective(u, J, θ, x0, rounds, γ0; λ, ϵ, prior_noise, grad=false)

`aniso_cost` in the `u` parametrisation plus the penalty `prior_noise Σ_i u_i^2 / d`,
and its gradient in `u` (`∂m_i/∂u_i = 2 m_i`). This is the quantity `fit_mobility`
minimises; `u = 0` gives the isotropic objective.
"""
function aniso_objective(u::AbstractVector, J::AbstractMatrix, θ::AbstractVector,
    x0::AbstractVector, rounds::Vector{MobilityRound}, γ0::Float64; λ::Float64,
    ϵ::Float64, prior_noise::Float64=0.0, grad::Bool=false)

    d = length(x0)
    m = mobility_from_u(u, γ0)
    val, gm = aniso_cost(m, J, θ, x0, rounds; λ=λ, ϵ=ϵ, grad=grad)
    val += prior_noise * sum(abs2, u) / d
    grad || return val, nothing
    gu = (2.0 .* m) .* gm .+ (2.0 * prior_noise / d) .* u
    return val, gu
end


"""
    fit_mobility(J, θ, x0, rounds, γ0; λ, ϵ, prior_noise=0.0, iterations=200, verbose=false)

Warm-started fit of the anisotropic mobility: `u` is optimised by L-BFGS from `u = 0`
(the isotropic optimum) with `J` and `θ` held at their isotropic values. Returns
`(m, u, f0, f1, g0, res)`: the fitted mobility, its `u`, the objective at the warm start
and at the optimum, the gradient at the warm start (the anisotropy signal of §6 of the
note — if it is negligible the extra parameters buy nothing), and the `Optim` result.

Freezing `J` and `θ` is the cheap diagnostic, not the final fit: it answers "does the
anisotropy of the noise alone improve the fit, and does it keep the model's ability to
tell data from random controls", without retraining anything.
"""
function fit_mobility(J::AbstractMatrix, θ::AbstractVector, x0::AbstractVector,
    rounds::Vector{MobilityRound}, γ0::Float64; λ::Float64, ϵ::Float64,
    prior_noise::Float64=0.0, iterations::Int=200, verbose::Bool=false)

    d = length(x0)
    f(u) = first(aniso_objective(u, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ,
                                 prior_noise=prior_noise, grad=false))
    function fg!(F, G, u)
        v, g = aniso_objective(u, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ,
                               prior_noise=prior_noise, grad=G !== nothing)
        G === nothing || (G .= g)
        return v
    end

    u0 = zeros(d)
    f0, g0 = aniso_objective(u0, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ,
                             prior_noise=prior_noise, grad=true)
    res = Optim.optimize(NLSolversBase.only_fg!(fg!), u0, Optim.LBFGS(),
                         Optim.Options(iterations=iterations, show_trace=verbose))
    u = Optim.minimizer(res)
    return (m=mobility_from_u(u, γ0), u=u, f0=f0, f1=Optim.minimum(res), g0=g0, res=res)
end


"""
    check_mobility_gradient(J, θ, x0, rounds, γ0; λ, ϵ, u=zeros, h=1e-6)

Maximum relative discrepancy between the analytic gradient of `aniso_objective` and a
central finite difference, over a few random coordinates. Returns
`(max_rel, analytic, numeric, idx)`.
"""
function check_mobility_gradient(J::AbstractMatrix, θ::AbstractVector, x0::AbstractVector,
    rounds::Vector{MobilityRound}, γ0::Float64; λ::Float64, ϵ::Float64,
    prior_noise::Float64=0.0, u::AbstractVector=zeros(length(x0)), h::Float64=1.0e-6,
    n::Int=min(8, length(x0)), rng=Random.GLOBAL_RNG)

    d = length(x0)
    _, g = aniso_objective(u, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ,
                           prior_noise=prior_noise, grad=true)
    idx = n >= d ? collect(1:d) : sort(randperm(rng, d)[1:n])
    num = zeros(length(idx))
    for (k, i) in enumerate(idx)
        up = copy(u); up[i] += h
        um = copy(u); um[i] -= h
        fp = first(aniso_objective(up, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ, prior_noise=prior_noise))
        fm = first(aniso_objective(um, J, θ, x0, rounds, γ0; λ=λ, ϵ=ϵ, prior_noise=prior_noise))
        num[k] = (fp - fm) / (2h)
    end
    ana = g[idx]
    scale = max(maximum(abs, ana), maximum(abs, num), eps())
    return (max_rel=maximum(abs, ana .- num) / scale, analytic=ana, numeric=num, idx=idx)
end
