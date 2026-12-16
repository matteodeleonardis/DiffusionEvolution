"""
Reversible OU model with a full (symmetric positive-definite) diffusion matrix:

    dx = -MΓ(x - θ) dt + sqrt(2M) dw,     M = L L',   L = diag(s) (I + N),

with `s = exp(v)` and `N` strictly lower triangular. With `N = 0` this is the diagonal
model of learn_anisotropic.jl (`m = s²`, i.e. `u = 2v`), so a diagonal fit is an exact
warm start. The stationary distribution is still `N(θ, Γ⁻¹)` for any `M` (Lyapunov:
`MΓΓ⁻¹ + Γ⁻¹ΓM = 2M`), so contacts are read off `Γ` exactly as before. What a full `M`
adds is first-order correlations in the transient distribution, `Σ(t) ≈ 2tM`, which the
diagonal model cannot produce (it gets them only at O(t²) through `Γ`).

Parameter vector: `[x_J (n_couplings(d)); θ (d); v (d); n (d(d-1)/2)]`, with `n` the
strictly-lower entries of `N` in column-major order.

Kernel: with `A = L'ΓL = VΞV'` (symmetric),

    Λ^t  = L V e^{-tΞ} V' L^{-1}
    Σ(t) = L V Ξ^{-1}(I - e^{-2tΞ}) V' L'   ( = (I - Λ^{2t}) Γ^{-1} )

Penalty: `prior_γ Σ_i (2 v_i - u_center)² / d` (the diagonal model's u prior on
`u = 2v`) plus `prior_N ‖N‖²_F / d`, which keeps `M` close to diagonal unless the data
want correlated noise. Both vanish at the warm start's `N = 0` contribution, so the warm
start reproduces the diagonal objective exactly.
"""

"Bound on `v = log s`: `|2v| ≤ ANISO_U_BOUND`, as for the diagonal model."
const FULLNOISE_V_BOUND = ANISO_U_BOUND / 2

n_offdiag(d::Int) = div(d * (d - 1), 2)
npars_full(d::Int) = npars(d) + d + n_offdiag(d)
full_v_range(d::Int) = (npars(d) + 1):(npars(d) + d)
full_n_range(d::Int) = (npars(d) + d + 1):npars_full(d)

"Indices of `[n; 0]` filling a d×d matrix column-major: the strictly-lower entries of N."
function lower_index_map(d::Int)
    idx = fill(n_offdiag(d) + 1, d * d)
    k = 0
    for j in 1:d, i in j+1:d
        k += 1
        idx[(j - 1) * d + i] = k
    end
    return idx
end

"`N` (strictly lower) from its packed entries; Zygote-differentiable."
function full_N(n::AbstractVector, d::Int)
    d == 1 && return zeros(1, 1)
    idx = Zygote.ignore(() -> lower_index_map(d))
    return reshape(vcat(n, zero(eltype(n)))[idx], d, d)
end

"The factor `L = diag(exp(v)) (I + N)` of `M = L L'`; Zygote-differentiable."
function full_L(x::AbstractVector, d::Int)
    s = exp.(clamp.(x[full_v_range(d)], -FULLNOISE_V_BOUND, FULLNOISE_V_BOUND))
    return s .* (Matrix{Float64}(I, d, d) .+ full_N(x[full_n_range(d)], d))
end

full_M(x::AbstractVector, d::Int) = (L = full_L(x, d); L * L')

"Exact warm start from a diagonal fit `x_an = [x_J; θ; u]`: `v = u/2`, `N = 0`."
function full_x_from_aniso(x_an::AbstractVector, d::Int)
    @assert length(x_an) == npars_aniso(d)
    return vcat(x_an[1:npars(d)], x_an[aniso_u_range(d)] ./ 2, zeros(n_offdiag(d)))
end

"Rates `ξ`: eigenvalues of `A = L'ΓL`, i.e. of `MΓ`."
full_rates(J::AbstractMatrix, L::AbstractMatrix) = eigvals(Symmetric(L' * J * L))


"""
    full_kernel(J, L, τ)

`(Λ, Σ0)` over a time `τ` for `M = L L'` (unregularised `Σ0`).
"""
function full_kernel(J::AbstractMatrix, L::AbstractMatrix, τ::Real)
    A = L' * Matrix{Float64}(J) * L
    E = eigen(Symmetric(0.5 .* (A .+ A')))
    V, ξ = E.vectors, E.values
    e = exp.(-τ .* ξ)
    gv = [2.0 * τ * first(phi_and_derivative(2.0 * τ * x)) for x in ξ]
    Li = inv(LowerTriangular(Matrix{Float64}(L)))
    Λ = L * (V * (e .* V')) * Li
    Σ0 = L * (V * (gv .* V')) * L'
    return Λ, 0.5 .* (Σ0 .+ Σ0')
end


"""
    full_data_term(J, θ, L, data, λ, ϵ_Σ)

Data term of the full-noise model in the normalisation of `ou_data_term` /
`aniso_data_term` (equal to `aniso_data_term(J, θ, m, …)` when `L = diag(sqrt(m))`),
with an analytic adjoint.
"""
full_data_term(J, θ, L, data::Data, λ::Float64, ϵ_Σ::Float64) =
    first(full_data_term_eval(J, θ, L, data, λ, ϵ_Σ; grad=false))

Zygote.@adjoint function full_data_term(J, θ, L, data::Data, λ::Float64, ϵ_Σ::Float64)
    ll, g = full_data_term_eval(J, θ, L, data, λ, ϵ_Σ; grad=true)
    return ll, Δ -> (Δ .* g.J, Δ .* g.θ, Δ .* g.L, nothing, nothing, nothing)
end

"""
    full_data_term_eval(J, θ, L, data, λ, ϵ_Σ; grad)

Per round, as in `aniso_data_term_eval`, the adjoints of `Λ` (`Λ̄`) and of `Σ0` (`Q`)
are pushed through `Λ = L F L⁻¹`, `Σ0 = L G L'`:

    F̄ = L' Λ̄ L^{-T},   Ḡ = L' Q L,   L̄ += Λ̄ (L⁻¹Λ)' - Λ' Λ̄ L^{-T} + 2 Q L G,

then `F = f(A)`, `G = g(A)` give `Ā` by the Daleckii–Krein rule and `A = L'ΓL` gives
`Γ̄ = L Ā L'`, `L̄ += 2 Γ L Ā`.
"""
function full_data_term_eval(J, θ, L, data::Data, λ::Float64, ϵ_Σ::Float64; grad::Bool)

    d = data.d
    Γ = 0.5 .* (Matrix{Float64}(J) .+ Matrix{Float64}(J)')
    Lm = Matrix{Float64}(L)
    Li = Matrix(inv(LowerTriangular(Lm)))
    A = Lm' * Γ * Lm
    A = 0.5 .* (A .+ A')
    E = eigen(Symmetric(A))
    V, ξ = E.vectors, E.values
    b = Vector{Float64}(θ) .- data.x0
    c = λ + ϵ_Σ

    ll = 0.0
    Abar = grad ? zeros(d, d) : nothing
    θbar = grad ? zeros(d) : nothing
    Lbar = grad ? zeros(d, d) : nothing
    e = similar(ξ); gv = similar(ξ); gp = similar(ξ)

    for t in eachindex(data.round)
        s = data.stats[t]
        τ = Float64(data.time[t])
        @inbounds for k in eachindex(ξ)
            e[k] = exp(-τ * ξ[k])
            φ, φ′ = phi_and_derivative(2.0 * τ * ξ[k])
            gv[k] = 2.0 * τ * φ
            gp[k] = (2.0 * τ)^2 * φ′
        end
        F = V * (e .* V')
        G = V * (gv .* V')
        Λ = Lm * F * Li
        Σ0 = Lm * G * Lm'
        Σ0 = 0.5 .* (Σ0 .+ Σ0')
        Σ = (1.0 - λ) .* Σ0
        @inbounds for i in 1:d
            Σ[i, i] += c
        end
        C = cholesky(Symmetric(Σ))
        a = b .- Λ * b
        S = s.C .- s.m * a' .- a * s.m' .+ s.wsum .* (a * a')
        iΣ = inv(C)
        ll += (logdet(C) + sum(iΣ .* S) + d * log2pi) / d
        grad || continue

        GΣ = (iΣ .- iΣ * S * iΣ) ./ d
        abar = (2.0 / d) .* (iΣ * (s.wsum .* a .- s.m))
        Λbar = -abar * b'
        θbar .+= abar .- Λ' * abar
        Q = (1.0 - λ) .* 0.5 .* (GΣ .+ GΣ')

        Fbar = Lm' * Λbar * Li'
        Gbar = Lm' * Q * Lm
        scale = τ > 0 ? 1.0 / τ : 1.0
        LF = loewner(e, -τ .* e, ξ, scale)
        LG = loewner(gv, gp, ξ, scale)
        Ab = V * (LF .* (V' * Fbar * V) .+ LG .* (V' * Gbar * V)) * V'
        Abar .+= 0.5 .* (Ab .+ Ab')
        Lbar .+= Λbar * (Li * Λ)' .- Λ' * Λbar * Li' .+ 2.0 .* (Q * Lm * G)
    end
    grad || return ll, nothing

    Γbar = Lm * Abar * Lm'
    Lbar .+= 2.0 .* (Γ * Lm * Abar)
    return ll, (J=0.5 .* (Γbar .+ Γbar'), θ=θbar, L=LowerTriangular(Lbar) |> Matrix)
end


"""
    full_objective_terms(x, data, λ, prior_J, prior_theta, prior_γ, prior_N, ϵ_J, ϵ_Σ; u_center=0)

`(data, prior_J, prior_theta, prior_gamma, prior_N, total)` of the full-noise model.
"""
function full_objective_terms(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, prior_N::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    u_center::Real=0.0)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    v = x[full_v_range(d)]
    n = x[full_n_range(d)]
    dt = full_data_term(J, θ, full_L(x, d), data, λ, ϵ_Σ)
    pJ = prior_J > 0.0 ? prior_J * sum(abs2, J) / d^2 : 0.0
    pθ = prior_theta > 0.0 ? prior_theta * sum(abs2, θ) / d : 0.0
    pγ = prior_γ > 0.0 ? prior_γ * sum(abs2, 2 .* v .- u_center) / d : 0.0
    pN = prior_N > 0.0 ? prior_N * sum(abs2, n) / d : 0.0
    return (data=dt, prior_J=pJ, prior_theta=pθ, prior_gamma=pγ, prior_N=pN,
        total=dt + pJ + pθ + pγ + pN)
end

function log_likelihood_full(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, prior_N::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    u_center::Real=0.0)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    ll = full_data_term(J, θ, full_L(x, d), data, λ, ϵ_Σ)
    prior_J > 0.0 && (ll += prior_J * sum(abs2, J) / d^2)
    prior_theta > 0.0 && (ll += prior_theta * sum(abs2, θ) / d)
    prior_γ > 0.0 && (ll += prior_γ * sum(abs2, 2 .* x[full_v_range(d)] .- u_center) / d)
    prior_N > 0.0 && (ll += prior_N * sum(abs2, x[full_n_range(d)]) / d)
    return ll
end

function optim_wrapper_full(x::AbstractVector, g::AbstractVector, data::Data, λ::Float64,
    prior_J::Float64, prior_theta::Float64, prior_γ::Float64, prior_N::Float64, ϵ_J::Float64,
    ϵ_Σ::Float64; u_center::Real=0.0)

    ll = 0.0
    gs = Zygote.gradient(x) do par
        ll = log_likelihood_full(par, data, λ, prior_J, prior_theta, prior_γ, prior_N, ϵ_J, ϵ_Σ;
            u_center=u_center)
    end
    g .= gs[1]
    return ll
end

"Max relative discrepancy between the analytic gradient and central differences on `idx`."
function check_full_gradient(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, prior_N::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    idx=collect(eachindex(x)), h::Float64=1.0e-6, u_center::Real=0.0)

    g = zeros(length(x))
    optim_wrapper_full(x, g, data, λ, prior_J, prior_theta, prior_γ, prior_N, ϵ_J, ϵ_Σ; u_center=u_center)
    f(z) = log_likelihood_full(z, data, λ, prior_J, prior_theta, prior_γ, prior_N, ϵ_J, ϵ_Σ; u_center=u_center)
    num = map(idx) do i
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        (f(xp) - f(xm)) / (2h)
    end
    ana = g[idx]
    scale = max(maximum(abs, ana), maximum(abs, num), eps())
    return (max_rel=maximum(abs, ana .- num) / scale, analytic=ana, numeric=num, idx=idx)
end


"""
    learn_full_optim(data, x_init; lambda, prior_J, prior_theta, prior_gamma, prior_N,
                     epsilon_J, epsilon_sigma, u_center, iterations, checkpoint, ...)

L-BFGS fit of `[x_J; θ; v; n]`, same optimizer, stopping rule and checkpoint format as
`learn_aniso_optim`. The trace `gamma` column is the geometric mean of `diag(M)`.
"""
function learn_full_optim(data::Data, x_init::AbstractVector; alg=Optim.LBFGS(),
    lambda=0.0, prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, prior_N=0.0, epsilon_J=0.0,
    epsilon_sigma=0.0, iterations::Int=5000, checkpoint=nothing, checkpoint_every::Real=600.0,
    trace_every::Int=1, u_center::Real=0.0, stop_tol...)

    d = data.d
    @assert length(x_init) == npars_full(d)
    x_init = Vector{Float64}(x_init)
    n_evals = Ref(0)
    bound_evals = Ref(0)

    function fg!(F, G, x)
        n_evals[] += 1
        any(v -> abs(v) >= FULLNOISE_V_BOUND, x[full_v_range(d)]) && (bound_evals[] += 1)
        if G !== nothing
            return optim_wrapper_full(x, G, data, lambda, prior_J, prior_theta, prior_gamma, prior_N,
                epsilon_J, epsilon_sigma; u_center=u_center)
        elseif F !== nothing
            return log_likelihood_full(x, data, lambda, prior_J, prior_theta, prior_gamma, prior_N,
                epsilon_J, epsilon_sigma; u_center=u_center)
        end
        return 0.0
    end

    ck_key = (kind=:fullnoise, d=d, lambda=lambda, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, prior_N=prior_N, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma,
        v_bound=FULLNOISE_V_BOUND, u_center=Float64(u_center), n_restarts=1)
    ck = load_checkpoint(checkpoint, x_init, ck_key)
    resume = !isnothing(ck) && !isnothing(ck["current_x"])
    xs, it0 = resume ? (copy(ck["current_x"]), ck["current_iter"]) : (copy(x_init), 0)
    resume && println("resuming from checkpoint at iteration $it0")
    trace = isnothing(ck) ? NamedTuple[] : collect(NamedTuple, get(ck, "trace", NamedTuple[]))
    save_ck(x, it) = save_checkpoint(checkpoint; key=ck_key, x_init=x_init, done_r=NamedTuple[],
        done_x=Vector{Float64}[], current_x=x, current_iter=it, trace=trace)
    gamma_of(x) = exp(sum(log, diag(full_M(x, d))) / d)

    res, it_tot = optimize_checkpointed(fg!, xs, alg; iterations=iterations, it_done=it0,
        save=isnothing(checkpoint) ? nothing : save_ck, every=checkpoint_every,
        trace=trace, gamma_of=gamma_of, trace_extra=(restart=1,), trace_every=trace_every,
        stop_tol...)
    if !isnothing(checkpoint)
        r = (factor=1.0, gamma_init=gamma_of(x_init), objective=Optim.minimum(res),
            gamma_final=gamma_of(Optim.minimizer(res)), converged=Optim.converged(res), iterations=it_tot)
        save_checkpoint(checkpoint; key=ck_key, x_init=x_init, done_r=[r],
            done_x=[copy(Optim.minimizer(res))], current_x=nothing, current_iter=0, trace=trace)
    end
    return res, (x_init=x_init, iterations=it_tot, trace=trace, n_evals=n_evals[],
        bound_evals=bound_evals[], resumed_at=resume ? (restart=1, iteration=it0) : nothing)
end


# ---- variant likelihoods / transitions for rand_seq_analysis -------------------------

is_fullnoise_settings(settings) = hasproperty(settings, :model) && settings.model === :fullnoise

"Per-dimension log-density of the round-`t` variants under the propagator from `data.x0`."
function log_likelihood_variants_full(x::AbstractVector, data::Data, t::Int, λ::Float64,
    ϵ_J::Float64, ϵ_Σ::Float64)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    Λ, Σ0 = full_kernel(J, full_L(x, d), data.time[t])
    μ = θ .+ Λ * (data.x0 .- θ)
    C = cholesky(Symmetric(aniso_regularize(Σ0, λ, ϵ_Σ)))
    xμ = data.round[t].x .- μ
    lls = -0.5 * (logdet(C) + d * log2pi) .- 0.5 .* vec(sum(xμ .* (C \ xμ), dims=1))
    return lls ./ d
end

"Max over the parents at `t_parent` of the per-dimension transition log-density."
function transition_probability_full(x::AbstractVector, data_parent::Data, data_child::Data, child,
    t_parent::Int, t_child::Int, λ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; prior::Bool=false)

    d = data_parent.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    Λ, Σ0 = full_kernel(J, full_L(x, d), data_child.time[t_child] - data_parent.time[t_parent])
    C = cholesky(Symmetric(aniso_regularize(Σ0, λ, ϵ_Σ)))
    max_logp = max_transition_logdensity(C, Λ, θ, data_parent.round[t_parent].x,
        data_parent.round[t_parent].w, data_child.round[t_child].x[:, child]; prior=prior)
    max_logp ./= d
    @assert all(isfinite, max_logp)
    return max_logp
end
