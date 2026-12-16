"""
Full fit of the anisotropic reversible OU model (runbook "Anisotropic noise via a
diagonal M", rev. 2):

    dx = -MΓ(x - θ) dt + sqrt(2M) dw,     M = diag(m_1, …, m_d),  m_i = exp(u_i).

`Γ` is the coupling matrix called `J` everywhere else in the code (`J = F F' + ϵ_J I`,
with `F` the upper-triangular factor built by `upper_factor_matrix`; the diffusion matrix
is always called `m`/`M` here and the factor of `Γ` is never named, which avoids the name
clash flagged in §2 of the runbook).

Parameter vector: `[x_J (n_couplings(d)); θ (d); u (d)]`, i.e. the isotropic layout with
the single γ slot replaced by the `d` log-mobilities `u`. The isotropic model is
`u .= log(γ0)`, at which every quantity here reduces to the isotropic one: the data term
equals `ou_data_term(J, θ, γ0, …)` and the penalty `prior_γ Σ_i u_i² / d` equals
`prior_γ (log γ0)²`, so the warm start reproduces the stored isotropic objective.

Kernel (§0.3): with `A = M^{1/2} Γ M^{1/2} = V Ξ V'` (symmetric, eigendecomposed once per
objective evaluation and shared by every round),

    Λ^t  = M^{1/2} V e^{-tΞ} V' M^{-1/2}
    Σ(t) = M^{1/2} V Ξ^{-1}(I - e^{-2tΞ}) V' M^{1/2}  ( = (I - Λ^{2t}) Γ^{-1} )
    μ(t) = Λ^t x0 + (I - Λ^t) θ

The gradient is analytic (Daleckii–Krein on `A`, as in `ou_data_term_eval` and
`aniso_cost`), so near-degenerate spectra of `A` are harmless; Zygote only differentiates
the cheap outer layer (`compute_J`, the clamp/exp of `u`, the priors).

The isotropic code path is not touched: everything here is new and only used when the
anisotropic model is asked for.
"""

"Bound on the log-mobilities: `m = exp(clamp(u, -U_BOUND, U_BOUND))` (§1.2)."
const ANISO_U_BOUND = 10.0

npars_aniso(d::Int) = npars(d) + d

"Indices of `u` in the anisotropic parameter vector."
aniso_u_range(d::Int) = (npars(d) + 1):(npars(d) + d)

aniso_u(x::AbstractVector, d::Int) = x[aniso_u_range(d)]

"`m = exp(clamp(u, -B, B))`."
mobility_from_logm(u::AbstractVector) = exp.(clamp.(u, -ANISO_U_BOUND, ANISO_U_BOUND))

aniso_mobility(x::AbstractVector, d::Int) = mobility_from_logm(aniso_u(x, d))

"Number of `u_i` at (or beyond) the clamp."
aniso_bound_hits(u::AbstractVector) = count(v -> abs(v) >= ANISO_U_BOUND, u)


"""
    aniso_x_from_isotropic(x_iso, d; gamma_param=:exp)

Warm start: the isotropic parameter vector with its γ slot replaced by
`u = log(γ0) * ones(d)` (§6.1).
"""
function aniso_x_from_isotropic(x_iso::AbstractVector, d::Int; gamma_param::Symbol=:exp)
    @assert length(x_iso) == npars_gamma(d) "not an isotropic parameter vector of dimension $d"
    γ0 = get_gamma(x_iso, d; param=gamma_param)
    return vcat(x_iso[1:npars(d)], fill(log(γ0), d))
end


"""
    aniso_rates(J, m)

Relaxation rates `ξ_k` (eigenvalues of `A = M^{1/2} J M^{1/2}`, i.e. the spectrum of `MJ`),
sorted ascending.
"""
function aniso_rates(J::AbstractMatrix, m::AbstractVector)
    sm = sqrt.(m)
    return eigvals(Symmetric((sm .* Matrix{Float64}(J)) .* sm'))
end


"""
    aniso_mode_counts(ξ, times)

`(saturated, frozen)`: number of modes with `ξ t_min > 5` (equilibrated at the first
observation, `m` unidentified from above) and with `ξ t_max < 0.1` (barely moved).
"""
aniso_mode_counts(ξ::AbstractVector, times) =
    (saturated=count(>(5.0), ξ .* minimum(times)), frozen=count(<(0.1), ξ .* maximum(times)))


"""
    aniso_data_term(J, θ, m, data, λ, ϵ_Σ)

Data part of the anisotropic objective, in the normalisation of `ou_data_term`:

    Σ_t [ log det Σ_t + d log 2π + Σ_s w_s (x_s - μ_t)' Σ_t^{-1} (x_s - μ_t) ] / d,
    Σ_t = (1-λ) Σ(t) + (λ + ϵ_Σ) I,

computed from the sufficient statistics `data.stats`. At `m = γ ones(d)` it equals
`ou_data_term(J, θ, γ, data, λ, ϵ_Σ)`.
"""
aniso_data_term(J, θ, m, data::Data, λ::Float64, ϵ_Σ::Float64) =
    first(aniso_data_term_eval(J, θ, m, data, λ, ϵ_Σ; grad=false))

Zygote.@adjoint function aniso_data_term(J, θ, m, data::Data, λ::Float64, ϵ_Σ::Float64)
    ll, g = aniso_data_term_eval(J, θ, m, data, λ, ϵ_Σ; grad=true)
    return ll, Δ -> (Δ .* g.J, Δ .* g.θ, Δ .* g.m, nothing, nothing, nothing)
end


"""
    aniso_data_term_eval(J, θ, m, data, λ, ϵ_Σ; grad)

Value of `aniso_data_term` and, with `grad = true`, its gradient `(J=, θ=, m=)`.

Per round, with `b = θ - x0`, `a = μ_t - x0 = (I - Λ) b` and the round statistics
`S = C - m̂ a' - a m̂' + W a a'` (`RoundStats`), the term is
`[log det Σ + tr(Σ^{-1} S) + d log 2π] / d`. Adjoints:

    Σ̄ = (Σ^{-1} - Σ^{-1} S Σ^{-1}) / d,     ā = (2/d) Σ^{-1}(W a - m̂),
    Λ̄ = -ā b',                              b̄ = (I - Λ)' ā,

then `Λ = D f(A) D^{-1}`, `Σ(t) = D g(A) D` (`D = M^{1/2}`) give the adjoint of `A` by the
Daleckii–Krein rule plus the diagonal terms of the two `D` prefactors, and
`A = D J D` gives `J̄ = D Ā D` and one more diagonal term.
"""
function aniso_data_term_eval(J, θ, m, data::Data, λ::Float64, ϵ_Σ::Float64; grad::Bool)

    d = data.d
    sm = sqrt.(Vector{Float64}(m))
    A = (sm .* Matrix{Float64}(J)) .* sm'
    A = 0.5 .* (A .+ A')
    E = eigen(Symmetric(A))
    V, ξ = E.vectors, E.values
    b = Vector{Float64}(θ) .- data.x0
    c = λ + ϵ_Σ

    ll = 0.0
    Abar = grad ? zeros(d, d) : nothing
    θbar = grad ? zeros(d) : nothing
    dsm = grad ? zeros(d) : nothing
    e = similar(ξ); gv = similar(ξ); gp = similar(ξ)

    for t in eachindex(data.round)
        s = data.stats[t]
        τ = Float64(data.time[t])
        @inbounds for k in eachindex(ξ)
            e[k] = exp(-τ * ξ[k])
            φ, φ′ = phi_and_derivative(2.0 * τ * ξ[k])
            gv[k] = 2.0 * τ * φ            # (1 - e^{-2τξ})/ξ
            gp[k] = (2.0 * τ)^2 * φ′       # its derivative in ξ
        end
        F = V * (e .* V')
        G = V * (gv .* V')
        Λ = (sm .* F) ./ sm'
        Σ0 = (sm .* G) .* sm'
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

        XF = (sm .* Λbar) ./ sm'
        XG = (sm .* Q) .* sm'
        scale = τ > 0 ? 1.0 / τ : 1.0
        LF = loewner(e, -τ .* e, ξ, scale)
        LG = loewner(gv, gp, ξ, scale)
        Ab = V * (LF .* (V' * XF * V) .+ LG .* (V' * XG * V)) * V'
        Abar .+= 0.5 .* (Ab .+ Ab')

        PΛ = Λbar .* Λ
        dsm .+= (vec(sum(PΛ, dims=2)) .- vec(sum(PΛ, dims=1)) .+
                 2.0 .* vec(sum(Q .* Σ0, dims=2))) ./ sm
    end
    grad || return ll, nothing

    dsm .+= 2.0 .* vec(sum(Abar .* A, dims=2)) ./ sm
    Jbar = (sm .* Abar) .* sm'
    Jbar = 0.5 .* (Jbar .+ Jbar')
    return ll, (J=Jbar, θ=θbar, m=dsm ./ (2.0 .* sm))
end


"""
    aniso_objective_terms(x, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ)

The objective split into its parts: `data` (the negative log-likelihood term),
`prior_J`, `prior_theta`, `prior_gamma` (= `prior_γ Σ (u_i - u_center)² / d`) and `total`.
"""
function aniso_objective_terms(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; u_center::Real=0.0)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    u = aniso_u(x, d)
    dt = aniso_data_term(J, θ, mobility_from_logm(u), data, λ, ϵ_Σ)
    pJ = prior_J > 0.0 ? prior_J * sum(abs2, J) / d^2 : 0.0
    pθ = prior_theta > 0.0 ? prior_theta * sum(abs2, θ) / d : 0.0
    pγ = prior_γ > 0.0 ? prior_γ * sum(abs2, u .- u_center) / d : 0.0
    return (data=dt, prior_J=pJ, prior_theta=pθ, prior_gamma=pγ, total=dt + pJ + pθ + pγ)
end


"""
    isotropic_objective_terms(x, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; gamma_param=:exp)

Same split for an isotropic parameter vector (`log_likelihood_gamma`).
"""
function isotropic_objective_terms(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; gamma_param::Symbol=:exp)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    γ = get_gamma(x, d; param=gamma_param)
    dt = ou_data_term(J, θ, γ, data, λ, ϵ_Σ)
    pJ = prior_J > 0.0 ? prior_J * sum(abs2, J) / d^2 : 0.0
    pθ = prior_theta > 0.0 ? prior_theta * sum(abs2, θ) / d : 0.0
    pγ = gamma_prior_term(x, d, prior_γ, gamma_param)
    return (data=dt, prior_J=pJ, prior_theta=pθ, prior_gamma=pγ, total=dt + pJ + pθ + pγ)
end


"""
    log_likelihood_aniso(x, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ)

Objective of the anisotropic model: `aniso_data_term` plus the isotropic priors on `J`
and `θ` (unchanged) and `prior_γ Σ_i (u_i - u_center)² / d`. With the default
`u_center = 0` this replaces `prior_γ (log γ)²` (§3) and is exact at the warm start; with
`u_center = log γ0` the prior is centred on the isotropic mobility, so modes the data
cannot pin down (saturated or frozen) stay at γ0 instead of drifting towards m = 1.
"""
function log_likelihood_aniso(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; u_center::Real=0.0)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    u = x[aniso_u_range(d)]
    ll = aniso_data_term(J, θ, mobility_from_logm(u), data, λ, ϵ_Σ)
    if prior_J > 0.0
        ll += prior_J * sum(abs2, J) / d^2
    end
    if prior_theta > 0.0
        ll += prior_theta * sum(abs2, θ) / d
    end
    if prior_γ > 0.0
        ll += prior_γ * sum(abs2, u .- u_center) / d
    end
    return ll
end


function optim_wrapper_aniso(x::AbstractVector, g::AbstractVector, data::Data, λ::Float64,
    prior_J::Float64, prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    u_center::Real=0.0)

    ll = 0.0
    gs = Zygote.gradient(x) do par
        ll = log_likelihood_aniso(par, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; u_center=u_center)
    end
    g .= gs[1]
    return ll
end


"""
    check_aniso_gradient(x, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; idx, h=1e-6)

Maximum relative discrepancy between the gradient of `log_likelihood_aniso` and central
finite differences on the coordinates `idx` (default: every `u_i` plus a few couplings
and fields). Returns `(max_rel, analytic, numeric, idx)` (acceptance test 5.6).
"""
function check_aniso_gradient(x::AbstractVector, data::Data, λ::Float64, prior_J::Float64,
    prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    idx=nothing, h::Float64=1.0e-6, rng=Random.GLOBAL_RNG, u_center::Real=0.0)

    d = data.d
    if isnothing(idx)
        nJ = min(8, n_couplings(d))
        idx = vcat(sort(randperm(rng, n_couplings(d))[1:nJ]),
                   n_couplings(d) .+ (1:min(4, d)), collect(aniso_u_range(d)))
    end
    g = zeros(length(x))
    optim_wrapper_aniso(x, g, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; u_center=u_center)
    f(z) = log_likelihood_aniso(z, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; u_center=u_center)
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
    learn_aniso_optim(data, x_init; lambda, prior_J, prior_theta, prior_gamma, epsilon_J,
                      epsilon_sigma, alg, iterations, checkpoint, checkpoint_every,
                      trace_every, stop_tol...)

L-BFGS fit of `[x_J; θ; u]` from `x_init` (normally `aniso_x_from_isotropic` of the
isotropic fit: §6.1), with the same optimizer and stopping rule as `learn_gamma_optim`
and the same checkpoint format (so `scripts/checkpoint_converged.jl` works on it).

The trace column `gamma` holds the geometric mean of `m`, `exp(mean(u))` (the isotropic
γ at the warm start). `info.bound_evals` counts the objective evaluations at which some
`u_i` sat at the ±$(ANISO_U_BOUND) clamp (§1.2: saturation shows up there instead of as
a silent drift).
"""
function learn_aniso_optim(data::Data, x_init::AbstractVector; alg=Optim.LBFGS(),
    lambda=0.0, prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, epsilon_J=0.0, epsilon_sigma=0.0,
    iterations::Int=5000, checkpoint=nothing, checkpoint_every::Real=600.0, trace_every::Int=1,
    u_center::Real=0.0, stop_tol...)

    d = data.d
    @assert length(x_init) == npars_aniso(d)
    x_init = Vector{Float64}(x_init)
    bound_evals = Ref(0)
    n_evals = Ref(0)

    function fg!(F, G, x)
        n_evals[] += 1
        aniso_bound_hits(aniso_u(x, d)) > 0 && (bound_evals[] += 1)
        if G !== nothing
            return optim_wrapper_aniso(x, G, data, lambda, prior_J, prior_theta, prior_gamma,
                epsilon_J, epsilon_sigma; u_center=u_center)
        elseif F !== nothing
            return log_likelihood_aniso(x, data, lambda, prior_J, prior_theta, prior_gamma,
                epsilon_J, epsilon_sigma; u_center=u_center)
        end
        return 0.0
    end

    ck_key = (kind=:aniso, d=d, lambda=lambda, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma,
        u_bound=ANISO_U_BOUND, u_center=Float64(u_center), n_restarts=1)
    ck = load_checkpoint(checkpoint, x_init, ck_key)
    resume = !isnothing(ck) && !isnothing(ck["current_x"])
    xs, it0 = resume ? (copy(ck["current_x"]), ck["current_iter"]) : (copy(x_init), 0)
    resume && println("resuming from checkpoint at iteration $it0")
    trace = isnothing(ck) ? NamedTuple[] : collect(NamedTuple, get(ck, "trace", NamedTuple[]))
    save_ck(x, it) = save_checkpoint(checkpoint; key=ck_key, x_init=x_init, done_r=NamedTuple[],
        done_x=Vector{Float64}[], current_x=x, current_iter=it, trace=trace)
    gamma_of(x) = exp(sum(aniso_u(x, d)) / d)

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

    return res, (x_init=x_init, iterations=it_tot, resumed_at=resume ? (restart=1, iteration=it0) : nothing,
        trace=trace, bound_evals=bound_evals[], n_evals=n_evals[])
end


"""
    is_aniso_settings(settings)

True for the `model_settings` of an anisotropic fit (`run_aniso_analysis`).
"""
is_aniso_settings(settings) = hasproperty(settings, :model) && settings.model === :anisotropic


"""
    aniso_kernel(J, m, τ)

`(Λ, Σ0)` of the anisotropic process over a time `τ`: `Λ = M^½ V e^{-τΞ} V' M^{-½}` and
the unregularised `Σ0 = M^½ V Ξ⁻¹(I - e^{-2τΞ}) V' M^½`, with `A = M^½ J M^½ = V Ξ V'`.
"""
function aniso_kernel(J::AbstractMatrix, m::AbstractVector, τ::Real)
    sm = sqrt.(Vector{Float64}(m))
    A = (sm .* Matrix{Float64}(J)) .* sm'
    E = eigen(Symmetric(0.5 .* (A .+ A')))
    V, ξ = E.vectors, E.values
    e = exp.(-τ .* ξ)
    gv = [2.0 * τ * first(phi_and_derivative(2.0 * τ * x)) for x in ξ]   # (1 - e^{-2τξ})/ξ
    Λ = (sm .* (V * (e .* V'))) ./ sm'
    Σ0 = (sm .* (V * (gv .* V'))) .* sm'
    return Λ, 0.5 .* (Σ0 .+ Σ0')
end

# Σ regularised exactly as in the isotropic `compute_parameters` and `aniso_data_term`
aniso_regularize(Σ0, λ, ϵ_Σ) = (1.0 - λ) .* Σ0 + (λ + ϵ_Σ) * I


"""
    log_likelihood_variants_aniso(x, data, t, λ, ϵ_J, ϵ_Σ)

Anisotropic counterpart of `log_likelihood_variants`: per-dimension Gaussian
log-density of every variant of round `t` under the propagator from `data.x0` over
`data.time[t]`. Equal to the isotropic one at `u = log γ` (all `m_i = γ`).
"""
function log_likelihood_variants_aniso(x::AbstractVector, data::Data, t::Int, λ::Float64,
    ϵ_J::Float64, ϵ_Σ::Float64)

    d = data.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    Λ, Σ0 = aniso_kernel(J, aniso_mobility(x, d), data.time[t])
    μ = θ .+ Λ * (data.x0 .- θ)
    C = cholesky(Symmetric(aniso_regularize(Σ0, λ, ϵ_Σ)))
    xμ = data.round[t].x .- μ
    lls = -0.5 * (logdet(C) + d * log2pi) .- 0.5 .* vec(sum(xμ .* (C \ xμ), dims=1))
    return lls ./ d
end


"""
    transition_probability_aniso(x, data_parent, data_child, child, t_parent, t_child, λ, ϵ_J, ϵ_Σ;
        normalize_child=false, prior=false)

Anisotropic counterpart of `transition_probability`: for each child variant, the
maximum over the parents present at `t_parent` of the per-dimension transition
log-density over `time[t_child] - time[t_parent]`.
"""
function transition_probability_aniso(x::AbstractVector, data_parent::Data, data_child::Data, child,
    t_parent::Int, t_child::Int, λ::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    normalize_child::Bool=false, prior::Bool=false)

    @assert data_parent.d == data_child.d
    d = data_parent.d
    J = compute_J(x, d, ϵ_J)
    θ = compute_theta(x, d)
    Λ, Σ0 = aniso_kernel(J, aniso_mobility(x, d), data_child.time[t_child] - data_parent.time[t_parent])
    C = cholesky(Symmetric(aniso_regularize(Σ0, λ, ϵ_Σ)))
    max_logp = max_transition_logdensity(C, Λ, θ, data_parent.round[t_parent].x,
        data_parent.round[t_parent].w, data_child.round[t_child].x[:, child]; prior=prior)
    normalize_child && (max_logp .-= log.(data_child.round[t_child].w[child]))
    max_logp ./= d
    @assert all(isfinite, max_logp)
    return max_logp
end


"""
    simulate_ou_aniso(J, θ, m, x0; nsamples, times, dt=nothing, rng)

Samples of the anisotropic OU process started at `x0`, at the (integer or real) `times`.
With `dt = nothing` each step uses the exact kernel (`Λ^Δt`, `Σ(Δt)`); with a step `dt`
it runs Euler–Maruyama, `x += -m .* (J (x - θ)) dt + sqrt.(2 m dt) .* randn(d)`, which
is the independent check of the closed-form moments (acceptance test 5.7). Returns a
`d × nsamples × length(times)` array.
"""
function simulate_ou_aniso(J::AbstractMatrix, θ::AbstractVector, m::AbstractVector,
    x0::AbstractVector; nsamples::Int, times, dt=nothing, rng=Random.GLOBAL_RNG)

    d = length(θ)
    out = zeros(d, nsamples, length(times))
    X = repeat(Vector{Float64}(x0), 1, nsamples)
    tprev = 0.0
    sq = sqrt.(2.0 .* m)
    for (k, t) in enumerate(times)
        Δ = t - tprev
        if isnothing(dt)
            if Δ > 0
                ws = mobility_workspace(m, J, Δ)
                L = cholesky(Symmetric(ws.Σ0 + 1e-14 * I)).L
                X = θ .+ ws.Λ * (X .- θ) .+ L * randn(rng, d, nsamples)
            end
        else
            nsteps = round(Int, Δ / dt)
            @assert isapprox(nsteps * dt, Δ; rtol=1e-8) "dt must divide the time intervals"
            for _ in 1:nsteps
                X .+= -(m .* (J * (X .- θ))) .* dt .+ (sq .* sqrt(dt)) .* randn(rng, d, nsamples)
            end
        end
        out[:, :, k] .= X
        tprev = t
    end
    return out
end
