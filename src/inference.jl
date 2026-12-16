function infer_series(x, data, times=[]; lambda=0.0, epsilon_J=0.0, epsilon_sigma=0.0, symmetrize=true,
    gamma_param::Symbol)
    # `lambda` must be the effective floor (`lambda_eff(settings)`)
    
    J = compute_J(x, data.d, epsilon_J)
    theta = compute_theta(x, data.d)
    if length(x) == npars_gamma(data.d)
        gamma = get_gamma(x, data.d; param=gamma_param)
    else
        gamma = 1.0
    end

    sigma = Dict{Int, Matrix{Float64}}()
    mu = Dict{Int, Vector{Float64}}()

    if length(times) == 0
        times = eachindex(data.round)
    end

    for t in times
        lambda_t = compute_lambda(J, gamma, t)
        mu[t] = compute_mu(data.x0, lambda_t, theta, data.d)
        _sigma = (1.0 - lambda)*compute_sigma(J, lambda_t, data.d)
        _sigma += lambda*I(data.d)

        if symmetrize
            _sigma = 0.5 * (_sigma + _sigma')
        end

        _sigma += epsilon_sigma*I(data.d)
        sigma[t] = _sigma
    end

    C_J = cholesky(J)
    sigma_eq = C_J \ I(data.d)
    if symmetrize
        sigma_eq = 0.5 * (sigma_eq + sigma_eq')
    end
    sigma_eq += epsilon_sigma*I(data.d)

    return mu, sigma, theta, sigma_eq

end


function fit_series(data, times=[])

    if length(times) == 0
        times = eachindex(data.round)
    end

    sigma = Dict{Int, Matrix{Float64}}()
    mu = Dict{Int, Vector{Float64}}()

    for t in times
        mu[t] = dropdims(mean(data.round[t].x[1:data.d, :], Weights(data.round[t].w), dims=2), dims=2)
        sigma[t] = cov(data.round[t].x[1:data.d, :], Weights(data.round[t].w), 2)
    end

    return mu, sigma
end


function get_params_tens(x, pca, d, epsilon_J, A, L; whiten, epsilon_rel=1.0e-8, eps_warning=1.0e-4, set_zero=false,
    gamma_param::Symbol)

    W_proj = Matrix(pca.proj[:,1:d]')
    if whiten
        lambda = principalvars(pca)
        epsilon = epsilon_rel * maximum(lambda)
        W_proj = (1.0 ./ sqrt.(lambda .+ epsilon)) .* W_proj
    end
    J_tens, h_tens, gamma = get_potts_params(x, W_proj, pca.mean, d=d, epsilon=epsilon_J, A=A, L=L, eps_warn=eps_warning, set_zero=set_zero,
        gamma_param=gamma_param)

    return J_tens, h_tens, gamma
end


function estimate_gamma(data)

    mu, sigma = fit_series(data)
    sigma_traces = [tr(sigma[t]) for t in eachindex(data.time)]

    return sum(sigma_traces)/(2.0*data.d*sum(data.time))
end


function log_likelihood_variants(x::Pars,  data::Data, t::Int, λ::Float64, ϵ_J::Float64, ϵ_Σ::Float64;
    gamma_param::Symbol)
    # λ must be the effective floor (`lambda_eff(settings)`)

    J = compute_J(x, data.d, ϵ_J)
    θ = compute_theta(x, data.d)
    γ = get_gamma(x, data.d; param=gamma_param)
   
    μ, Σ = compute_parameters(J, θ, γ, data.time[t], data.x0, data.d, λ, ϵ_Σ)
    C = cholesky(Σ)
    logdet_sigma = 2.0 * sum(log, diag(C.L))
    x_μ = data.round[t].x .- μ
    inv_Σ_x = C \ x_μ
    lls = -0.5*(logdet_sigma + data.d*log2pi) .- vec(0.5*sum(x_μ .* inv_Σ_x, dims=1))

    return lls ./ data.d
end


function empirical_log_likelihood(data::Data, t::Int)

    μ = dropdims(mean(data.round[t].x[1:data.d, :], Weights(data.round[t].w), dims=2), dims=2)
    Σ = cov(data.round[t].x[1:data.d, :], Weights(data.round[t].w), 2)

    C = cholesky(Σ)
    logdet_sigma = 2.0 * sum(log, diag(C.L))

    x_μ = data.round[t].x .- μ
    inv_Σ_x = C \ x_μ
    lls = -0.5*(logdet_sigma + data.d*log2pi) .- vec(0.5*sum(x_μ .* inv_Σ_x, dims=1))

    return lls ./ data.d
end


"""
    max_transition_logdensity(C, Λ, θ, Xp, wp, Xc; prior=false, blocksize=2048)

For every column `y` of `Xc` (the children), the maximum over the parents — the columns
`x_p` of `Xp` with `wp[p] ≠ 0` — of the Gaussian log-density

    log N(y; μ_p, Σ) (+ log wp[p] if `prior`),    μ_p = θ + Λ (x_p - θ),    Σ = C.L C.L'

(not divided by the dimension). This is the inner loop shared by `transition_probability`,
`transition_probability_aniso` and `transition_probability_full`.

Written as matrix products instead of one triangular solve per parent: with the whitened
children `Y = L⁻¹(Xc - c)` and parent means `U = L⁻¹(μ_p - c)` (any common shift `c`),

    -½ |L⁻¹(y - μ_p)|² = -½ |y_w|² - ½ |u_p|² + u_p' y_w,

so the whole parent × child table of quadratic forms is one GEMM `U'Y`, and the max over
the parents is a column maximum of it. Cost O(d² (Mp + n) + d Mp n) instead of
O(Mp d² n): about `d` times fewer flops, all of them in BLAS-3. Exact up to rounding: the
shift `c` (the children's mean) keeps the norms, and so the cancellation in the identity,
small. The parents are processed in blocks of `blocksize` so that no Mp × n table is
ever held in memory.
"""
function max_transition_logdensity(C::Cholesky, Λ::AbstractMatrix, θ::AbstractVector,
        Xp::AbstractMatrix, wp::AbstractVector, Xc::AbstractMatrix; prior::Bool=false, blocksize::Int=2048)

    d, n = size(Xc)
    L = C.L
    c0 = -0.5 * (logdet(C) + d * log2pi)
    c = vec(sum(Xc, dims=2)) ./ max(n, 1)
    Y = L \ (Xc .- c)
    y2 = vec(sum(abs2, Y, dims=1))
    shift = θ .- c                       # μ_p - c = Λ(x_p - θ) + (θ - c)

    best = fill(-Inf, n)
    idx = findall(!iszero, wp)
    G = Matrix{Float64}(undef, min(blocksize, length(idx)), n)
    for lo in 1:blocksize:length(idx)
        cols = idx[lo:min(lo + blocksize - 1, length(idx))]
        nb = length(cols)
        U = L \ (Λ * (Xp[:, cols] .- θ) .+ shift)
        a = -0.5 .* vec(sum(abs2, U, dims=1))
        prior && (a .+= log.(wp[cols]))
        Gb = view(G, 1:nb, :)
        mul!(Gb, U', Y)
        Gb .+= a
        best .= max.(best, vec(maximum(Gb, dims=1)))
    end

    return c0 .- 0.5 .* y2 .+ best
end


function transition_probability(x_opt, data_parent, data_child, child, t_parent, t_child, lambda, epsilon_J, epsilon_sigma;
    normalize_child=false, prior=false, gamma_param::Symbol)
    # `lambda` must be the effective floor (`lambda_eff(settings)`)

    @assert data_parent.d == data_child.d

    J = compute_J(x_opt, data_parent.d, epsilon_J)
    theta = compute_theta(x_opt, data_parent.d)
    gamma = get_gamma(x_opt, data_parent.d; param=gamma_param)
    delta_t = data_child.time[t_child] - data_parent.time[t_parent]
    lambda_t = compute_lambda(J, gamma, delta_t)
    sigma = compute_sigma(J, lambda_t, data_parent.d)
    sigma = (1.0 - lambda)*sigma + lambda*I(data_parent.d)
    sigma = 0.5 * (sigma + sigma')
    sigma += epsilon_sigma*I(data_parent.d)
    C = cholesky(sigma)

    max_logp = max_transition_logdensity(C, lambda_t, theta,
        data_parent.round[t_parent].x, data_parent.round[t_parent].w,
        data_child.round[t_child].x[:, child]; prior=prior)

    if normalize_child
        max_logp .-= log.(data_child.round[t_child].w[child])
    end

    max_logp ./= data_parent.d
    @assert all(isfinite.(max_logp)) "$(max_logp)"
    return max_logp
end








"""
    infer_training_signs(model_pars, x0, round_means, times; gamma_min=1e-2, maxiter=20)

The sign of every principal component is arbitrary. The models in `model_pars` were
trained in the PCA frame of the training machine, and a PCA recomputed elsewhere (or
with a different sign convention, see `fix_pca_signs!`) can have some components
flipped with respect to it. Applying a model to data projected in a flipped frame
gives meaningless likelihoods.

This function recovers the sign vector `s` (one ±1 per component, length = largest d)
such that `s .* x` maps a locally projected point `x` into the training frame.

- `x0`: wild type projected on the local PCA (at least max d components);
- `round_means[r]`: count-weighted mean of experimental round r in the local PCA;
- `times`: times of the rounds in `round_means`.

Each model is trained on the first `settings.initialize` rounds. For a model, the sign
of component k is chosen so that the model mean at the training rounds, computed with
the wild type in the training frame, matches the sign of the data mean (iterated until
stable, since the model mean depends on the signs through x0). The model mean of a model
with tiny gamma stays at x0 whatever the signs, so such models do not vote: for models
saved with the γ = logistic(x) parametrization (old runs) the criterion is
gamma < `gamma_min`, as before; for newer models (γ = exp(x), fitted γ ~ 1e-3) it is the
relaxation of the fastest mode at the last training time,
1 - exp(-γ t_last λ_max(J)) < `relax_min`. The signs are a property of the PCA, shared by every model, so each component
takes the majority vote of the models that include it (+1 if no model votes).
"""
function infer_training_signs(model_pars, x0, round_means, times; gamma_min=1e-2, relax_min=1e-2, maxiter=20)
    dvals = [parse(Int, split(split(basename(p), ".")[1], "_")[end]) for p in model_pars]
    dmax = maximum(dvals)
    votes = zeros(dmax)
    nvotes = zeros(Int, dmax)

    for (p, d) in zip(model_pars, dvals)
        x = JLD2.load(p)["x_opt"]
        settings = JLD2.load(replace(p, ".pars.jld2" => ".settings.jld2"))["model_settings"]
        gamma = get_gamma(x, d, settings)
        train = 1:n_train_rounds(settings)
        if hasproperty(settings, :gamma_param)
            lmax = maximum(eigvals(Symmetric(compute_J(x, d, settings.epsilon_J))))
            1.0 - exp(-gamma * times[last(train)] * lmax) < relax_min && continue
        else
            gamma < gamma_min && continue
        end
        s = ones(d)
        for it in 1:maxiter
            score = zeros(d)
            for r in train
                mu, _ = compute_parameters(x, gamma, times[r], s .* x0[1:d], d,
                    settings.epsilon_J, lambda_eff(settings))
                score .+= mu .* round_means[r][1:d]   # training frame vs local frame
            end
            s_new = ifelse.(score .< 0, -1.0, 1.0)
            s_new == s && break
            s = s_new
            it == maxiter && @warn "PCA sign alignment did not converge for d=$d"
        end
        votes[1:d] .+= s
        nvotes[1:d] .+= 1
    end

    s = ifelse.(votes .< 0, -1.0, 1.0)
    flipped = findall(<(0), s)
    println("PCA components flipped w.r.t. the training frame: ",
        isempty(flipped) ? "none" : join(flipped, ","))
    split_votes = findall(k -> nvotes[k] > 0 && abs(votes[k]) < 0.5 * nvotes[k], 1:dmax)
    isempty(split_votes) || println("  split sign votes (less reliable) for PCs ", join(split_votes, ","))
    no_votes = findall(==(0), nvotes)
    isempty(no_votes) || @warn "No informative model (see `infer_training_signs`) covers PCs $(first(no_votes))-$(last(no_votes)): their sign is assumed +1"
    return s
end
