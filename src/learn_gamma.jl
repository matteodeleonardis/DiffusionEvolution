"""
    gamma_prior_term(x, d, prior_γ, gamma_param)

`prior_γ * (log γ)^2`, written in terms of the unconstrained parameter x[γ]:
`log1pexp(-x) = -log γ` for γ = logistic(x), and `x = log γ` for γ = exp(x).
"""
function gamma_prior_term(x, d::Int, prior_γ::Float64, gamma_param::Symbol)
    prior_γ > 0.0 || return 0.0
    if gamma_param === :exp
        return prior_γ*abs2(x[gamma_index(d)])
    else
        return prior_γ*abs2(log1pexp(-x[gamma_index(d)])) #it is -log(gamma) since gamma is 1/(1+exp(-x[gamma_index(data.d)]))
    end
end


"""
    log_likelihood_gamma(x, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; gamma_param=:logistic)

Objective (negative log-likelihood per dimension plus priors). `λ` is the *effective*
floor of the covariance, `(1-λ)Σ_OU + λI` (`lambda_eff`). `gamma_param` selects
γ = logistic(x[γ]) (old models) or γ = exp(x[γ]).
"""
function log_likelihood_gamma(x::Pars,  data::Data, λ::Float64, prior_J::Float64, prior_theta::Float64, 
    prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; gamma_param::Symbol=:logistic)

    J = compute_J(x, data.d, ϵ_J)
    θ = compute_theta(x, data.d)
    γ = get_gamma(x, data.d; param=gamma_param)
    ll = ou_data_term(J, θ, γ, data, λ, ϵ_Σ)


    if prior_J > 0.0
        ll += prior_J*sum(abs2, J)/data.d^2
    end
    if prior_theta > 0.0
        ll += prior_theta*sum(abs2, θ)/data.d
    end
    if prior_γ > 0.0
        ll += gamma_prior_term(x, data.d, prior_γ, gamma_param)
    end

    return  ll
end


function log_likelihood_fixed(x::Pars,  data::Data, λ::Float64, prior_J::Float64, prior_theta::Float64, 
    ϵ_J::Float64, ϵ_Σ::Float64)

    J = compute_J(x, data.d, ϵ_J)
    θ = compute_theta(x, data.d)
    ll = ou_data_term(J, θ, 1.0, data, λ, ϵ_Σ)


    if prior_J > 0.0
        ll += prior_J*sum(abs2, J)/data.d^2
    end
    if prior_theta > 0.0
        ll += prior_theta*sum(abs2, θ)/data.d
    end

    return  ll
end


function optim_wrapper_gamma(x::Pars, g::Pars, data::Data, λ::Float64, prior_J::Float64, 
    prior_theta::Float64, prior_γ::Float64, ϵ_J::Float64, ϵ_Σ::Float64; gamma_param::Symbol=:logistic)

    if length(g)==0
        g = zeros(length(x))
    end

    ll = 0.0
    gs = Flux.gradient(x) do par
        ll = log_likelihood_gamma(par, data, λ, prior_J, prior_theta, prior_γ, ϵ_J, ϵ_Σ; gamma_param=gamma_param)
    end

    g .= gs[1]
    return ll
end


function optim_wrapper_fixed(x::Pars, g::Pars, data::Data, λ::Float64, prior_J::Float64, 
    prior_theta::Float64, ϵ_J::Float64, ϵ_Σ::Float64)

    if length(g)==0
        g = zeros(length(x))
    end

    ll = 0.0
    gs = Flux.gradient(x) do par
        ll = log_likelihood_fixed(par, data, λ, prior_J, prior_theta, ϵ_J, ϵ_Σ)
    end

    g .= gs[1]
    return ll
end


function learn_gamma_nlopt(data::Data; x0=randn(npars_gamma(data.d)), initialize=-1,
    alg=:LD_LBFGS, xtol_rel=0.0, ftol_rel=0.0, xtol_abs=0.0, ftol_abs=0.0, maxtime=-1, maxeval=-1, lambda=0.0,
    prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, epsilon_J=0.0, epsilon_sigma=0.0)

    opt = Opt(alg, npars_gamma(data.d))
    lb = fill(-Inf, npars_gamma(data.d))
    lb[gamma_index(data.d)] = 0.0
    opt.lower_bounds = lb
    opt.xtol_rel=xtol_rel
    opt.ftol_rel=ftol_rel
    opt.xtol_abs=xtol_abs
    opt.ftol_abs=ftol_abs
    opt.maxeval=maxeval
    opt.maxtime=maxtime

    opt.min_objective = (x,g) -> optim_wrapper_gamma(x, g, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)

    if initialize == 0
        init_id!(x0, d=data.d, init_gamma=1.0)
    elseif initialize>0
        init_cov!(x0, data.round[initialize].x, data.round[initialize].w, d=data.d, init_gamma=#=inv(data.time[end])=#1.0e-5)
    end

    x_start = copy(x0)

    (minf, minx, status) = NLopt.optimize!(opt, x0)

    return (minf=minf, minx=minx, status=status, nevals=opt.numevals, x_start=x_start)
end


# ---------------------------------------------------------------------------
# checkpointing of the Optim fits

const CHECKPOINT_VERSION = 1

"""
    load_checkpoint(path, x_init, key)

Load the checkpoint at `path` written by `save_checkpoint`. Returns `nothing` when
`path` is `nothing`, the file does not exist or cannot be read, or it belongs to a
different fit (other settings `key` or other initial vector `x_init`), so that a stale
checkpoint is never resumed by mistake.
"""
function load_checkpoint(path, x_init, key)
    (isnothing(path) || !isfile(path)) && return nothing
    ck = try
        JLD2.load(path)
    catch e
        @warn "Could not read checkpoint $path; starting from scratch." exception = e
        return nothing
    end
    if get(ck, "version", 0) != CHECKPOINT_VERSION || !isequal(get(ck, "key", nothing), key) ||
            get(ck, "x_init", nothing) != x_init
        @warn "Checkpoint $path belongs to a different fit (settings or initialization differ); starting from scratch."
        return nothing
    end
    println("Loaded checkpoint ", path)
    return ck
end

"""
    save_checkpoint(path; key, x_init, done_r, done_x, current_x, current_iter)

Write the state of an Optim fit atomically (see `atomic_write`): the settings `key` and
initial vector `x_init` that identify the fit, the restarts already completed (`done_r`
summaries and `done_x` minimizers), and the current iterate `current_x` of the running
restart after `current_iter` iterations (`nothing` between restarts).
"""
save_checkpoint(path; kw...) =
    atomic_write(tmp -> JLD2.jldsave(tmp; version=CHECKPOINT_VERSION, kw...), path)

"""
    optimize_checkpointed(fg!, x0, alg; iterations, it_done=0, save=nothing, every=600.0,
                          trace=nothing, trace_every=1, gamma_of=nothing, stop_tol...)

`Optim.optimize` with at most `iterations - it_done` iterations (`it_done` iterations
were already run in a previous session). If `save` is given, `save(x, it)` is called
with the current iterate and the total iteration count at most every `every` seconds.
Only the iterate is kept: a resumed L-BFGS starts with an empty curvature memory.

If `trace` is a vector, one `(iteration, value, g_norm, gamma, seconds)` entry every
`trace_every` L-BFGS iterations is appended to it: `trace_every = 1` (the default) records
every iteration, `10` every tenth one. The initial point and the last iteration are always
recorded, whatever `trace_every` is. `gamma_of(x)` gives the γ of an iterate; without it, γ
is `NaN`. The entries are appended to whatever `trace` already holds, so a fit resumed from
a checkpoint continues the trace of the earlier session.

Returns the result and the total number of iterations.
"""
function optimize_checkpointed(fg!, x0, alg; iterations::Int, it_done::Int=0, save=nothing,
    every::Real=600.0, trace=nothing, gamma_of=nothing, trace_extra::NamedTuple=(;),
    trace_every::Int=1, stop_tol...)

    @assert trace_every >= 1 "trace_every must be >= 1"
    last_save = time()
    t_start = time()
    n_calls = 0
    last_traced = -1
    record!(it, f, g_norm, x) = push!(trace, merge(trace_extra,
        (iteration=it, value=f, g_norm=g_norm,
         gamma=isnothing(gamma_of) ? NaN : gamma_of(x), seconds=time() - t_start)))
    function callback(state)
        n_calls += 1   # the first call is for the initial state (iteration 0)
        it = it_done + n_calls - 1
        if !isnothing(trace) && (n_calls == 1 || (it % trace_every) == 0)
            # the callback sees the solver state (e.g. LBFGSState): f_x / g_x, not value / g_norm
            record!(it, state.f_x, maximum(abs, state.g_x), state.x)
            last_traced = it
        end
        if !isnothing(save) && time() - last_save >= every
            save(copy(state.x), it_done + n_calls - 1)
            last_save = time()
        end
        return false
    end
    options = Optim.Options(; iterations=max(iterations - it_done, 0), callback=callback, stop_tol...)
    res = Optim.optimize(NLSolversBase.only_fg!(fg!), x0, alg, options)
    it_tot = it_done + Optim.iterations(res)
    # the fit stops between two recorded iterations unless trace_every == 1: keep the last point
    if !isnothing(trace) && last_traced != it_tot
        record!(it_tot, Optim.minimum(res), Optim.g_residual(res), Optim.minimizer(res))
    end
    return res, it_tot
end


"""
    restart_factors(n_restarts)

Multiplicative factors applied to the initial γ for the restarts: a log grid centred
on 1 spanning [0.1, 10] (`n_restarts = 3` → 0.1, 1, 10). `n_restarts = 1` → [1.0].
"""
restart_factors(n_restarts::Int) = n_restarts <= 1 ? [1.0] : exp10.(range(-1.0, 1.0, length=n_restarts))


"""
    learn_gamma_optim(data; x0, initialize, gamma_param, gamma_init, nat_var, n_restarts, iterations, ...)

Fit the OU model with Optim.

Initialization (`initialize`):
- `:natural` (default): equilibrium = natural sequences, J = Diagonal(1 ./ nat_var),
  θ = 0 (needs `nat_var`, see `natural_variances`); γ = `gamma_init`.
- `k > 0` (Int): round k treated as the equilibrium (`init_cov!`), γ = `gamma_init`.
- `0`: J = I, θ = 0, γ = `gamma_init`.
- `-1`: use `x0` as given.
`gamma_init` is the value of γ (not of the parameter); default `estimate_gamma(data)`.
With `n_restarts > 1` the fit is repeated from γ_init scaled by `restart_factors`
(same J, θ) and the run with the lowest objective is returned.

`trace_every` controls how often the objective is recorded in `info.trace` (1 = every
L-BFGS iteration, the default; 10 = every tenth; the first and last are always recorded).

Checkpointing: with `checkpoint` set to a file path, the current iterate is saved there
every `checkpoint_every` seconds and after each restart. If the file exists when the fit
starts, and it was written by the same fit (same settings and initial vector), the
completed restarts are skipped and the running one continues from the saved iterate.
The caller removes the file once the results are saved.

Returns `(res, info)`: the best `Optim` result and a NamedTuple with the initial vector,
the initial γ and one entry per restart (factor, γ_init, objective, γ_final,
converged, iterations), and `resumed_at` (`nothing`, or the restart and iteration a
checkpoint was resumed from).
"""
function learn_gamma_optim(data::Data; x0=randn(npars_gamma(data.d)), initialize=:natural,
    alg=Optim.LBFGS(), lambda=0.0, prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, 
    epsilon_J=0.0, epsilon_sigma=0.0, gamma_param::Symbol=:exp, gamma_init=nothing, nat_var=nothing,
    n_restarts::Int=1, iterations::Int=5000, checkpoint=nothing, checkpoint_every::Real=600.0,
    trace_every::Int=1, stop_tol...)

    γ0 = isnothing(gamma_init) ? estimate_gamma(data) : gamma_init
    x_gamma_0 = gamma_to_x(γ0, gamma_param)

    if initialize === :natural
        @assert !isnothing(nat_var) "initialize=:natural needs the natural-sequence PCA variances (nat_var)"
        init_natural!(x0, nat_var, d=data.d, init_gamma=x_gamma_0)
    elseif initialize isa Integer && initialize == 0
        init_id!(x0, d=data.d, init_gamma=x_gamma_0)
    elseif initialize isa Integer && initialize > 0
        init_cov!(x0, data.round[initialize].x, data.round[initialize].w, d=data.d, init_gamma=x_gamma_0)
    elseif !(initialize isa Integer && initialize < 0)
        error("Unknown initialize option: $(initialize)")
    end

    function fg!(F,G,x)

        ll = 0.0
        if G !== nothing
            ll = optim_wrapper_gamma(x, G, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma;
                gamma_param=gamma_param)
        elseif F!== nothing
            ll = log_likelihood_gamma(x, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma;
                gamma_param=gamma_param)
        end

        return ll
    end

    x_init = copy(x0)
    γ_start = get_gamma(x_init, data.d; param=gamma_param)
    println("*** Gamma initalization ***")
    println("gamma parametrization: ", gamma_param)
    println("x[gamma]: ", x_init[gamma_index(data.d)])
    println("gamma value: ", γ_start)
    println()

    factors = restart_factors(n_restarts)
    ck_key = (kind=:gamma, d=data.d, lambda=lambda, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma,
        gamma_param=gamma_param, n_restarts=n_restarts)
    ck = load_checkpoint(checkpoint, x_init, ck_key)
    done_r = isnothing(ck) ? NamedTuple[] : collect(NamedTuple, ck["done_r"])
    done_x = isnothing(ck) ? Vector{Float64}[] : collect(Vector{Float64}, ck["done_x"])
    cur_x = isnothing(ck) ? nothing : ck["current_x"]
    cur_it = isnothing(ck) ? 0 : ck["current_iter"]
    # objective per iteration; kept in the checkpoint so that a resumed fit continues it
    trace = isnothing(ck) ? NamedTuple[] : collect(NamedTuple, get(ck, "trace", NamedTuple[]))
    save_ck(x, it) = save_checkpoint(checkpoint; key=ck_key, x_init=x_init, done_r=done_r, done_x=done_x,
        current_x=x, current_iter=it, trace=trace)
    gamma_of(x) = get_gamma(x, data.d; param=gamma_param)

    best, best_x, best_f = nothing, nothing, Inf
    restarts = NamedTuple[]
    resumed_at = nothing
    for (k, f) in enumerate(factors)
        if k <= length(done_r)
            r = done_r[k]
            push!(restarts, r)
            println("restart $k/$(length(factors)): completed in a previous run (checkpoint): ", r)
            if r.objective < best_f
                best, best_x, best_f = nothing, done_x[k], r.objective
            end
            continue
        end
        resume = k == length(done_r) + 1 && !isnothing(cur_x)
        if resume
            xs, it0 = copy(cur_x), cur_it
            resumed_at = (restart=k, iteration=it0)
            println("restart $k/$(length(factors)): resuming from checkpoint at iteration $it0")
        else
            xs, it0 = copy(x_init), 0
            xs[gamma_index(data.d)] = gamma_to_x(f * γ_start, gamma_param)
        end
        res, it_tot = optimize_checkpointed(fg!, xs, alg; iterations=iterations, it_done=it0,
            save=isnothing(checkpoint) ? nothing : save_ck, every=checkpoint_every,
            trace=trace, gamma_of=gamma_of, trace_extra=(restart=k,), trace_every=trace_every,
            stop_tol...)
        γ_fin = get_gamma(Optim.minimizer(res), data.d; param=gamma_param)
        r = (factor=f, gamma_init=f * γ_start, objective=Optim.minimum(res), gamma_final=γ_fin,
            converged=Optim.converged(res), iterations=it_tot)
        push!(restarts, r)
        push!(done_r, r)
        push!(done_x, copy(Optim.minimizer(res)))
        isnothing(checkpoint) || save_ck(nothing, 0)
        if length(factors) > 1
            println("restart $k/$(length(factors)): ", r)
        end
        if Optim.minimum(res) < best_f
            best, best_x, best_f = res, Optim.minimizer(res), Optim.minimum(res)
        end
    end
    if isnothing(best)
        # the best restart finished in an earlier run: only its minimizer was kept, so
        # rebuild the Optim result by restarting from it (it stops after a few iterations)
        println("best restart was completed in a previous run: re-running Optim from its minimizer")
        best = Optim.optimize(NLSolversBase.only_fg!(fg!), copy(best_x), alg,
            Optim.Options(; iterations=iterations, stop_tol...))
    end

    return best, (x_init=x_init, gamma_init=γ_start, restarts=restarts, resumed_at=resumed_at, trace=trace)
end


function learn_fixed_optim(data::Data; x0=randn(npars(data.d)), initialize=:natural,
    alg=Optim.LBFGS(), lambda=0.0, prior_J=0.0, prior_theta=0.0, 
    epsilon_J=0.0, epsilon_sigma=0.0, nat_var=nothing, iterations::Int=5000,
    checkpoint=nothing, checkpoint_every::Real=600.0, trace_every::Int=1, stop_tol...)

    if initialize === :natural
        @assert !isnothing(nat_var) "initialize=:natural needs the natural-sequence PCA variances (nat_var)"
        init_natural!(x0, nat_var, d=data.d)
    elseif initialize isa Integer && initialize == 0
        init_id!(x0, d=data.d)
    elseif initialize isa Integer && initialize > 0
        init_cov!(x0, data.round[initialize].x, data.round[initialize].w, d=data.d)
    end
    x_init = copy(x0)

    function fg!(F,G,x)

        ll = 0.0
        if G !== nothing
            ll = optim_wrapper_fixed(x, G, data, lambda, prior_J, prior_theta, epsilon_J, epsilon_sigma)
        elseif F!== nothing
            ll = log_likelihood_fixed(x, data, lambda, prior_J, prior_theta, epsilon_J, epsilon_sigma)
        end

        return ll
    end

    ck_key = (kind=:fixed, d=data.d, lambda=lambda, prior_J=prior_J, prior_theta=prior_theta,
        epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma)
    ck = load_checkpoint(checkpoint, x_init, ck_key)
    resume = !isnothing(ck) && !isnothing(ck["current_x"])
    xs, it0 = resume ? (copy(ck["current_x"]), ck["current_iter"]) : (copy(x_init), 0)
    resume && println("resuming from checkpoint at iteration $it0")
    trace = isnothing(ck) ? NamedTuple[] : collect(NamedTuple, get(ck, "trace", NamedTuple[]))
    save_ck(x, it) = save_checkpoint(checkpoint; key=ck_key, x_init=x_init, done_r=NamedTuple[],
        done_x=Vector{Float64}[], current_x=x, current_iter=it, trace=trace)

    res, _ = optimize_checkpointed(fg!, xs, alg; iterations=iterations, it_done=it0,
        save=isnothing(checkpoint) ? nothing : save_ck, every=checkpoint_every,
        trace=trace, trace_extra=(restart=1,), trace_every=trace_every, stop_tol...)

    return res, (x_init=x_init, gamma_init=NaN, restarts=NamedTuple[],
        resumed_at=resume ? (restart=1, iteration=it0) : nothing, trace=trace)
end


function learn_gamma_unconstrained_optim(data::Data; x0=randn(npars_gamma(data.d)), initialize=-1,
    alg=Optim.LBFGS(), lambda=0.0, prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, epsilon_J=0.0, epsilon_sigma=0.0, g_tol=1e-8, f_tol=0.0, err_file="err_file")

    if initialize == 0
        init_id!(x0, d=data.d, init_gamma=true)
    elseif initialize>0
        init_cov!(x0, data.round[initialize].x, data.round[initialize].w, d=data.d, init_gamma=true)
    end

    function fg!(F,G,x)

        ll = 0.0
        if G !== nothing
            ll =  optim_wrapper_gamma(x, G, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
        elseif F!== nothing
            ll = log_likelihood_gamma(x, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
        end

        return ll
    end

    res = Optim.optimize(NLSolversBase.only_fg!(fg!), x0, alg, Optim.Options(g_tol=g_tol, f_tol=f_tol))

    return res
end


function optimize_gd!(data::Data; x=randn(npars_gamma(data.d)), initialize=-1, 
    lambda=0.0, prior_J=0.0, prior_theta=0.0, prior_gamma=0.0, epsilon_J=0.0, epsilon_sigma=0.0, 
    eta=0.001, iterations=1, verbose=false)

    ll_iter = fill(+Inf, iterations+1)
    g_iter = zeros(iterations+1)

    #setting initial condition for x
    if initialize == 0
        init_id!(x, d=data.d, init_gamma=1.0)
    elseif initialize>0
        init_cov!(x, data.round[initialize].x, data.round[initialize].w, d=data.d, init_gamma=inv(data.time[end]))
    end

    ll_iter[1] = log_likelihood_gamma(x, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
    g_x = zeros(npars_gamma(data.d))
    x_update = zeros(npars_gamma(data.d))
    for it in 1:iterations
        if verbose
            println("iteration $it/$iterations")
        end
        optim_wrapper_gamma(x, g_x, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
        g_iter[it] = maximum(abs.(g_x))
        x_update .= (x .- (eta * g_x))
        ll_iter[it+1] = log_likelihood_gamma(x_update, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
        if ll_iter[it+1] <= ll_iter[it]
            x .= x_update
        else
            println("Log-likelihood has increased. Optimization stopped.")
            break
        end
    end
    optim_wrapper_gamma(x, g_x, data, lambda, prior_J, prior_theta, prior_gamma, epsilon_J, epsilon_sigma)
    g_iter[end] = maximum(abs.(g_x))

    return ll_iter, g_iter
end