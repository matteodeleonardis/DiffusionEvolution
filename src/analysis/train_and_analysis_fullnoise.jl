"""
    run_fullnoise_analysis(; dataset, d, output_root, warm_root, lastout=false, scores=!lastout,
                           prior_N=nothing, iterations=nothing, checkpoint_every=600.0)

Fit the full-noise OU model (`src/learn_fullnoise.jl`, `M = L L'` symmetric positive
definite) for one (protein, setting, d), warm-started from the diagonal-mobility fit at
`warm_root` (`run_aniso_analysis` output: `.pars.jld2`, `.settings.jld2`,
`.optimization.log`). Every hyperparameter, the u prior and its centre included, is read
from that fit; the only new one is `prior_N` (penalty `prior_N ‖N‖²_F / d` on the
correlation factor of `M`, default `prior_J` of the fit). The warm start (`N = 0`) must
reproduce the diagonal fit's objective (aborts beyond 1e-8 relative).

Outputs in the format of the other drivers: `.pars.jld2` (`x_opt`, `M`, `L`, `xi`,
`x_aniso`, objective terms), `.settings.jld2` (`model = :fullnoise`, `prior_N`,
`warm_root`, `iso_root`), `.optimization.log`, `.trace.tsv` and, with `scores = true`,
the contact scores from `Γ` (unchanged mapping: the stationary law is `N(θ, Γ⁻¹)`).
"""
function run_fullnoise_analysis(; dataset::AbstractString, d::Int, output_root::AbstractString,
    warm_root=nothing, lastout::Bool=false, scores::Bool=!lastout, prior_N=nothing,
    iterations=nothing, checkpoint_every::Real=600.0, pca_cache=nothing)

    dataset in ("dhfr", "pse1") || error("unknown dataset $(dataset)")
    file_nat, file_wt, input_files, times = dataset == "dhfr" ? dhfr_files(lastout=lastout) :
                                                                pse1_files(lastout=lastout)
    println("full-noise model, $(dataset), d = $(d), rounds $(times)", lastout ? " (last round held out)" : "")
    isnothing(warm_root) && return run_fullnoise_scratch(; dataset, d, output_root, lastout, scores,
        prior_N, iterations, checkpoint_every, pca_cache)
    println("warm start (diagonal fit): ", warm_root)
    for ext in (".pars.jld2", ".settings.jld2")
        isfile(warm_root * ext) || error("missing diagonal fit $(warm_root * ext)")
    end
    an_settings = JLD2.load(warm_root * ".settings.jld2", "model_settings")
    is_aniso_settings(an_settings) || error("$(warm_root) is not an anisotropic (diagonal) fit")
    an_settings.d == d || error("the diagonal fit has d = $(an_settings.d), not $(d)")
    x_an = JLD2.load(warm_root * ".pars.jld2", "x_opt")

    λ = lambda_eff(an_settings)
    prior_J, prior_theta, prior_gamma = an_settings.prior_J, an_settings.prior_theta, an_settings.prior_gamma
    pN = isnothing(prior_N) ? prior_J : Float64(prior_N)
    ϵ_J, ϵ_Σ = an_settings.epsilon_J, an_settings.epsilon_sigma
    u_c = hasproperty(an_settings, :u_center) ? an_settings.u_center : 0.0
    iters = isnothing(iterations) ? an_settings.iterations : iterations
    stop_tol = (g_abstol = 1.0e-4, x_abstol = 1.0e-5, x_reltol = 1.0e-5)

    data, pca = process_data(file_nat, file_wt, input_files, times; whiten=an_settings.whiten,
        weight=an_settings.weight, d=d, extreme=an_settings.extreme, cache=pca_cache)

    # ---- warm start: N = 0 reproduces the diagonal fit ----
    gamma_min = estimate_gamma(data)
    an_terms = aniso_objective_terms(x_an, data, λ, prior_J, prior_theta, prior_gamma, ϵ_J, ϵ_Σ; u_center=u_c)
    x_init = full_x_from_aniso(x_an, d)
    init_terms = full_objective_terms(x_init, data, λ, prior_J, prior_theta, prior_gamma, pN, ϵ_J, ϵ_Σ; u_center=u_c)
    stored = read_stored_objective(warm_root * ".optimization.log")
    rel_an = abs(init_terms.total - an_terms.total) / abs(an_terms.total)
    rel_st = isnothing(stored) ? NaN : abs(init_terms.total - stored) / abs(stored)
    @printf("warm start: full %.15e, diagonal recomputed %.15e (rel %.1e), stored %s (rel %.1e)\n",
        init_terms.total, an_terms.total, rel_an, isnothing(stored) ? "n/a" : @sprintf("%.15e", stored), rel_st)
    rel_an < 1e-8 || error("the full-noise warm start does not reproduce the diagonal objective")
    (!isnothing(stored) && rel_st > 1e-8) && error("warm start differs from the stored diagonal objective by $(rel_st)")

    # ---- fit ----
    t0 = time()
    results, info = learn_full_optim(data, x_init; lambda=λ, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, prior_N=pN, epsilon_J=ϵ_J, epsilon_sigma=ϵ_Σ, iterations=iters,
        u_center=u_c, checkpoint=output_root * ".checkpoint.jld2", checkpoint_every=checkpoint_every, stop_tol...)
    wall = time() - t0
    x_opt = Optim.minimizer(results)
    terms = full_objective_terms(x_opt, data, λ, prior_J, prior_theta, prior_gamma, pN, ϵ_J, ϵ_Σ; u_center=u_c)
    Lf = full_L(x_opt, d)
    M = Lf * Lf'
    sM = sqrt.(diag(M))
    R = M ./ (sM * sM')
    offR = [R[i, j] for j in 1:d for i in j+1:d]
    J_opt = compute_J(x_opt, d, ϵ_J)
    ξ = full_rates(J_opt, Lf)
    counts = aniso_mode_counts(ξ, times)
    m_an = aniso_mobility(x_an, d)

    write_optimization_trace(output_root, info.trace; gamma=true)
    open(output_root * ".optimization.log", "w") do io
        print(io, "*** Optimization Results (full-noise M = L L') *** \n ", results, "\n")
        println(io, "converged: ", Optim.converged(results))
        println(io, "iterations: ", info.iterations)
        println(io, "objective: ", Optim.minimum(results))
        println(io, "wall time (s): ", wall)
        println(io, "warm start (diagonal fit): ", warm_root)
        println(io, "warm-start objective: ", init_terms.total, " (diagonal recomputed ", an_terms.total,
            ", stored ", isnothing(stored) ? "n/a" : stored, ", rel. diff ", rel_an, " / ", rel_st, ")")
        println(io, "objective terms, diagonal : ", an_terms)
        println(io, "objective terms, full     : ", terms)
        println(io, "Delta objective (full - diagonal): ", terms.total - an_terms.total)
        println(io, "Delta data term (full - diagonal): ", terms.data - an_terms.data)
        println(io, "prior_N: ", pN, "  (prior_N * |N|_F^2 / d)   |N|_F = ", norm(x_opt[full_n_range(d)]))
        println(io, "u prior centre: ", u_c)
        println(io, "diag(M): extrema ", extrema(diag(M)), "   diagonal-fit m: extrema ", extrema(m_an))
        println(io, "corr(M) off-diagonal: rms ", sqrt(mean(abs2, offR)), "  max |.| ", maximum(abs, offR))
        println(io, "rates xi: min ", minimum(ξ), "  max ", maximum(ξ))
        println(io, "times: ", times, "  saturated / frozen: ", counts)
        println(io, "evaluations with some v at bound: ", info.bound_evals, " / ", info.n_evals)
    end

    model_settings = merge(an_settings, (model=:fullnoise, num_params=length(x_opt), iterations=iters,
        prior_N=pN, warm_root=warm_root, iso_root=an_settings.warm_root))
    atomic_write(tmp -> jldsave(tmp; x_opt, gamma_min, M, L=Lf, xi=ξ, x_aniso=x_an, objective_terms=terms,
        aniso_objective_terms=an_terms, converged=Optim.converged(results), iterations=info.iterations,
        saturated=counts.saturated, frozen=counts.frozen, wall_time=wall,
        ratio_tvar=pca.tprinvar / pca.tvar), output_root * ".pars.jld2")
    atomic_write(tmp -> jldsave(tmp; model_settings), output_root * ".settings.jld2")
    @printf("done: objective %.10e -> %.10e (Delta %.3e, data %.3e), %d iterations, converged=%s, rms corr(M) %.3f\n",
        init_terms.total, terms.total, terms.total - init_terms.total, terms.data - an_terms.data,
        info.iterations, Optim.converged(results), sqrt(mean(abs2, offR)))

    if scores
        fasta_wt = readfasta(file_wt)
        wt = aa2int.(uppercase(fasta_wt[1][2]))
        Lseq = length(fasta_wt[1][2])
        J_tens, h_tens, _ = get_params_tens(x_opt[1:npars(d)], pca, d, ϵ_J, 21, Lseq; whiten=an_settings.whiten,
            eps_warning=1.0e-4, set_zero=false, gamma_param=gamma_param(an_settings))
        fz, fza, fw, fwa = compute_scores(J_tens, h_tens, wt, Lseq, output_root)
        contacts_file = dataset == "dhfr" ? joinpath(@__DIR__, "../../data/dhfr/contact_map.npy") :
                                            joinpath(@__DIR__, "../../data/pse1/contact_map.jld2")
        true_contacts = dataset == "dhfr" ? npzread(contacts_file) : JLD2.load(contacts_file)["contacts"]
        compute_ppv(fz, fza, fw, fwa, true_contacts, Lseq, output_root)
        print_contact_plot(fz, fza, fw, fwa, true_contacts, Lseq, output_root)
    end
    mark_training_done(output_root)
    return (results=results, info=info, terms=terms, M=M)
end


"""
    run_fullnoise_scratch(; dataset, d, output_root, lastout=false, scores=!lastout, prior_N=nothing, ...)

Full-noise fit from scratch, with the initialization of the isotropic trainings
(`train_and_analysis_dhfr/pse1`, `initialize = :natural`) carried over to M: J =
Diagonal(1 ./ nat_var), θ = 0, M = γ0·I with γ0 = `estimate_gamma(data)` (v = log γ0 / 2,
N = 0). Same hyperparameters and stopping rule as the isotropic drivers; u prior centred
on 0 (`prior_γ ‖2v‖²/d`, which is the isotropic `prior_γ (log γ)²` at M = γI); `prior_N`
defaults to `prior_J`. Outputs as `run_fullnoise_analysis` (`warm_root = nothing`).
"""
function run_fullnoise_scratch(; dataset::AbstractString, d::Int, output_root::AbstractString,
    lastout::Bool=false, scores::Bool=!lastout, prior_N=nothing, iterations=nothing,
    checkpoint_every::Real=600.0, pca_cache=nothing)

    file_nat, file_wt, input_files, times = dataset == "dhfr" ? dhfr_files(lastout=lastout) :
                                                                pse1_files(lastout=lastout)
    println("start: from scratch (isotropic :natural initialization, M = gamma0 I)")
    # hyperparameters of the isotropic drivers
    lambda, prior_J, prior_theta, prior_gamma = 1.0e-2, 0.01, 0.01, 1.0e-3
    ϵ_J, ϵ_Σ = 1e-9, 1e-12
    whiten, extreme, weight = false, false, false
    iters = isnothing(iterations) ? 5000 : iterations
    pN = isnothing(prior_N) ? prior_J : Float64(prior_N)
    stop_tol = (g_abstol = 1.0e-4, x_abstol = 1.0e-5, x_reltol = 1.0e-5)

    data, pca = process_data(file_nat, file_wt, input_files, times; whiten=whiten, weight=weight,
        d=d, extreme=extreme, cache=pca_cache)
    _, sigma_1 = fit_series(data, [1])
    λ = lambda * median(diag(sigma_1[1]))
    gamma_min = estimate_gamma(data)
    nat_var = natural_variances(pca, d; whiten=whiten, extreme=extreme)
    x_iso = zeros(npars_gamma(d))
    init_natural!(x_iso, nat_var, d=d, init_gamma=gamma_to_x(gamma_min, :exp))
    x_an = aniso_x_from_isotropic(x_iso, d; gamma_param=:exp)
    x_init = full_x_from_aniso(x_an, d)
    init_terms = full_objective_terms(x_init, data, λ, prior_J, prior_theta, prior_gamma, pN, ϵ_J, ϵ_Σ)
    @printf("gamma0 = %.6e, lambda_eff = %.6e, initial objective %.10e\n", gamma_min, λ, init_terms.total)

    t0 = time()
    results, info = learn_full_optim(data, x_init; lambda=λ, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, prior_N=pN, epsilon_J=ϵ_J, epsilon_sigma=ϵ_Σ, iterations=iters,
        u_center=0.0, checkpoint=output_root * ".checkpoint.jld2", checkpoint_every=checkpoint_every, stop_tol...)
    wall = time() - t0
    x_opt = Optim.minimizer(results)
    terms = full_objective_terms(x_opt, data, λ, prior_J, prior_theta, prior_gamma, pN, ϵ_J, ϵ_Σ)
    Lf = full_L(x_opt, d)
    M = Lf * Lf'
    sM = sqrt.(diag(M))
    R = M ./ (sM * sM')
    offR = [R[i, j] for j in 1:d for i in j+1:d]
    ξ = full_rates(compute_J(x_opt, d, ϵ_J), Lf)
    counts = aniso_mode_counts(ξ, times)

    write_optimization_trace(output_root, info.trace; gamma=true)
    open(output_root * ".optimization.log", "w") do io
        print(io, "*** Optimization Results (full-noise M = L L', from scratch) *** \n ", results, "\n")
        println(io, "converged: ", Optim.converged(results))
        println(io, "iterations: ", info.iterations)
        println(io, "objective: ", Optim.minimum(results))
        println(io, "wall time (s): ", wall)
        println(io, "start: isotropic :natural initialization, M = gamma0 I, gamma0 = ", gamma_min)
        println(io, "initial objective terms: ", init_terms)
        println(io, "objective terms, full     : ", terms)
        println(io, "prior_N: ", pN, "  (prior_N * |N|_F^2 / d)   |N|_F = ", norm(x_opt[full_n_range(d)]))
        println(io, "diag(M): extrema ", extrema(diag(M)))
        println(io, "corr(M) off-diagonal: rms ", sqrt(mean(abs2, offR)), "  max |.| ", maximum(abs, offR))
        println(io, "rates xi: min ", minimum(ξ), "  max ", maximum(ξ))
        println(io, "times: ", times, "  saturated / frozen: ", counts)
        println(io, "evaluations with some v at bound: ", info.bound_evals, " / ", info.n_evals)
    end

    model_settings = (weight=weight, fixed=false, whiten=whiten, extreme=extreme, d=d, initialize=:natural,
        lambda=lambda, prior_J=prior_J, prior_theta=prior_theta, prior_gamma=prior_gamma,
        epsilon_J=ϵ_J, epsilon_sigma=ϵ_Σ, num_params=length(x_opt), lambda_relative=true, lambda_eff=λ,
        gamma_param=:exp, n_restarts=1, iterations=iters, n_train_rounds=length(times), gamma_init=gamma_min,
        model=:fullnoise, u_bound=ANISO_U_BOUND, u_prior=:sum_u2, u_center=0.0, prior_N=pN,
        warm_root=nothing, iso_root=nothing)
    atomic_write(tmp -> jldsave(tmp; x_opt, gamma_min, M, L=Lf, xi=ξ, objective_terms=terms,
        converged=Optim.converged(results), iterations=info.iterations,
        saturated=counts.saturated, frozen=counts.frozen, wall_time=wall,
        ratio_tvar=pca.tprinvar / pca.tvar), output_root * ".pars.jld2")
    atomic_write(tmp -> jldsave(tmp; model_settings), output_root * ".settings.jld2")
    @printf("done: objective %.10e -> %.10e, %d iterations, converged=%s, rms corr(M) %.3f\n",
        init_terms.total, terms.total, info.iterations, Optim.converged(results), sqrt(mean(abs2, offR)))

    if scores
        fasta_wt = readfasta(file_wt)
        wt = aa2int.(uppercase(fasta_wt[1][2]))
        Lseq = length(fasta_wt[1][2])
        J_tens, h_tens, _ = get_params_tens(x_opt[1:npars(d)], pca, d, ϵ_J, 21, Lseq; whiten=whiten,
            eps_warning=1.0e-4, set_zero=false, gamma_param=:exp)
        fz, fza, fw, fwa = compute_scores(J_tens, h_tens, wt, Lseq, output_root)
        contacts_file = dataset == "dhfr" ? joinpath(@__DIR__, "../../data/dhfr/contact_map.npy") :
                                            joinpath(@__DIR__, "../../data/pse1/contact_map.jld2")
        true_contacts = dataset == "dhfr" ? npzread(contacts_file) : JLD2.load(contacts_file)["contacts"]
        compute_ppv(fz, fza, fw, fwa, true_contacts, Lseq, output_root)
        print_contact_plot(fz, fza, fw, fwa, true_contacts, Lseq, output_root)
    end
    mark_training_done(output_root)
    return (results=results, info=info, terms=terms, M=M)
end
