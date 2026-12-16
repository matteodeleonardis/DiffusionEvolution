"""
    read_stored_objective(log_path)

The `objective:` line of an isotropic `.optimization.log` (`nothing` if absent).
"""
function read_stored_objective(log_path::AbstractString)
    isfile(log_path) || return nothing
    for line in eachline(log_path)
        m = match(r"^objective:\s*(\S+)", line)
        isnothing(m) || return parse(Float64, m.captures[1])
    end
    return nothing
end


"""
    run_aniso_analysis(; dataset, d, output_root, warm_root, lastout=false, scores=!lastout,
                       pca_cache=nothing, iterations=nothing, checkpoint_every=600.0)

Fit the anisotropic-mobility OU model (`src/learn_anisotropic.jl`) for one
(protein, setting, d), warm-started from the isotropic fit stored at `warm_root`
(`<warm_root>.pars.jld2`, `.settings.jld2`, `.optimization.log`), and save it in the
isotropic format under `output_root`.

Every hyperparameter (λ, its effective value, the priors, ϵ_J, ϵ_Σ, the iteration limit)
is read from the stored isotropic settings, and the stopping rule is the one of the
isotropic fits, so the two models differ only in γ → diag(m) (§6.1). Before fitting, the
objective at the warm start is compared with the stored isotropic objective and the run
aborts if they disagree beyond 1e-8 relative (acceptance test 1 on the real data).

Outputs: `.pars.jld2` (`x_opt` = `[x_J; θ; u]`, `m`, `u`, `xi`, `gamma_min`,
`ratio_tvar`, `x_iso`), `.settings.jld2` (`model_settings` of the isotropic fit with
`model = :anisotropic` and the anisotropic fields added), `.optimization.log`,
`.trace.tsv`, `.spectrum.tsv` (per mode: rate ξ_k, ξ_k t_min, ξ_k t_max; per PC: m_i, u_i)
and, with `scores = true`, the contact scores / PPV / contact plot exactly as the
isotropic driver writes them.
"""
function run_aniso_analysis(; dataset::AbstractString, d::Int, output_root::AbstractString,
    warm_root::AbstractString, lastout::Bool=false, scores::Bool=!lastout, pca_cache=nothing,
    iterations=nothing, checkpoint_every::Real=600.0, u_prior::Symbol=:zero)

    u_prior in (:zero, :gamma0) || error("u_prior must be :zero or :gamma0 (got $(u_prior))")

    dataset in ("dhfr", "pse1") || error("unknown dataset $(dataset)")
    file_nat, file_wt, input_files, times = dataset == "dhfr" ? dhfr_files(lastout=lastout) :
                                                                pse1_files(lastout=lastout)
    println("anisotropic model, $(dataset), d = $(d), training on rounds $(times)",
        lastout ? " (last round held out)" : " (full data set)")
    println("warm start: ", warm_root)

    # ---- the isotropic fit this one extends ----
    for ext in (".pars.jld2", ".settings.jld2")
        isfile(warm_root * ext) || error("missing isotropic fit $(warm_root * ext)")
    end
    iso_settings = JLD2.load(warm_root * ".settings.jld2", "model_settings")
    x_iso = JLD2.load(warm_root * ".pars.jld2", "x_opt")
    iso_settings.d == d || error("the isotropic fit at $(warm_root) has d = $(iso_settings.d), not $(d)")
    iso_settings.fixed && error("the isotropic fit at $(warm_root) has γ fixed: no γ to warm start from")
    gp = gamma_param(iso_settings)
    gp === :exp || error("warm start needs a γ = exp(⋅) isotropic fit (got $(gp))")
    n_train_rounds(iso_settings) == length(times) ||
        error("the isotropic fit was trained on $(n_train_rounds(iso_settings)) rounds, this run on $(length(times))")

    whiten, weight, extreme = iso_settings.whiten, iso_settings.weight, iso_settings.extreme
    λ = lambda_eff(iso_settings)
    prior_J, prior_theta, prior_gamma = iso_settings.prior_J, iso_settings.prior_theta, iso_settings.prior_gamma
    ϵ_J, ϵ_Σ = iso_settings.epsilon_J, iso_settings.epsilon_sigma
    iters = isnothing(iterations) ? iso_settings.iterations : iterations
    stop_tol = (g_abstol = 1.0e-4, x_abstol = 1.0e-5, x_reltol = 1.0e-5)   # as the isotropic drivers

    data, pca = process_data(file_nat, file_wt, input_files, times; whiten=whiten, weight=weight,
        d=d, extreme=extreme, cache=pca_cache)
    gamma_min = estimate_gamma(data)

    # ---- warm start and acceptance test 1 on the real data ----
    iso_terms = isotropic_objective_terms(x_iso, data, λ, prior_J, prior_theta, prior_gamma, ϵ_J, ϵ_Σ;
        gamma_param=gp)
    x_init = aniso_x_from_isotropic(x_iso, d; gamma_param=gp)
    γ0 = get_gamma(x_iso, d; param=gp)
    u_c = u_prior === :gamma0 ? log(γ0) : 0.0
    init_terms = aniso_objective_terms(x_init, data, λ, prior_J, prior_theta, prior_gamma, ϵ_J, ϵ_Σ;
        u_center=u_c)
    # with u_prior = :gamma0 the u prior vanishes at the warm start: compare with the
    # isotropic γ prior put back (identical to init_terms.total for u_prior = :zero)
    init_cmp = init_terms.total - init_terms.prior_gamma + iso_terms.prior_gamma
    stored = read_stored_objective(warm_root * ".optimization.log")
    rel_iso = abs(init_cmp - iso_terms.total) / abs(iso_terms.total)
    rel_stored = isnothing(stored) ? NaN : abs(init_cmp - stored) / abs(stored)
    @printf("warm start: gamma0 = %.6e\n", γ0)
    @printf("  isotropic objective (recomputed) = %.15e\n", iso_terms.total)
    @printf("  isotropic objective (stored)     = %s\n", isnothing(stored) ? "n/a" : @sprintf("%.15e", stored))
    @printf("  anisotropic objective at u=log(gamma0) = %.15e  (u prior %s; with the isotropic γ prior %.15e: rel. diff %.2e vs recomputed, %.2e vs stored)\n",
        init_terms.total, u_prior, init_cmp, rel_iso, rel_stored)
    rel_iso < 1e-8 || error("the anisotropic objective at the warm start does not reproduce the isotropic one")
    if !isnothing(stored) && rel_stored > 1e-8
        # the stored value is printed with full precision by write_optimization_log; a mismatch
        # means the data/PCA differ from those of the isotropic fit
        error("the warm-start objective differs from the stored isotropic objective by $(rel_stored) (relative): " *
              "different data or PCA than the isotropic fit?")
    end

    # ---- fit ----
    t0 = time()
    results, info = learn_aniso_optim(data, x_init; lambda=λ, prior_J=prior_J, prior_theta=prior_theta,
        prior_gamma=prior_gamma, epsilon_J=ϵ_J, epsilon_sigma=ϵ_Σ, iterations=iters, u_center=u_c,
        checkpoint=output_root * ".checkpoint.jld2", checkpoint_every=checkpoint_every, stop_tol...)
    wall = time() - t0

    x_opt = Optim.minimizer(results)
    g_res = zeros(length(x_opt))
    ll_opt = optim_wrapper_aniso(x_opt, g_res, data, λ, prior_J, prior_theta, prior_gamma, ϵ_J, ϵ_Σ;
        u_center=u_c)
    terms = aniso_objective_terms(x_opt, data, λ, prior_J, prior_theta, prior_gamma, ϵ_J, ϵ_Σ;
        u_center=u_c)
    u = aniso_u(x_opt, d)
    m = mobility_from_logm(u)
    J_opt = compute_J(x_opt, d, ϵ_J)
    ξ = aniso_rates(J_opt, m)
    ξ_iso = γ0 .* eigvals(Symmetric(compute_J(x_iso, d, ϵ_J)))
    counts = aniso_mode_counts(ξ, times)
    counts_iso = aniso_mode_counts(ξ_iso, times)
    hits = aniso_bound_hits(u)

    # ---- outputs ----
    write_optimization_trace(output_root, info.trace; gamma=true)
    open(output_root * ".spectrum.tsv", "w") do io
        println(io, "k\txi\txi_tmin\txi_tmax\txi_iso\tpc\tm\tu")
        for k in 1:d
            @printf(io, "%d\t%.10e\t%.6e\t%.6e\t%.10e\t%d\t%.10e\t%.10e\n", k, ξ[k],
                ξ[k] * minimum(times), ξ[k] * maximum(times), ξ_iso[k], k, m[k], u[k])
        end
    end
    open(output_root * ".optimization.log", "w") do io
        print(io, "*** Optimization Results (anisotropic mobility) *** \n ", results, "\n")
        println(io, "converged: ", Optim.converged(results))
        println(io, "iterations: ", info.iterations)
        isnothing(info.resumed_at) || println(io, "resumed from checkpoint at iteration ", info.resumed_at.iteration)
        println(io, "objective: ", Optim.minimum(results))
        println(io, "wall time (s): ", wall)
        println(io, "warm start: ", warm_root)
        println(io, "warm-start objective: ", init_terms.total, " (isotropic recomputed ", iso_terms.total,
            ", stored ", isnothing(stored) ? "n/a" : stored, ", rel. diff ", rel_iso, " / ", rel_stored, ")")
        println(io, "objective terms, isotropic : ", iso_terms)
        println(io, "objective terms, anisotropic: ", terms)
        println(io, "u prior: ", u_prior, " (prior_gamma * sum((u - u_center)^2) / d, u_center = ", u_c, ")")
        println(io, "Delta objective (aniso - iso): ", terms.total - iso_terms.total,
            u_prior === :gamma0 ? "  (different γ/u priors: compare the data and data+J+θ deltas)" : "")
        println(io, "Delta data+prior_J+prior_theta (aniso - iso): ",
            (terms.data + terms.prior_J + terms.prior_theta) - (iso_terms.data + iso_terms.prior_J + iso_terms.prior_theta))
        println(io, "Delta data term (aniso - iso): ", terms.data - iso_terms.data,
            "  (data term = -2 log-likelihood / d up to the 1/d normalisation of ou_data_term)")
        println(io, "gamma0 (isotropic): ", γ0, "   log(gamma0) = ", log(γ0))
        println(io, "sd(u): ", std(u), "   mean(u): ", mean(u), "   max m / min m: ", maximum(m) / minimum(m))
        println(io, "extrema m: ", extrema(m))
        println(io, "u bound: ±", ANISO_U_BOUND, "   u at bound (final): ", hits,
            "   evaluations with some u at bound: ", info.bound_evals, " / ", info.n_evals)
        println(io, "rates xi (anisotropic): min ", minimum(ξ), "  max ", maximum(ξ))
        println(io, "rates xi (isotropic)  : min ", minimum(ξ_iso), "  max ", maximum(ξ_iso))
        println(io, "times: ", times, "  saturated (xi t_min > 5) / frozen (xi t_max < 0.1): anisotropic ",
            counts, ", isotropic ", counts_iso)
        println(io, "max |g|: ", maximum(abs, g_res), "   (objective recomputed ", ll_opt, ")")
        println(io)
        print(io, "ISOTROPIC MODEL SETTINGS: \n ")
        for (name, value) in pairs(iso_settings)
            println(io, "$(name): $(value)")
        end
    end

    model_settings = merge(iso_settings, (model=:anisotropic, num_params=length(x_opt), iterations=iters,
        u_bound=ANISO_U_BOUND, u_prior=(u_prior === :gamma0 ? :sum_u_minus_loggamma0_2 : :sum_u2), u_center=u_c, warm_root=warm_root, gamma_iso=γ0))
    ratio_tvar = pca.tprinvar / pca.tvar
    atomic_write(tmp -> jldsave(tmp; x_opt, gamma_min, ratio_tvar, m, u, xi=ξ, x_iso,
        objective_terms=terms, iso_objective_terms=iso_terms, converged=Optim.converged(results),
        iterations=info.iterations, bound_hits=hits, bound_evals=info.bound_evals,
        saturated=counts.saturated, frozen=counts.frozen, wall_time=wall), output_root * ".pars.jld2")
    atomic_write(tmp -> jldsave(tmp; model_settings), output_root * ".settings.jld2")

    @printf("done: objective %.10e -> %.10e (Delta %.3e), %d iterations, converged=%s\n",
        init_terms.total, terms.total, terms.total - init_terms.total, info.iterations, Optim.converged(results))
    @printf("      sd(u) = %.3e, max m/min m = %.3e, saturated/frozen = %d/%d (isotropic %d/%d), u at bound = %d\n",
        std(u), maximum(m) / minimum(m), counts.saturated, counts.frozen, counts_iso.saturated, counts_iso.frozen, hits)

    if scores
        # couplings/fields depend on J and θ only (Eqs. (3), (11), (12) unchanged)
        fasta_wt = readfasta(file_wt)
        wt = aa2int.(uppercase(fasta_wt[1][2]))
        L = length(fasta_wt[1][2])
        J_tens, h_tens, _ = get_params_tens(x_opt[1:npars(d)], pca, d, ϵ_J, 21, L; whiten=whiten,
            eps_warning=1.0e-4, set_zero=false, gamma_param=gp)
        fz, fza, fw, fwa = compute_scores(J_tens, h_tens, wt, L, output_root)
        contacts_file = dataset == "dhfr" ? joinpath(@__DIR__, "../../data/dhfr/contact_map.npy") :
                                            joinpath(@__DIR__, "../../data/pse1/contact_map.jld2")
        true_contacts = dataset == "dhfr" ? npzread(contacts_file) : JLD2.load(contacts_file)["contacts"]
        compute_ppv(fz, fza, fw, fwa, true_contacts, L, output_root)
        print_contact_plot(fz, fza, fw, fwa, true_contacts, L, output_root)
    else
        println("scores=false: skipping the Potts tensors, contact scores and PPV")
    end

    mark_training_done(output_root)
    return (results=results, info=info, terms=terms, iso_terms=iso_terms, init_terms=init_terms,
        m=m, u=u, xi=ξ, counts=counts)
end
