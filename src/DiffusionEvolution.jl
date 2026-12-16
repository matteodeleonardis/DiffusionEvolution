module DiffusionEvolution

    using LinearAlgebra, Flux, NLopt, StatsBase, Optim, Distributions, FastaIO, BioSeqInt, MultivariateStats, PlmDCA, NPZ, Random, JLD2, Zygote
    using PyPlot, PottsGauge, LogExpFunctions, DelimitedFiles, Printf, NLSolversBase, ArgParse, HypothesisTests

    import PyPlot.subplots
    subplots(x, y ,d; kwargs...) = PyPlot.subplots(x, y; figsize=(d*y, d*x), kwargs...)

    const Pars = Vector{Float64}
    const log2pi = log(2.0*π)

    include("data.jl")
    export collect_data, Data, data_entropy, build_pca_cache

    include("parameters.jl")
    export which_par

    include("anisotropic_diffusion.jl")
    export diffusion_kernel, ou_covariance, isotropic_diffusion, project_psd,
           fit_diffusion, fit_diffusion_scale, mutational_diffusion

    include("anisotropic_mobility.jl")
    export MobilityRound, mobility_from_u, u_from_mobility, aniso_moments, aniso_cost,
           aniso_objective, fit_mobility, check_mobility_gradient

    include("learn.jl")
    export learn_nlopt, iterative_maximization, optimize_pars_gd!, learn_optim, line_search_optimization

    include("learn_gamma.jl")
    export learn_gamma_nlopt, learn_gamma_optim, learn_fixed_optim, learn_gamma_unconstrained_optim, optimize_gd!

    include("learn_anisotropic.jl")
    export npars_aniso, aniso_x_from_isotropic, aniso_data_term, log_likelihood_aniso,
           aniso_objective_terms, isotropic_objective_terms, learn_aniso_optim,
           check_aniso_gradient, aniso_rates, aniso_mode_counts, simulate_ou_aniso, is_aniso_settings, aniso_kernel, log_likelihood_variants_aniso, transition_probability_aniso

    include("learn_fullnoise.jl")
    export npars_full, full_x_from_aniso, full_L, full_M, full_kernel, full_rates, full_data_term,
           full_objective_terms, log_likelihood_full, learn_full_optim, check_full_gradient,
           is_fullnoise_settings, log_likelihood_variants_full, transition_probability_full

    include("learn_gamma_l1.jl")
    export learn_gamma_nlopt_l1, learn_gamma_optim_l1, optimize_gd_l1!

    include("learn_small_gamma.jl")
    export learn_small_gamma_nlopt, optimize_small_gamma_gd!, learn_small_gamma_optim

    include("utils.jl")
    export compute_energy, compute_weight, get_potts_params, compute_entropy, hist2d_with_marginals, derivative_nonuniform

    include("inference.jl")
    export infer_series, fit_series, get_params_tens, log_likelihood_variants, infer_training_signs

    include("contacts.jl")
    export compute_norm, corr_APC, compute_true_positives, compute_frob_norm, contact_plot

    include("analysis.jl")
    export compute_scores, print_contact_plot, compute_ppv, plot_distribution, plot_gamma

    #simulation
    include("simulate/simulate_ou.jl")
    export random_pars, simulate_ou_process

    """
        initialization_diagnostics(data, nat_var, gamma0)

    Sanity checks of the natural-sequence initialization (printed and written to the
    `.optimization.log`):
    - natural PCA variances λ_k vs the per-PC variances of the training rounds;
    - `max_k γ₀ t_last / λ_k`: ≪ 1 means every mode starts in the diffusive regime;
    - for every round, cosine and norm ratio between the drift predicted at
      initialization, `-γ₀ t x₀ ./ λ`, and the observed displacement of the round mean
      from the wild type.
    """
    function initialization_diagnostics(data, nat_var, gamma0)
        mu, sigma = fit_series(data)
        round_var = [diag(sigma[t]) for t in eachindex(data.round)]
        max_round_var = maximum(maximum.(round_var))
        relax = gamma0 * data.time[end] ./ nat_var
        cosines = zeros(length(data.round))
        ratios = zeros(length(data.round))
        for t in eachindex(data.round)
            pred = -gamma0 * data.time[t] .* data.x0 ./ nat_var
            obs = mu[t] .- data.x0
            cosines[t] = dot(pred, obs) / (norm(pred) * norm(obs))
            ratios[t] = norm(pred) / norm(obs)
        end
        return (nat_var_max=maximum(nat_var), nat_var_min=minimum(nat_var),
            median_round_var=[median(v) for v in round_var], max_round_var=max_round_var,
            max_relax=maximum(relax), drift_cosine=cosines, drift_norm_ratio=ratios)
    end

    function print_initialization_diagnostics(io, diag_init, data)
        println(io, "*** Initialization diagnostics (natural-sequence equilibrium) ***")
        println(io, "natural PCA variances lambda_k: max = ", diag_init.nat_var_max, ", min = ", diag_init.nat_var_min)
        println(io, "per-PC variance of the training rounds: median per round = ", diag_init.median_round_var,
            ", max = ", diag_init.max_round_var)
        println(io, "min lambda_k / max round variance = ", diag_init.nat_var_min / diag_init.max_round_var,
            "  (>> 1: initial equilibrium compatible with the data)")
        println(io, "max_k gamma0 * t_last / lambda_k = ", diag_init.max_relax, "  (<< 1: diffusive regime)")
        for t in eachindex(data.time)
            @printf(io, "t=%d: cos(predicted drift, observed displacement) = %.3f, |pred|/|obs| = %.3f\n",
                data.time[t], diag_init.drift_cosine[t], diag_init.drift_norm_ratio[t])
        end
        println(io)
    end

    """
        learn(file_nat, file_wt, file_rounds, times; opt_pkg, d, ...)

    Project the data on the top-d PCs of the natural sequences and fit the OU model.

    Options introduced with the revision (the defaults are the new behaviour; old models
    are recognised by the absence of the fields in `model_settings`):
    - `lambda_relative=true`: the floor of the covariance is
      `lambda_eff = lambda * median(diag(weighted cov of round 1 in PCA space))`
      instead of `lambda` itself;
    - `gamma_param=:exp`: γ = exp(x[γ]) (`:logistic` for the old γ = logistic(x[γ]));
    - `initialize=:natural`: start from the natural sequences as equilibrium and
      γ₀ = `estimate_gamma(data)` (an Int k > 0 starts from round k, 0 from J = I);
    - `n_restarts=1`: number of fits from γ₀ scaled on a log grid (1 = no restart);
    - `iterations=5000`: Optim iteration limit.
    - `checkpoint=nothing`: file where the Optim fit saves its progress every
      `checkpoint_every` seconds and resumes from if it exists (see `learn_gamma_optim`).

    Returns `(results, model_settings, gamma_min_empirical, data, pca, info)`, with
    `info` holding the initial parameters, the restarts and the initialization
    diagnostics.
    """
    function learn(file_nat, file_wt, file_rounds, times; 

        # options for data processing
        weight=false, whiten=false, extreme=false, fixed=false,

        # generic options
        opt_pkg::Symbol, initialize=:natural,  
        lambda=0.01, prior_J=0.0001, prior_theta=0.0001, prior_gamma=0.0001, epsilon_J=1.0e-9, epsilon_sigma=1.0e-12, d=1,
        lambda_relative::Bool=true, gamma_param::Symbol=:exp, n_restarts::Int=1, iterations::Int=5000,
        checkpoint=nothing, checkpoint_every::Real=600.0, pca_cache=nothing, trace_every::Int=1,

        # optimization options for NLopt
        nlopt_alg=:LD_LBFGS,  
        maxtime=-1, maxeval=-1,

        # optimization options for Optim
        optim_alg=Optim.LBFGS(), 
        
        #tolerance for stopping criteria
        stop_tol...)

        @assert opt_pkg in [:NLopt, :Optim] "Only :NLopt and :Optim are allowed for [opt_pkg] option."
        @assert gamma_param in (:logistic, :exp) "gamma_param must be :logistic or :exp"
        println("Whitening set to: ", whiten)

        data, pca = process_data(file_nat, file_wt, file_rounds, times; whiten=whiten, weight=weight,
                                d=d, extreme=extreme, cache=pca_cache)

        # effective floor of the covariance (change 1)
        _, sigma_1 = fit_series(data, [1])
        median_var_round1 = median(diag(sigma_1[1]))
        lambda_eff = lambda_relative ? lambda * median_var_round1 : lambda
        println("lambda = ", lambda, " (relative = ", lambda_relative, "), median per-PC variance of round 1 = ",
            median_var_round1, " -> lambda_eff = ", lambda_eff)

        gamma_min_empirical = estimate_gamma(data)
        nat_var = natural_variances(pca, d; whiten=whiten, extreme=extreme)
        diag_init = initialization_diagnostics(data, nat_var, gamma_min_empirical)
        if initialize === :natural
            print_initialization_diagnostics(stdout, diag_init, data)
        end

        if opt_pkg == :NLopt
            @assert gamma_param == :logistic && initialize !== :natural "The NLopt path only supports the old options (gamma_param=:logistic, integer initialize)."
            results =learn_gamma_nlopt(data; x0=x0, initialize=initialize, 
                lambda=lambda_eff, prior_J=prior_J, prior_theta=prior_theta, prior_gamma=prior_gamma, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma,
                alg=nlopt_alg, maxtime=maxtime, maxeval=maxeval, stop_tol...)
            info = (x_init=results.x_start, gamma_init=NaN, restarts=NamedTuple[])
        elseif opt_pkg == :Optim
            if fixed == false
                results, info = learn_gamma_optim(data; initialize=initialize, 
                    lambda=lambda_eff, prior_J=prior_J, prior_theta=prior_theta, prior_gamma=prior_gamma, 
                    epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma, 
                    gamma_param=gamma_param, gamma_init=gamma_min_empirical, nat_var=nat_var,
                    n_restarts=n_restarts, iterations=iterations,
                    checkpoint=checkpoint, checkpoint_every=checkpoint_every, trace_every=trace_every,
                    alg=optim_alg, stop_tol...)
            else
                results, info = learn_fixed_optim(data; initialize=initialize, 
                    lambda=lambda_eff, prior_J=prior_J, prior_theta=prior_theta,
                    epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma, nat_var=nat_var, iterations=iterations,
                    checkpoint=checkpoint, checkpoint_every=checkpoint_every, trace_every=trace_every,
                    alg=optim_alg, stop_tol...)
            end
        end

        num_params = length(results.minimizer)
        model_settings = (weight=weight, fixed=fixed, whiten=whiten, extreme=extreme, d=d, initialize=initialize,
                            lambda=lambda, prior_J=prior_J, prior_theta=prior_theta, prior_gamma=prior_gamma, 
                            epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma, num_params=num_params,
                            lambda_relative=lambda_relative, lambda_eff=lambda_eff, gamma_param=gamma_param,
                            n_restarts=n_restarts, iterations=iterations, n_train_rounds=length(times),
                            gamma_init=info.gamma_init)

        info = merge(info, (diag_init=diag_init, nat_var=nat_var))
        return results, model_settings, gamma_min_empirical, data, pca, info
    end

    export learn

    include("analysis/train_and_analysis_dhfr.jl")
    export run_analysis_dhfr, dhfr_files

    include("analysis/train_and_analysis_pse1.jl")
    export run_analysis_pse1, pse1_files

    include("analysis/train_and_analysis_aniso.jl")
    export run_aniso_analysis

    include("analysis/train_and_analysis_fullnoise.jl")
    export run_fullnoise_analysis

    include("analysis/plmdca_dhfr.jl")
    export run_plmdca_analysis_dhfr

    include("analysis/evcouplings_dhfr.jl")
    export run_evcouplings_analysis_dhfr

    include("analysis/plmdca_pse1.jl")
    export run_plmdca_analysis_pse1

    include("analysis/evcouplings_pse1.jl")
    export run_evcouplings_analysis_pse1

    include("simulate/random_experiment.jl")
    export generate_random_data

    include("analysis/train_and_analysis_random_dhfr.jl")
    export run_analysis_random_dhfr

    include("analysis/low_rank_mf_dhfr.jl")
    export run_low_rank_mf_analysis_dhfr

    include("analysis/low_rank_mf_pse1.jl")
    export run_low_rank_mf_analysis_pse1

    include("analysis/J_divergence.jl")
    export J_divergence

    include("analysis/reprint_inference_dhfr.jl")
    export reprint_inference_dhfr

    include("analysis/reprint_inference_pse1.jl")
    export reprint_inference_pse1

    include("analysis/phmm.jl")
    export ProfileHMM, fit_phmm, score_phmm, run_phmm_analysis, check_phmm_assumptions

    include("analysis/rand_seq_analysis_utils.jl")
    include("analysis/rand_seq_analysis_core.jl")
    export get_random_samples, save_random_samples, load_random_samples, random_samples_dir

    include("analysis/rand_seq_analysis_dhfr.jl")
    export rand_seq_analysis_dhfr

    include("analysis/rand_seq_analysis_pse1.jl")
    export rand_seq_analysis_pse1

    include("main.jl")
    export main
end
