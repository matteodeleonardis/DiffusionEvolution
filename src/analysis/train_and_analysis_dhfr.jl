"""
    dhfr_files(; lastout=false)

`(file_nat, file_wt, input_files, times)` of the DHFR fits: the natural sequences, the
wild type, the round alignments used for training and their generations. `lastout=true`
drops the last experimental round (generation 15). The single definition used both by
`run_analysis_dhfr` and by the PCA cache, so the two cannot drift apart.
"""
function dhfr_files(; lastout::Bool=false)
    data_dir = joinpath(@__DIR__, "../../data")
    file_wt = joinpath(data_dir, "dhfr/mDHFR.fasta")
    all_files = [joinpath(data_dir, "dhfr/Round$(i)_Q15_C10_aa.aln") for i in 1:5]
    push!(all_files, joinpath(data_dir, "dhfr/Gen15_aa.aln"))
    all_times = [1, 2, 3, 4, 5, 15]            # must match all_files
    file_nat = joinpath(data_dir, "dhfr/mDHFR_clean.fasta")
    n = lastout ? length(all_files) - 1 : length(all_files)
    return file_nat, file_wt, all_files[1:n], all_times[1:n]
end


"""
    run_analysis_dhfr(; d, opt_pkg, output_root, contacts_file, lastout=false, scores=!lastout, ...)

Fit the OU model to the DHFR rounds and run the per-model analyses.

`lastout=true` trains on the same data minus the last experimental round (rounds
1-5, round 15 held out) — the "lastout" models used for the trajectory /
random-sequence analysis. `scores` controls the Potts-tensor part (contact
scores, PPV, contact plot); it defaults to `false` for a lastout run, which needs
only `.pars.jld2` / `.settings.jld2` for `random_seq_analysis`.
"""
function run_analysis_dhfr(;d, opt_pkg, output_root, contacts_file, checkpoint_every=600.0,
        lastout::Bool=false, scores::Bool=!lastout, pca_cache=nothing)
    # d=2
    # opt_pkg=:Optim
    # output_root="/home/matteo/.julia/dev/DiffusionEvolution/analysis/test_results/test"
    # contacts_file="/home/matteo/Projects/mDHFR/contacts_prediction/contact_map.npy"

    file_nat, file0, input_files, times = dhfr_files(lastout=lastout)

    println(lastout ? "training on rounds $(times) (last round held out)" :
                      "training on rounds $(times) (full data set)")

    #training
    lambda = 1.0e-2              # relative to the median round-1 per-PC variance (see lambda_relative)
    lambda_relative = true     # lambda is a fraction of the round-1 PCA variance (change 1)
    gamma_param = :exp         # gamma = exp(x) instead of logistic(x)  (change 2)
    n_restarts = 1             # single optimization, as now; >1 enables the gamma restarts
    initialize = :natural      # natural sequences as equilibrium, gamma0 = estimate_gamma(data)
    iterations = 5000          # Optim iteration limit
    trace_every = 1            # record the objective in the .trace.tsv every N L-BFGS iterations
    epsilon_J = 1e-9
    epsilon_sigma = 1e-12
    prior_J = 0.01
    prior_theta = 0.01
    prior_gamma = 1.0e-3 # prior_gamma * (log gamma)^2: ~1% of the objective at gamma ~ 7e-4
    whiten = false
    fixed = false
    extreme = false

    #stopping criteria
    stop_tol = (g_abstol = 1.0e-4, x_abstol = 1.0e-5, x_reltol = 1.0e-5)

    results, model_settings, gamma_min, data, pca, info = DiffusionEvolution.learn(file_nat, file0, input_files, times;
        fixed=fixed, whiten=whiten, extreme=extreme, weight=false, opt_pkg=opt_pkg, d=d, initialize=initialize, 
        prior_J=prior_J, prior_theta=prior_theta, prior_gamma=prior_gamma,
        lambda=lambda, lambda_relative=lambda_relative, gamma_param=gamma_param,
        n_restarts=n_restarts, iterations=iterations, trace_every=trace_every,
        checkpoint=output_root * ".checkpoint.jld2", checkpoint_every=checkpoint_every,
        pca_cache=pca_cache,
        epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma, stop_tol...)

    lambda_eff = DiffusionEvolution.lambda_eff(model_settings)   # floor actually used in the likelihood

    x_opt = results.minimizer
    g_res = zeros(length(x_opt))
    if fixed == false
        ll_opt = DiffusionEvolution.optim_wrapper_gamma(x_opt, g_res, data, lambda_eff, 
            prior_J, prior_theta, prior_gamma, 
            epsilon_J, epsilon_sigma; gamma_param=gamma_param)
    else
        ll_opt = DiffusionEvolution.optim_wrapper_fixed(x_opt, g_res, data, lambda_eff, 
            prior_J, prior_theta,
            epsilon_J, epsilon_sigma)
    end

    DiffusionEvolution.write_optimization_trace(output_root, get(info, :trace, NamedTuple[]); gamma=(fixed == false))

    DiffusionEvolution.write_optimization_log(output_root * ".optimization.log"; results=results, info=info,
        model_settings=model_settings, data=data, gamma_min=gamma_min, ll_opt=ll_opt, g_res=g_res)

    ratio_tvar = pca.tprinvar / pca.tvar

    #save parameters and settings
    DiffusionEvolution.atomic_write(tmp -> jldsave(tmp; x_opt, gamma_min, ratio_tvar), output_root * ".pars.jld2")
    DiffusionEvolution.atomic_write(tmp -> jldsave(tmp; model_settings), output_root * ".settings.jld2")

    #plot inferred distribution
    #plot_distribution(x_opt, data, times, output_root; lambda=lambda_eff, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma, gamma_param=gamma_param)

    compute_log_likelihood_variants(x_opt,  data, lambda_eff, epsilon_J, epsilon_sigma, output_root; gamma_param=gamma_param)
    compute_mean_covariance(x_opt, data, lambda_eff, epsilon_J, epsilon_sigma, output_root; gamma_param=gamma_param)

    if scores
        #parameters as tensors
        fasta_wt = readfasta(file0)
        wt = aa2int.(uppercase(fasta_wt[1][2]))
        L = length(fasta_wt[1][2])
        A = 21
        J_tens, h_tens, gamma = get_params_tens(x_opt, pca, d, epsilon_J, A, L; whiten=whiten, eps_warning=1.0e-4, set_zero=false,
            gamma_param=gamma_param)

        #computing scores
        frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc,
            frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc = compute_scores(J_tens, h_tens, wt, L, output_root)

        true_contacts=npzread(contacts_file)

        #ppv
        compute_ppv(frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc,
            frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc, true_contacts, L, output_root)

        #contact plot
        print_contact_plot(frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc,
            frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc, true_contacts, L, output_root)
    else
        println("scores=false: skipping the Potts tensors, contact scores and PPV")
    end

    # last step: every output is written, the checkpoint is no longer needed
    DiffusionEvolution.mark_training_done(output_root)
end

# d = parse(Int, ARGS[1])
# output_root = ARGS[2]

# run_training(d=d, opt_pkg=:Optim, output_root=output_root,
#     contacts_file="/home/students/s301803/dhfr_neutral_evolution/DHFR/contact_map.npy")
