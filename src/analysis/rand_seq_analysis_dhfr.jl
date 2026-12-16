"""
    rand_seq_analysis_dhfr(file_wt, file_rounds, file_nat, rand_seq, model_pars;
        n_samples=10000, seed=1234, regenerate=false, n_samples_anc=1000)

Random-sequence control analysis for DHFR (rounds at times [1, 2, 3, 4, 5, 15], the last one held
out by the profile HMM). Computes and saves everything, draws no figure: see
`rand_seq_analysis_core` in rand_seq_analysis_core.jl for what is saved and where.
"""
function rand_seq_analysis_dhfr(file_wt, file_rounds, file_nat, rand_seq, model_pars;
    n_samples=10000, seed=1234, regenerate=false, n_samples_anc=1000, dims=nothing)

    return rand_seq_analysis_core(; dataset="dhfr", phmm_label="mdhfr", file_wt, file_rounds, file_nat,
        rand_seq, model_pars, times=[1, 2, 3, 4, 5, 15], n_samples, seed, regenerate, n_samples_anc, dims)
end


# --------------------------------------------------------------------------
# Previous version of this function, kept for reference only (not compiled).
# It drew the figures that can now be rebuilt from rand_seq_analysis_<control>.jld2,
# and holds the disabled backward/forward ancestor-reconstruction analyses.
# --------------------------------------------------------------------------
#=
function rand_seq_analysis_dhfr(file_wt, file_rounds, file_nat, rand_seq, model_pars;
    n_samples=10000, seed=1234, regenerate=false)

    times = [1,2,3,4,5,15]

    dvals = [parse(Int, split(split(basename(p), ".")[1], "_")[end]) for p in model_pars]
    dmax = maximum(dvals)

    # The random control is cached in data/random_samples/dhfr/ and reloaded on
    # later runs, so repeating this command compares the OU model against the
    # same control set and reproduces the same p-values.
    rand_samples, d_hamm_init_rand, d_hamm_init_data, weights_data =
        get_random_samples(file_rounds, file_wt, rand_seq, "dhfr", times;
            n_samples=n_samples, seed=seed, regenerate=regenerate)

    # Reseed after the controls are in hand, whether they were generated or
    # loaded, so the ancestor-reconstruction subsampling below is reproducible
    # too and does not depend on how much of the RNG stream generation consumed.
    Random.seed!(seed)

    outname_d_hamm = joinpath(dirname(dirname(model_pars[1])), "d_hamm_init_$(String(rand_seq)).png")
    fig_hamm, ax_hamm = subplots(1, length(times), 6)
    for t in eachindex(times)
        ax_hamm[t].hist(d_hamm_init_data[t], weights=weights_data[:,t], density=true, bins=collect(0:50), alpha=0.3, label="experimental data")
        ax_hamm[t].hist(d_hamm_init_rand[t], density=true, bins=collect(0:50), alpha=0.3, label="random data")
        ax_hamm[t].set_xlabel("Hamming distance")
        ax_hamm[t].set_ylabel("pdf")
        ax_hamm[t].legend()
        ax_hamm[t].set_title("Hamming distance from WT at t=$(times[t])")
    end
    fig_hamm.savefig(outname_d_hamm, format="png", bbox_inches="tight")
    println("Saved figure at $outname_d_hamm")
    close(fig_hamm)




    Z_random, w_random, Z_data, counts_data, wt_data, pca = collect_samples_data(file_rounds, file_wt, file_nat, rand_samples, dmax)

    # Profile HMM baseline: fitted on rounds 0-5 only (round 15 held out) and used
    # to score the held-out last round against the same random control.  Outputs go
    # to results/pHMM.  See src/analysis/phmm.jl for why a profile HMM reduces to an
    # independent-site profile model on these gap-free, fixed-length sequences.
    run_phmm_analysis(file_wt, file_rounds, Z_data, counts_data, Z_random, w_random,
        times, rand_seq, "mdhfr")

    x_1hot_wt = Float64.(reshape(Flux.onehotbatch(wt_data, collect(1:21)), :, 1))
    x_pca_wt = predict(pca, x_1hot_wt)
    
    x_1hot_random = Float64.(reshape(Flux.onehotbatch(Z_random, collect(1:21)), :, size(Z_random,2)))
    x_pca_random = predict(pca, x_1hot_random)

    x_1hot_data = Float64.(reshape(Flux.onehotbatch(Z_data, collect(1:21)), :, size(Z_data,2)))
    x_pca_data = predict(pca, x_1hot_data)

    # The models were trained in the PCA frame of the training machine, whose component
    # signs can differ from the PCA recomputed here. Map wild type, data and random
    # samples into the training frame before evaluating any likelihood.
    w_rounds = counts_data ./ sum(counts_data, dims=1)
    round_means = [x_pca_data * w_rounds[:, r] for r in axes(w_rounds, 2)]
    pca_signs = infer_training_signs(model_pars, vec(x_pca_wt), round_means, times)
    x_pca_wt = pca_signs .* x_pca_wt
    x_pca_random = pca_signs .* x_pca_random
    x_pca_data = pca_signs .* x_pca_data

    # Only the trajectory reconstruction is in use; the two ancestor-reconstruction
    # analyses and their summary plots are commented out below.
    # p_values = zeros(length(model_pars), length(times)-1)
    # p_values_traj = zeros(length(model_pars), length(times))
    p_values_traj_zero = zeros(length(model_pars), length(times))

    for i in eachindex(model_pars)
        d = dvals[i]
        x_pca_random_d = x_pca_random[1:d, :]
        x_pca_data_d = x_pca_data[1:d, :]
        wt_pca_wt_d = vec(x_pca_wt[1:d, :])

        data_random = collect_data(wt_pca_wt_d, x_pca_random_d, w_random, times)
        data_data = collect_data(wt_pca_wt_d, x_pca_data_d, counts_data, times)

        moment_output_root = replace(model_pars[i], ".pars.jld2" => ".moments_$(String(rand_seq))")
        compare_pca_moments(data_data, data_random, times, moment_output_root)

        x_opt = JLD2.load(model_pars[i])["x_opt"]
        
        setting_path=joinpath(dirname(model_pars[i]), split(basename(model_pars[i]), ".")[1]*".settings.jld2")
        settings = JLD2.load(setting_path)["model_settings"]
        whiten = settings.whiten
        weight = settings.weight
        extreme = settings.extreme
        lambda = lambda_eff(settings)
        gp = gamma_param(settings)
        epsilon_J = settings.epsilon_J
        epsilon_sigma = settings.epsilon_sigma

        #random sequences log-likelihood
        fig, ax = subplots(1, length(times), 6)
        for i in eachindex(times)
            ll_random = log_likelihood_variants(x_opt, data_random, i, lambda, epsilon_J, epsilon_sigma; gamma_param=gp)
            ll_data = log_likelihood_variants(x_opt, data_data, i, lambda, epsilon_J, epsilon_sigma; gamma_param=gp)
            ax[i].hist(ll_random, weights=data_random.round[i].w, bins=30, alpha=0.5, density=true, label="random samples")
            ax[i].hist(ll_data, weights=data_data.round[i].w, bins=30, alpha=0.5, density=true, label="experimental samples")
            ax[i].set_title("Round $(times[i])")
            ax[i].legend()
            ax[i].set_xlabel("log-likelihood variants")
        end

        output_name = output_name = replace(model_pars[i], "pars.jld2" => "rand_seq_log_likelihood_$(String(rand_seq)).png")
        fig.savefig(output_name, format="png", bbox_inches="tight")
        println("Saved figure at $output_name")
        close(fig)

        #backward ancesor reconsruction
        # n_samples_anc_reconstruction = 1000
        # samples_data_ancestor_reconstruction = sample(1:data_data.M, Weights(data_data.round[end].w), n_samples_anc_reconstruction; replace=false)
        # fig_anc, ax_anc = subplots(1, length(times)-1, 6)
        # ancestor_reconstruction_likelihood_values = Float64[]
        # for t in 1:(length(times)-1)
        #     ll_prob_data = transition_probability(x_opt, data_data, data_data, samples_data_ancestor_reconstruction, 
        #         t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=false, prior=true)

        #     ll_prob_random = transition_probability(x_opt, data_random, data_data, samples_data_ancestor_reconstruction, 
        #         t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=false, prior=true)

        #     test = SignedRankTest(ll_prob_data, ll_prob_random)
        #     p_values[i,t] = pvalue(test; tail=:right)

        #     delta = ll_prob_data .- ll_prob_random
        #     append!(ancestor_reconstruction_likelihood_values, vec(delta))

        #     delta_min, delta_max = extrema(delta)
        #     delta_span = delta_max - delta_min
        #     delta_center = 0.5 * (delta_min + delta_max)
        #     plot_min = min(0.0, delta_min)
        #     plot_max = max(0.0, delta_max)
        #     plot_width = max(plot_max - plot_min, abs(delta_center), 1e-3)
        #     plot_margin = 0.2 * plot_width
        #     delta_color = delta_center >= 0.0 ? "tab:blue" : "tab:red"

        #     if delta_span <= 1e-10
        #         ax_anc[t].axvline(delta_center, color=delta_color, linewidth=3,
        #             label="experimental - random ancestors")
        #     else
        #         ax_anc[t].hist(delta, alpha=0.6, color=delta_color,
        #             label="experimental - random ancestors")
        #     end
        #     ax_anc[t].axvline(0.0, linestyle="--", color="black")
        #     ax_anc[t].set_xlim(plot_min - plot_margin, plot_max + plot_margin)
        #     ax_anc[t].set_xlabel("Δ log joint score per dimension")
        #     ax_anc[t].set_ylabel("pdf")
        #     ax_anc[t].legend()
        # end

        # output_name_anc = output_name = replace(model_pars[i], "pars.jld2" => "backward_ancestor_reconstruction_likelihood_$(String(rand_seq)).png")
        # fig_anc.savefig(output_name_anc, format="png", bbox_inches="tight")
        # println("Saved figure at $output_name_anc")
        # output_name_anc_txt = splitext(output_name_anc)[1] * ".txt"
        # open(output_name_anc_txt, "w") do io
        #     for value in ancestor_reconstruction_likelihood_values
        #         println(io, value)
        #     end
        # end
        # println("Saved values at $output_name_anc_txt")
        # close(fig_anc)

        # ###forward ancestor reconstruction

        # samples_random_ancestor_reconstruction = sample(1:data_random.M, Weights(data_random.round[end].w), n_samples_anc_reconstruction; replace=false)
        # fig_traj, ax_traj = subplots(1, length(times), 6)

        # last_round_data_idx = data_data.round[end].w .> 0.0
        # last_round_random_idx = data_random.round[end].w .> 0.0
        # ll_prob_traj_zero_data = log_likelihood_variants(x_opt, data_data, length(times), lambda, epsilon_J, epsilon_sigma; gamma_param=gp)[last_round_data_idx]
        # ll_prob_traj_zero_random = log_likelihood_variants(x_opt, data_random, length(times), lambda, epsilon_J, epsilon_sigma; gamma_param=gp)[last_round_random_idx]
        # ll_prob_traj_data = ll_prob_traj_zero_data .- log.(data_data.round[end].w[last_round_data_idx]) ./ data_data.d
        # ll_prob_traj_random = ll_prob_traj_zero_random .- log.(data_random.round[end].w[last_round_random_idx]) ./ data_random.d
        # test_traj = MannWhitneyUTest(ll_prob_traj_data, ll_prob_traj_random)
        # p_values_traj[i,1] = pvalue(test_traj; tail=:right)

        # ax_traj[1].hist(ll_prob_traj_random, alpha=0.5, density=true, label="random samples")
        # ax_traj[1].hist(ll_prob_traj_data, alpha=0.5, density=true, label="experimental samples")
        # ax_traj[1].set_title("Transition round 0 to round $(times[end])")
        # ax_traj[1].legend()
        # ax_traj[1].set_xlabel("Δlog-posterior (all samples)")
        # ax_traj[1].set_ylabel("pdf")

        # for t in 1:(length(times)-1)
        #     ll_prob_traj_data = transition_probability(x_opt, data_data, data_data, samples_data_ancestor_reconstruction, 
        #         t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=true, prior=true)

        #     ll_prob_traj_random = transition_probability(x_opt, data_data, data_random, samples_random_ancestor_reconstruction, 
        #         t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=true, prior=true)

        #     test_traj = MannWhitneyUTest(ll_prob_traj_data, ll_prob_traj_random)
        #     p_values_traj[i,t+1] = pvalue(test_traj; tail=:right)

        #     ax_traj[t+1].hist(ll_prob_traj_random, alpha=0.5, density=true, label="random samples")
        #     ax_traj[t+1].hist(ll_prob_traj_data, alpha=0.5, density=true, label="experimental samples")
        #     ax_traj[t+1].set_title("Transition round $(times[t]) to round $(times[end])")
        #     ax_traj[t+1].legend()
        #     ax_traj[t+1].set_xlabel("Δlog-posterior (max over experimental/random offsprings)")
        #     ax_traj[t+1].set_ylabel("pdf")
        # end

        # output_name_traj = output_name = replace(model_pars[i], "pars.jld2" => "forward_ancestor_reconstruction_likelihood_$(String(rand_seq)).png")
        # fig_traj.savefig(output_name_traj, format="png", bbox_inches="tight")
        # println("Saved figure at $output_name_traj")
        # close(fig_traj)

        ###trajectory reconstruction

        # Setup shared with the ancestor-reconstruction blocks commented out above.
        # The trajectory reconstruction still needs the sampled ancestors and the
        # last-round log-likelihoods, so these lines must stay live.  If you ever
        # re-enable the blocks above, delete their duplicate copies of these
        # definitions rather than running both.
        n_samples_anc_reconstruction = 1000
        samples_data_ancestor_reconstruction = sample(1:data_data.M, Weights(data_data.round[end].w), n_samples_anc_reconstruction; replace=false)
        samples_random_ancestor_reconstruction = sample(1:data_random.M, Weights(data_random.round[end].w), n_samples_anc_reconstruction; replace=false)

        last_round_data_idx = data_data.round[end].w .> 0.0
        last_round_random_idx = data_random.round[end].w .> 0.0
        ll_prob_traj_zero_data = log_likelihood_variants(x_opt, data_data, length(times), lambda, epsilon_J, epsilon_sigma; gamma_param=gp)[last_round_data_idx]
        ll_prob_traj_zero_random = log_likelihood_variants(x_opt, data_random, length(times), lambda, epsilon_J, epsilon_sigma; gamma_param=gp)[last_round_random_idx]

        fig_traj_zero, ax_traj_zero = subplots(1, length(times), 6)

        test_traj_zero = MannWhitneyUTest(ll_prob_traj_zero_data, ll_prob_traj_zero_random)
        p_values_traj_zero[i,1] = pvalue(test_traj_zero; tail=:right)

        ax_traj_zero[1].hist(ll_prob_traj_zero_random, alpha=0.5, density=true, label="random samples")
        ax_traj_zero[1].hist(ll_prob_traj_zero_data, alpha=0.5, density=true, label="experimental samples")
        ax_traj_zero[1].set_title("log-likelihood round 0 to $(times[end])")
        ax_traj_zero[1].legend()
        ax_traj_zero[1].set_xlabel("log-likelihood")
        ax_traj_zero[1].set_ylabel("pdf")

        for t in 1:length(times)-1
            ll_prob_traj_zero_data = transition_probability(x_opt, data_data, data_data, samples_data_ancestor_reconstruction, 
                t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=false, prior=false, gamma_param=gp)

            ll_prob_traj_zero_random = transition_probability(x_opt, data_data, data_random, samples_random_ancestor_reconstruction, 
                t, length(times), lambda, epsilon_J, epsilon_sigma; normalize_child=false, prior=false, gamma_param=gp)

            test_traj_zero = MannWhitneyUTest(ll_prob_traj_zero_data, ll_prob_traj_zero_random)
            p_values_traj_zero[i,t+1] = pvalue(test_traj_zero; tail=:right)

            ax_traj_zero[t+1].hist(ll_prob_traj_zero_random, alpha=0.5, density=true, label="random samples")
            ax_traj_zero[t+1].hist(ll_prob_traj_zero_data, alpha=0.5, density=true, label="experimental samples")
            ax_traj_zero[t+1].set_title("log-likelihood round $(times[t]) to $(times[end])")
            ax_traj_zero[t+1].legend()
            ax_traj_zero[t+1].set_xlabel("log-likelihood (max over round $(times[t]) ancestors)")
            ax_traj_zero[t+1].set_ylabel("pdf")
        end

        output_name_traj_zero = output_name = replace(model_pars[i], "pars.jld2" => "trajectory_reconstruction_wt_likelihood_$(String(rand_seq)).png")
        fig_traj_zero.savefig(output_name_traj_zero, format="png", bbox_inches="tight")
        println("Saved figure at $output_name_traj_zero")
        close(fig_traj_zero)
    end

    #= backward ancestor reconstruction p-value summary - not in use
    fig_p_val, ax_p_val = subplots(1, 1, 6)
    for t in 1:length(times)-1
        ax_p_val.plot(dvals, p_values[:,t], label="time $(times[t])")
    end
    ax_p_val.set_xlabel("d")
    ax_p_val.set_ylabel("p value")
    ax_p_val.legend()
    ax_p_val.set_yscale(:log)
    output_p_value = joinpath(dirname(dirname(model_pars[1])), "backward_ancestor_reconstruction_pvalue_$(String(rand_seq)).png")
    fig_p_val.savefig(output_p_value, format="png", bbox_inches="tight")
    println("Saved figure at $output_p_value")
    output_p_value_txt = splitext(output_p_value)[1] * ".txt"
    open(output_p_value_txt, "w") do io
        for t in 1:length(times)-1
            for i in eachindex(dvals)
                println(io, "$(dvals[i]) $(times[t]) $(p_values[i,t])")
            end
        end
    end
    println("Saved values at $output_p_value_txt")
    close(fig_p_val)

    fig_p_val_traj, ax_p_val_traj = subplots(1, 1, 6)
    for t in eachindex(times)
        time_label = t > 1 ? times[t-1] : 0
        ax_p_val_traj.plot(dvals, p_values_traj[:,t], label="time $(time_label)")
    end
    ax_p_val_traj.set_xlabel("d")
    ax_p_val_traj.set_ylabel("p value")
    ax_p_val_traj.legend()
    ax_p_val_traj.set_yscale(:log)
    output_p_value_traj = joinpath(dirname(dirname(model_pars[1])), "forward_ancestor_reconstruction_pvalue_$(String(rand_seq)).png")
    fig_p_val_traj.savefig(output_p_value_traj, format="png", bbox_inches="tight")
    println("Saved figure at $output_p_value_traj")
    output_p_value_traj_txt = splitext(output_p_value_traj)[1] * ".txt"
    open(output_p_value_traj_txt, "w") do io
        for t in eachindex(times)
            time_label = t > 1 ? times[t-1] : 0
            for i in eachindex(dvals)
                println(io, "$(dvals[i]) $(time_label) $(p_values_traj[i,t])")
            end
        end
    end
    println("Saved values at $output_p_value_traj_txt")
    close(fig_p_val_traj)
    =#

    fig_p_val_traj_zero, ax_p_val_traj_zero = subplots(1, 1, 6)
    for t in eachindex(times)
        time_label = t > 1 ? times[t-1] : 0
        ax_p_val_traj_zero.plot(dvals, p_values_traj_zero[:,t], label="time $(time_label)")
    end
    ax_p_val_traj_zero.set_xlabel("d")
    ax_p_val_traj_zero.set_ylabel("p value")
    ax_p_val_traj_zero.set_yscale(:log)
    ax_p_val_traj_zero.legend()
    output_p_value_traj_zero = joinpath(dirname(dirname(model_pars[1])), "trajectory_reconstruction_pvalue_$(String(rand_seq)).png")
    fig_p_val_traj_zero.savefig(output_p_value_traj_zero, format="png", bbox_inches="tight")
    println("Saved figure at $output_p_value_traj_zero")
    output_p_value_traj_zero_txt = splitext(output_p_value_traj_zero)[1] * ".txt"
    open(output_p_value_traj_zero_txt, "w") do io
        for t in eachindex(times)
            time_label = t > 1 ? times[t-1] : 0
            for i in eachindex(dvals)
                println(io, "$(dvals[i]) $(time_label) $(p_values_traj_zero[i,t])")
            end
        end
    end
    println("Saved values at $output_p_value_traj_zero_txt")
    close(fig_p_val_traj_zero)
   
end
=#
