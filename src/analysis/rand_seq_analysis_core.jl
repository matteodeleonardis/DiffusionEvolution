# --------------------------------------------------------------------------
# Random-sequence control analysis, shared by DHFR and PSE1.
#
# The analysis computes everything and SAVES it; it draws no figure. All the
# figures it used to draw (Hamming distance histograms, per-round OU
# log-likelihood histograms, trajectory-reconstruction histograms, PCA moment
# comparisons, p-value curves, pHMM histogram) can be rebuilt from the saved
# file, together with the diagnostics comparing the OU model with the profile HMM.
#
# Output, next to the model folders (results/<data>/<run>/):
#   rand_seq_analysis_<control>.jld2        everything, see `rand_seq_analysis_core`
#   rand_seq_summary_<control>.tsv          one row per model: p-values and AUCs
#   trajectory_reconstruction_pvalue_<control>.txt   same format as before
# and in results/pHMM the profile-HMM model, scores and p-value (no figure).
# --------------------------------------------------------------------------

"""
    auc_score(a, b)

Probability that a value drawn from `a` exceeds one drawn from `b` (ties count 1/2):
the Mann-Whitney U statistic divided by `length(a) * length(b)`. 0.5 means no
separation. Unlike the p-value it does not saturate with large samples.
"""
function auc_score(a, b)
    n1, n2 = length(a), length(b)
    r = tiedrank(vcat(a, b))
    return (sum(view(r, 1:n1)) - n1 * (n1 + 1) / 2) / (n1 * n2)
end

"""
    gaussian_ll_per_dim(X, mu, Sigma)

Log-density of the columns of `X` under N(mu, Sigma), divided by the dimension,
as for the OU log-likelihoods (`log_likelihood_variants`).
"""
function gaussian_ll_per_dim(X, mu, Sigma)
    d = length(mu)
    C = cholesky(Symmetric(Sigma))
    logdet = 2.0 * sum(log, diag(C.L))
    Xc = X .- mu
    q = vec(sum(Xc .* (C \ Xc), dims=1))
    return (-0.5 * (logdet + d * log2pi) .- 0.5 .* q) ./ d
end

"""
    fit_regularized_gaussian(X, w, lambda, epsilon)

Weighted mean and covariance of the columns of `X`, regularized as in the OU model:
(1 - lambda) * Sigma + lambda * I + epsilon * I.
"""
function fit_regularized_gaussian(X, w, lambda, epsilon)
    W = Weights(w)
    mu = vec(mean(X, W, dims=2))
    S = cov(X, W, 2; corrected=false)
    S = (1.0 - lambda) * 0.5 * (S + S') + (lambda + epsilon) * I
    return mu, S
end

"""
    phmm_unseen_mask(model)

`L x q` Bool matrix, true for (site, symbol) pairs never observed in the profile-HMM
training set (their probability comes from the pseudocount alone).
"""
function phmm_unseen_mask(model::ProfileHMM)
    floor_prob = model.pseudocount / (model.nseq + model.q * model.pseudocount)
    return model.f .<= floor_prob * (1.0 + 1.0e-9)
end

count_unseen(unseen, Z) = [count(pos -> unseen[pos, Z[pos, s]], 1:size(Z, 1)) for s in axes(Z, 2)]

hamming_from_wt(Z, wt) = vec(sum(Z .!= wt, dims=1))

"""
    rand_seq_analysis_core(; dataset, phmm_label, file_wt, file_rounds, file_nat, rand_seq,
        model_pars, times, n_samples, seed, regenerate, n_samples_anc, n_pcs_saved=10)

Compare the experimental sequences with a random control (`rand_seq` = :uniform,
:profile, :site_mut, :pc_weighted_d<d> or :pc_profile_d<d>) under every OU model in
`model_pars` and under a profile HMM, and save the results in
`rand_seq_analysis_<control>.jld2` next to the model folders.

Tests (one-sided Mann-Whitney, experimental > random; plus AUC):
  * `ou`       : OU log-likelihood of the last-round variants, round 0 -> last round
                 (the former "trajectory reconstruction", time label 0);
  * `ou_traj`  : max over the round-t ancestors of the OU transition log-likelihood to
                 a subsample of last-round variants, for every earlier round t;
  * `static`   : Gaussian fitted on the model's training rounds in the same d-dim PCA
                 space (count-weighted, each round weighted equally): no dynamics;
  * `oracle`   : Gaussian fitted on the last round itself: the best a Gaussian in that
                 space can do (an upper bound, not a fair model);
  * `phmm`     : profile HMM fitted on every round but the last (unique sequences).

Comparing the ladder phmm > oracle > static > ou tells whether a weaker separation of
the OU model comes from the representation (top-d PCs of the natural alignment), from
predicting the drift, or from the OU dynamics.

Saved per sequence: integer-encoded sequences, counts, Hamming distance from the wild
type, profile-HMM score per site and number of mutations to (site, amino acid) pairs
never seen in the pHMM training set, the first `n_pcs_saved` PCA coordinates (training
frame), and for every model and last-round variant the fraction of its one-hot
deviation from the wild type that lies in the top-d PCA subspace.

Saved per round: count-weighted PCA mean and covariance of data and random samples
(on all d_max components), from which the former moment-comparison figures follow.
"""
function rand_seq_analysis_core(; dataset, phmm_label, file_wt, file_rounds, file_nat, rand_seq,
        model_pars, times, n_samples, seed, regenerate, n_samples_anc, n_pcs_saved=10, dims=nothing)

    control = String(rand_seq)
    T = length(times)
    dvals = [parse(Int, split(split(basename(p), ".")[1], "_")[end]) for p in model_pars]
    dmax = maximum(dvals)
    run_dir = dirname(dirname(model_pars[1]))

    # The random control is cached in data/random_samples/<dataset>/ and reloaded on
    # later runs, so repeating this command compares the models against the same
    # control set and reproduces the same p-values.
    rand_samples, _, _, _ = get_random_samples(file_rounds, file_wt, rand_seq, dataset, times;
        n_samples=n_samples, seed=seed, regenerate=regenerate, file_nat=file_nat)

    # Reseed after the controls are in hand, whether they were generated or loaded,
    # so the ancestor subsampling below is reproducible too.
    Random.seed!(seed)

    Z_random, w_random, Z_data, counts_data, wt_data, pca = collect_samples_data(file_rounds, file_wt,
        file_nat, rand_samples, dmax)

    # ---- profile HMM baseline: fitted on every round but the last, scores saved --
    phmm_model, p_phmm = run_phmm_analysis(file_wt, file_rounds, Z_data, counts_data, Z_random, w_random,
        times, rand_seq, phmm_label)
    phmm_data = score_phmm(phmm_model, Z_data)
    phmm_random = score_phmm(phmm_model, Z_random)
    unseen = phmm_unseen_mask(phmm_model)
    n_unseen_data = count_unseen(unseen, Z_data)
    n_unseen_random = count_unseen(unseen, Z_random)
    hamming_data = hamming_from_wt(Z_data, wt_data)
    hamming_random = hamming_from_wt(Z_random, wt_data)

    # ---- PCA projections, mapped into the training frame -----------------------
    x_pca_wt = vec(predict(pca, Float64.(reshape(Flux.onehotbatch(wt_data, collect(1:21)), :, 1))))
    x_pca_random = predict(pca, Float64.(reshape(Flux.onehotbatch(Z_random, collect(1:21)), :, size(Z_random, 2))))
    x_pca_data = predict(pca, Float64.(reshape(Flux.onehotbatch(Z_data, collect(1:21)), :, size(Z_data, 2))))

    # The models were trained in the PCA frame of the training machine, whose component
    # signs can differ from the PCA recomputed here.
    w_rounds = counts_data ./ sum(counts_data, dims=1)
    round_means = [x_pca_data * w_rounds[:, r] for r in axes(w_rounds, 2)]
    # anisotropic fits share the PCA frame of the isotropic fit they were warm-started
    # from: infer the signs from that one (the inference uses the isotropic γ)
    sign_pars = map(model_pars) do p
        st = JLD2.load(replace(p, ".pars.jld2" => ".settings.jld2"))["model_settings"]
        is_fullnoise_settings(st) ? (isnothing(st.iso_root) ? p : st.iso_root * ".pars.jld2") :
            is_aniso_settings(st) ? st.warm_root * ".pars.jld2" : p
    end
    pca_signs = infer_training_signs(sign_pars, x_pca_wt, round_means, times)
    # `dims`: analyse only these model dimensions (the signs above still use every model)
    if !isnothing(dims)
        keep = [i for i in eachindex(model_pars) if dvals[i] in dims]
        isempty(keep) && error("no model with d in $(dims)")
        model_pars, dvals = model_pars[keep], dvals[keep]
    end
    x_pca_wt = pca_signs .* x_pca_wt
    x_pca_random = pca_signs .* x_pca_random
    x_pca_data = pca_signs .* x_pca_data

    # ---- PCA moments of data and random samples, per round (all dmax components) -
    mean_data = zeros(dmax, T); mean_random = zeros(dmax, T)
    cov_data = zeros(Float32, dmax, dmax, T); cov_random = zeros(Float32, dmax, dmax, T)
    for t in 1:T
        mean_data[:, t] = x_pca_data * w_rounds[:, t]
        mean_random[:, t] = x_pca_random * w_random[:, t]
        cov_data[:, :, t] = cov(x_pca_data, Weights(w_rounds[:, t]), 2)
        cov_random[:, :, t] = cov(x_pca_random, Weights(w_random[:, t]), 2)
    end

    # variants present at each round, and at the held-out (last) round
    idx_data = [findall(>(0), counts_data[:, t]) for t in 1:T]
    idx_random = [findall(>(0.0), w_random[:, t]) for t in 1:T]
    last_data, last_random = idx_data[T], idx_random[T]

    # squared one-hot distance from the wild type: each substitution moves 2 entries
    dev2_data = 2.0 .* hamming_data[last_data]
    dev2_random = 2.0 .* hamming_random[last_random]
    # squared norm of the projection on the top-d PCs, only at the model dimensions
    function proj2_at_dims(X, idx)
        out = Dict{Int, Vector{Float64}}()
        acc = zeros(length(idx))
        k = 0
        for d in sort(unique(dvals))
            for c in k+1:d
                acc .+= (view(X, c, idx) .- x_pca_wt[c]) .^ 2
            end
            k = d
            out[d] = copy(acc)
        end
        return out
    end
    proj2_data = proj2_at_dims(x_pca_data, last_data)
    proj2_random = proj2_at_dims(x_pca_random, last_random)

    # ---- per-model quantities --------------------------------------------------
    nm = length(model_pars)
    gammas = zeros(nm)
    train_times = Vector{Vector{Int}}(undef, nm)
    ou_ll_data = Vector{Vector{Vector{Float64}}}(undef, nm)       # [model][round] over idx_data[round]
    ou_ll_random = Vector{Vector{Vector{Float64}}}(undef, nm)
    ou_traj_data = Vector{Vector{Vector{Float64}}}(undef, nm)     # [model][ancestor round] over anc_children
    ou_traj_random = Vector{Vector{Vector{Float64}}}(undef, nm)
    anc_children_data = Vector{Vector{Int}}(undef, nm)            # sampled last-round variants
    anc_children_random = Vector{Vector{Int}}(undef, nm)
    static_ll_data = Vector{Vector{Float64}}(undef, nm)           # over last_data
    static_ll_random = Vector{Vector{Float64}}(undef, nm)         # over last_random
    oracle_ll_data = Vector{Vector{Float64}}(undef, nm)
    oracle_ll_random = Vector{Vector{Float64}}(undef, nm)
    insub_frac_data = Vector{Vector{Float64}}(undef, nm)          # over last_data
    insub_frac_random = Vector{Vector{Float64}}(undef, nm)

    # p-values (one-sided, data > random) and AUCs
    p_ou = zeros(nm); auc_ou = zeros(nm)
    p_traj = zeros(nm, T - 1); auc_traj = zeros(nm, T - 1)
    p_static = zeros(nm); auc_static = zeros(nm)
    p_oracle = zeros(nm); auc_oracle = zeros(nm)
    test(a, b) = (pvalue(MannWhitneyUTest(a, b); tail=:right), auc_score(a, b))

    for i in eachindex(model_pars)
        d = dvals[i]
        println("Model d=$d ($i/$nm)")
        x_opt = JLD2.load(model_pars[i])["x_opt"]
        settings = JLD2.load(replace(model_pars[i], ".pars.jld2" => ".settings.jld2"))["model_settings"]
        # effective likelihood floor (= settings.lambda for old models), γ parametrization
        lambda, epsilon_J, epsilon_sigma = lambda_eff(settings), settings.epsilon_J, settings.epsilon_sigma
        gp = gamma_param(settings)
        aniso = is_aniso_settings(settings)
        fulln = is_fullnoise_settings(settings)
        n_train = n_train_rounds(settings)
        # anisotropic model: geometric mean of the mobilities
        gammas[i] = fulln ? exp(sum(log, diag(full_M(x_opt, d))) / d) :
            aniso ? exp(sum(aniso_u(x_opt, d)) / d) : get_gamma(x_opt, d; param=gp)
        llv(data, t) = fulln ? log_likelihood_variants_full(x_opt, data, t, lambda, epsilon_J, epsilon_sigma) :
            aniso ? log_likelihood_variants_aniso(x_opt, data, t, lambda, epsilon_J, epsilon_sigma) :
            log_likelihood_variants(x_opt, data, t, lambda, epsilon_J, epsilon_sigma; gamma_param=gp)
        trp(dp, dc, ch, t) = fulln ?
            transition_probability_full(x_opt, dp, dc, ch, t, T, lambda, epsilon_J, epsilon_sigma) : aniso ?
            transition_probability_aniso(x_opt, dp, dc, ch, t, T, lambda, epsilon_J, epsilon_sigma) :
            transition_probability(x_opt, dp, dc, ch, t, T, lambda, epsilon_J, epsilon_sigma;
                normalize_child=false, prior=false, gamma_param=gp)
        train_times[i] = times[1:n_train]

        data_data = collect_data(x_pca_wt[1:d], x_pca_data[1:d, :], counts_data, times)
        data_random = collect_data(x_pca_wt[1:d], x_pca_random[1:d, :], w_random, times)

        # OU log-likelihood of every variant present at each round (former
        # rand_seq_log_likelihood figure); the last round gives the `ou` test
        ou_ll_data[i] = [llv(data_data, t)[idx_data[t]] for t in 1:T]
        ou_ll_random[i] = [llv(data_random, t)[idx_random[t]] for t in 1:T]
        p_ou[i], auc_ou[i] = test(ou_ll_data[i][T], ou_ll_random[i][T])

        # trajectory reconstruction from each earlier round (same sampling order as before)
        anc_children_data[i] = sample(1:data_data.M, Weights(data_data.round[end].w), n_samples_anc; replace=false)
        anc_children_random[i] = sample(1:data_random.M, Weights(data_random.round[end].w), n_samples_anc; replace=false)
        ou_traj_data[i] = Vector{Vector{Float64}}(undef, T - 1)
        ou_traj_random[i] = Vector{Vector{Float64}}(undef, T - 1)
        for t in 1:T-1
            ou_traj_data[i][t] = trp(data_data, data_data, anc_children_data[i], t)
            ou_traj_random[i][t] = trp(data_data, data_random, anc_children_random[i], t)
            p_traj[i, t], auc_traj[i, t] = test(ou_traj_data[i][t], ou_traj_random[i][t])
        end

        # Gaussian baselines in the same d-dim PCA space
        Xd_last = x_pca_data[1:d, last_data]
        Xr_last = x_pca_random[1:d, last_random]
        w_train = vec(sum(w_rounds[:, 1:n_train], dims=2))
        mu_s, S_s = fit_regularized_gaussian(x_pca_data[1:d, :], w_train, lambda, epsilon_sigma)
        static_ll_data[i] = gaussian_ll_per_dim(Xd_last, mu_s, S_s)
        static_ll_random[i] = gaussian_ll_per_dim(Xr_last, mu_s, S_s)
        p_static[i], auc_static[i] = test(static_ll_data[i], static_ll_random[i])

        mu_o, S_o = fit_regularized_gaussian(x_pca_data[1:d, :], w_rounds[:, T], lambda, epsilon_sigma)
        oracle_ll_data[i] = gaussian_ll_per_dim(Xd_last, mu_o, S_o)
        oracle_ll_random[i] = gaussian_ll_per_dim(Xr_last, mu_o, S_o)
        p_oracle[i], auc_oracle[i] = test(oracle_ll_data[i], oracle_ll_random[i])

        # how much of each variant's mutations the top-d PCs can see
        insub_frac_data[i] = proj2_data[d] ./ dev2_data
        insub_frac_random[i] = proj2_random[d] ./ dev2_random
    end

    auc_phmm = auc_score(phmm_data[last_data], phmm_random[last_random])

    # ---- save -------------------------------------------------------------------
    out_jld2 = joinpath(run_dir, "rand_seq_analysis_$(control).jld2")
    atomic_write(out_jld2) do tmp_path
        JLD2.jldsave(tmp_path;
            dataset, control, times, dvals, gammas, train_times, model_pars=collect(String.(model_pars)),
            phmm_train_times=times[1:end-1], held_out_time=times[end], n_samples_anc, seed,
            pca_signs, x_pca_wt,
            # sequences (integer-encoded, L x M) and counts / normalized random weights
            Z_data=UInt8.(Z_data), counts_data, Z_random=UInt8.(Z_random), w_random, wt=UInt8.(wt_data),
            hamming_data, hamming_random,
            pcs_data=Float32.(x_pca_data[1:min(n_pcs_saved, dmax), :]),
            pcs_random=Float32.(x_pca_random[1:min(n_pcs_saved, dmax), :]),
            mean_data, mean_random, cov_data, cov_random,
            idx_data, idx_random,
            # profile HMM (all unique variants)
            phmm_data, phmm_random, n_unseen_data, n_unseen_random, p_phmm, auc_phmm,
            # OU and Gaussian baselines (per model)
            ou_ll_data, ou_ll_random, p_ou, auc_ou,
            anc_children_data, anc_children_random, ou_traj_data, ou_traj_random, p_traj, auc_traj,
            static_ll_data, static_ll_random, p_static, auc_static,
            oracle_ll_data, oracle_ll_random, p_oracle, auc_oracle,
            insub_frac_data, insub_frac_random)
    end
    println("Saved analysis at $out_jld2")

    out_tsv = joinpath(run_dir, "rand_seq_summary_$(control).tsv")
    atomic_open(out_tsv) do io
        traj_cols = join(["p_traj_from_t$(times[t])\tauc_traj_from_t$(times[t])" for t in 1:T-1], "\t")
        println(io, "d\tgamma\tp_ou\tauc_ou\tp_static\tauc_static\tp_oracle\tauc_oracle\tp_phmm\tauc_phmm\t",
            traj_cols, "\tmedian_insub_frac_data\tmedian_insub_frac_random")
        for i in eachindex(dvals)
            traj = join(["$(p_traj[i, t])\t$(auc_traj[i, t])" for t in 1:T-1], "\t")
            println(io, "$(dvals[i])\t$(gammas[i])\t$(p_ou[i])\t$(auc_ou[i])\t$(p_static[i])\t$(auc_static[i])\t",
                "$(p_oracle[i])\t$(auc_oracle[i])\t$(p_phmm)\t$(auc_phmm)\t", traj, "\t",
                "$(median(filter(isfinite, insub_frac_data[i])))\t$(median(filter(isfinite, insub_frac_random[i])))")
        end
    end
    println("Saved summary at $out_tsv")

    # same format as the former trajectory_reconstruction_pvalue_<control>.txt
    out_txt = joinpath(run_dir, "trajectory_reconstruction_pvalue_$(control).txt")
    atomic_open(out_txt) do io
        for i in eachindex(dvals)
            println(io, "$(dvals[i]) 0 $(p_ou[i])")
        end
        for t in 1:T-1, i in eachindex(dvals)
            println(io, "$(dvals[i]) $(times[t]) $(p_traj[i, t])")
        end
    end
    println("Saved values at $out_txt")

    return out_jld2
end
