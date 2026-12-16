function plot_distribution(x_opt, data, times, output_root; lambda, epsilon_J, epsilon_sigma, gamma_param::Symbol)
    PyPlot.matplotlib.rcParams["svg.fonttype"] = "none"
    fig_emp_dist, ax_emp_dist = subplots(1, length(times), 6)
    if data.d > 1
        for i in eachindex(times)
            ax_emp_dist[i].hist2d(data.round[i].x[1,:], data.round[i].x[2,:], weights=data.round[i].w, bins=50)
            ax_emp_dist[i].scatter([data.x0[1]], [data.x0[2]], marker="o", color="red", s=30)
            ax_emp_dist[i].set_title("t=$(times[i])")
            ax_emp_dist[i].set_xlabel("PC1")
            ax_emp_dist[i].set_ylabel("PC2")
        end
    else
        for i in eachindex(times)
            ax_emp_dist[i].hist(data.round[i].x[1,:], weights=data.round[i].w, bins=50)
            ax_emp_dist[i].axvline(data.x0[1], color="red")
            ax_emp_dist[i].set_title("t=$(times[i])")
            ax_emp_dist[i].set_xlabel("PC1")
            ax_emp_dist[i].set_ylabel("pdf")
        end
    end
    fig_emp_dist.savefig(output_root * ".emp_dist.png", format="png", bbox_inches="tight")
    xlim = ax_emp_dist[1].get_xlim()
    ylim = ax_emp_dist[1].get_ylim()

    mu, sigma, eq_theta, eq_sigma = infer_series(x_opt, data, times; lambda=lambda, epsilon_J=epsilon_J, epsilon_sigma=epsilon_sigma,
        gamma_param=gamma_param)
    fig_inf_dist, ax_inf_dist = subplots(1, length(times), 6)
    if data.d > 1
        for i in eachindex(times)
            samples = rand(MultivariateNormal(mu[times[i]], sigma[times[i]]), 1000)
            ax_inf_dist[i].hist2d(samples[1,:], samples[2,:], bins=50)
            ax_inf_dist[i].scatter([data.x0[1]], [data.x0[2]], marker="o", color="red", s=30)
            ax_inf_dist[i].set_title("t=$(times[i])")
            ax_inf_dist[i].set_xlabel("PC1")
            ax_inf_dist[i].set_ylabel("PC2")
            ax_inf_dist[i].set_xlim(xlim)
            ax_inf_dist[i].set_ylim(ylim)
        end
    else
        for i in eachindex(times)
            samples = rand(Normal(mu[times[i]][1], sigma[times[i]][1,1]), 1000)
            ax_inf_dist[i].hist(samples, bins=50)
            ax_inf_dist[i].axvline(data.x0[1], color="red")
            ax_inf_dist[i].set_title("t=$(times[i])")
            ax_inf_dist[i].set_xlabel("PC1")
            ax_inf_dist[i].set_ylabel("pdf")
            ax_inf_dist[i].set_xlim(xlim)
        end
    end
    fig_inf_dist.savefig(output_root * ".inf_dist.png", format="png", bbox_inches="tight")

    figure()
    fig = gcf()
    ax = gca()
    if data.d > 1
        samples = rand(MultivariateNormal(eq_theta, eq_sigma), 1000)
        ax.hist2d(samples[1,:], samples[2,:], bins=50)
        ax.scatter([data.x0[1]], [data.x0[2]], marker="o", color="red", s=30)
        ax.set_title("t=+∞")
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    else
        samples = rand(Normal(eq_theta[1], eq_sigma[1,1]), 1000)
        ax.hist(samples, bins=50)
        ax.axvline(data.x0[1], color="red")
        ax.set_title("t=+∞")
        ax.set_xlabel("PC1")
        ax.set_ylabel("pdf")
    end
    fig.savefig(output_root * ".inf_dist_equilibrium.png", format="png", bbox_inches="tight")
end



function compute_scores(J_tens, h_tens, wt, L, output_root)
    frob_norm(x) = compute_frob_norm(x, L, 21)
    frobenius_norm_zerosumgauge = compute_norm(J_tens, h_tens, ZeroSumGauge(), frob_norm)
    frobenius_norm_zerosumgauge_apc = corr_APC(frobenius_norm_zerosumgauge)
    frobenius_norm_wildtypegauge = compute_norm(J_tens, h_tens, WildType(wt), frob_norm)
    frobenius_norm_wildtypegauge_apc = corr_APC(frobenius_norm_wildtypegauge)

    frobenius_score_zerosumgauge = PlmDCA.compute_ranking(frobenius_norm_zerosumgauge)
    frobenius_score_zerosumgauge_apc = PlmDCA.compute_ranking(frobenius_norm_zerosumgauge_apc)
    frobenius_score_wildtypegauge = PlmDCA.compute_ranking(frobenius_norm_wildtypegauge)
    frobenius_score_wildtypegauge_apc = PlmDCA.compute_ranking(frobenius_norm_wildtypegauge_apc)

    open(output_root * ".scores.zerosumgauge.tsv", "w") do io
        for (a,b,c) in frobenius_score_zerosumgauge
            println(io, a, "\t", b, "\t", c)
        end
    end

    open(output_root * ".scores.zerosumgauge_apc.tsv", "w") do io
        for (a,b,c) in frobenius_score_zerosumgauge_apc
            println(io, a, "\t", b, "\t", c)
        end
    end

    open(output_root * ".scores.wildtypegauge.tsv", "w") do io
        for (a,b,c) in frobenius_score_wildtypegauge
            println(io, a, "\t", b, "\t", c)
        end
    end

    open(output_root * ".scores.wildtypegauge_apc.tsv", "w") do io
        for (a,b,c) in frobenius_score_wildtypegauge_apc
            println(io, a, "\t", b, "\t", c)
        end
    end

    return frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc, 
        frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc
end


function compute_ppv(frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc, 
    frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc, true_contacts, L, output_root)
    PyPlot.matplotlib.rcParams["svg.fonttype"] = "none"

    ppv_frobenius_zerosumgauge = compute_true_positives(frobenius_score_zerosumgauge, true_contacts, x -> x>0.0) 
    ppv_frobenius_zerosumgauge_apc = compute_true_positives(frobenius_score_zerosumgauge_apc, true_contacts, x -> x>0.0) 
    ppv_frobenius_wildtypegauge = compute_true_positives(frobenius_score_wildtypegauge, true_contacts, x -> x>0.0) 
    ppv_frobenius_wildtypegauge_apc = compute_true_positives(frobenius_score_wildtypegauge_apc, true_contacts, x -> x>0.0)

    figure()
    plot(ppv_frobenius_zerosumgauge[1:L], label="zerosumgauge")
    plot(ppv_frobenius_zerosumgauge_apc[1:L], label="zerosumgauge_apc")
    plot(ppv_frobenius_wildtypegauge[1:L], label="wildtypegauge")
    plot(ppv_frobenius_wildtypegauge_apc[1:L], label="wildtypegauge_apc")
    xticks([0, L÷2, L], ["0", "L/2", "L"])
    legend()
    gcf().savefig(output_root * ".ppv.png", format="png", bbox_inches="tight")

    return ppv_frobenius_zerosumgauge, ppv_frobenius_zerosumgauge_apc,
        ppv_frobenius_wildtypegauge, ppv_frobenius_wildtypegauge_apc
end


function print_contact_plot(frobenius_score_zerosumgauge, frobenius_score_zerosumgauge_apc, 
    frobenius_score_wildtypegauge, frobenius_score_wildtypegauge_apc, true_contacts, L, output_root)
    PyPlot.matplotlib.rcParams["svg.fonttype"] = "none"

    fig_contact, ax_contact = subplots(1, 4, 6)
    contact_plot(frobenius_score_zerosumgauge, true_contacts, L, ax=ax_contact[1])
    ax_contact[1].set_title("Contacts ZeroSum Gauge")
    contact_plot(frobenius_score_zerosumgauge_apc, true_contacts, L, ax=ax_contact[2])
    ax_contact[2].set_title("Contacts ZeroSum Gauge APC")
    contact_plot(frobenius_score_wildtypegauge, true_contacts, L, ax=ax_contact[3])
    ax_contact[3].set_title("Contacts WildType Gauge")
    contact_plot(frobenius_score_wildtypegauge_apc, true_contacts, L, ax=ax_contact[4])
    ax_contact[4].set_title("Contacts WildType Gauge APC")

    map(x -> x.set_xlabel("site i"), ax_contact)
    map(x -> x.set_ylabel("site j"), ax_contact)

    fig_contact.savefig(output_root * ".contact.png", format="png", bbox_inches="tight")
end

function plot_gamma(output::Vector)

    gammas = zeros(length(output))
    gamma_est = zeros(length(output))
    for i in eachindex(output)
        pars_file = output[i] * ".pars.jld2"
        settings_file = output[i] * ".settings.jld2"
        pars = JLD2.load(pars_file)
        x = pars["x_opt"]
        settings = JLD2.load(settings_file)["model_settings"]
        # anisotropic / full-noise models: geometric mean of the mobilities (diag(M))
        gammas[i] = is_fullnoise_settings(settings) ? exp(mean(log.(diag(pars["M"])))) :
            is_aniso_settings(settings) ? exp(sum(aniso_u(x, settings.d)) / settings.d) :
            get_gamma(x, settings.d, settings)
        gamma_est[i] = get(pars, "gamma_min", NaN)
    end


    figure()
    fig = gcf()
    ax = gca()

    ax.plot(eachindex(gammas), gammas, label="inferred")
    ax.plot(eachindex(gammas), gamma_est, label="empirical")
    ax.legend()
    ax.set_xticks(eachindex(gammas), [basename(o) for o in output], rotation=90)

    return fig, ax, gammas, gamma_est
end


function compute_log_likelihood_variants(x::Pars,  data::Data, λ::Float64, ϵ_J::Float64, ϵ_Σ::Float64, output_root::String;
    gamma_param::Symbol)

    fig, ax = subplots(5, length(data.time), 6)    

    for i in eachindex(data.time)
        ll_vars = log_likelihood_variants(x, data, i, λ, ϵ_J, ϵ_Σ; gamma_param=gamma_param)
        log_counts = log.(data.round[i].w .+ 1e-12)
        idx = log_counts .> log(1e-8)
        rho_log = cor(ll_vars[idx], log_counts[idx])
        ax[1,i].scatter(ll_vars[idx], log_counts[idx]   , alpha=0.5)
        ax[1,i].set_title("t=$(data.time[i]), ρ=$(round(rho_log, digits=3))")
        ax[1,i].set_xlabel("log-likelihood variants")
        ax[1,i].set_ylabel("log (normalized) counts")

        rho = cor(exp.(ll_vars[idx]), data.round[i].w[idx])
        ax[2,i].scatter(exp.(ll_vars[idx]), data.round[i].w[idx], alpha=0.5)
        ax[2,i].set_title("t=$(data.time[i]), ρ=$(round(rho, digits=3)), all points")
        ax[2,i].set_xlabel("likelihood variants")
        ax[2,i].set_ylabel("(normalized) counts")

        ll_emp = empirical_log_likelihood(data, i)
        rho_log_emp = cor(ll_emp[idx], log_counts[idx])
        ax[3,i].scatter(ll_emp[idx], log_counts[idx]   , alpha=0.5)
        ax[3,i].set_title("t=$(data.time[i]), ρ=$(round(rho_log_emp, digits=3))")
        ax[3,i].set_xlabel("empirical log-likelihood variants")
        ax[3,i].set_ylabel("log (normalized) counts")

        rho_emp = cor(exp.(ll_emp[idx]), data.round[i].w[idx])
        ax[4,i].scatter(exp.(ll_emp[idx]), data.round[i].w[idx], alpha=0.5)
        ax[4,i].set_title("t=$(data.time[i]), ρ=$(round(rho_emp, digits=3)), all points")
        ax[4,i].set_xlabel("empirical likelihood variants")
        ax[4,i].set_ylabel("(normalized) counts")

        observed = data.round[i].w .> 1e-8
        ax[5,i].hist(ll_vars[observed], alpha=0.5, label="observed")
        ax[5,i].hist(ll_vars[.!observed], alpha=0.5, label="floor")
        ax[5,i].set_title("t=$(data.time[i])")
        ax[5,i].set_xlabel("log-likelihood variants")
        ax[5,i].set_ylabel("count")
        ax[5,i].legend()
    end

    fig.savefig(output_root * ".likelihood_vs_counts.png", format="png", bbox_inches="tight")
end

function compute_mean_covariance(x::Pars,  
    data::Data, lambda::Float64, 
    epsilon_J::Float64, 
    epsilon_sigma::Float64, 
    output_root::String; gamma_param::Symbol)

    fig, ax = subplots(2, length(data.time), 6)

    J = compute_J(x, data.d, epsilon_J)
    theta = compute_theta(x, data.d)
    gamma = get_gamma(x, data.d; param=gamma_param)
    for t in eachindex(data.round)
        mu, sigma = compute_parameters(J, theta, gamma, data.time[t], data.x0, data.d, lambda, epsilon_sigma)
        mu_emp = dropdims(mean(data.round[t].x[1:data.d, :], Weights(data.round[t].w), dims=2), dims=2)
        sigma_emp = cov(data.round[t].x[1:data.d, :], Weights(data.round[t].w), 2)
        rho_mu = cor(mu, mu_emp)
        rho_sigma = cor(vec(sigma), vec(sigma_emp))

        ax[1,t].scatter(mu, mu_emp)
        ax[1,t].set_title("mean t=$(data.time[t]), ρ=$(round(rho_mu, digits=3))")
        ax[1,t].set_xlabel("inferred mean")
        ax[1,t].set_ylabel("empirical mean")

        ax[2,t].scatter(vec(sigma), vec(sigma_emp))
        ax[2,t].set_title("covariance t=$(data.time[t]), ρ=$(round(rho_sigma, digits=3))")
        ax[2,t].set_xlabel("inferred covariance")
        ax[2,t].set_ylabel("empirical covariance")
    end

    fig.savefig(output_root * ".mean_covariance.png", format="png", bbox_inches="tight")
end



"""
    write_optimization_log(path; results, info, model_settings, data, gamma_min, ll_opt, g_res)

Write the `.optimization.log` of a training run: the Optim result, convergence, γ
(initial, final, prior term), how far the fit moved from the initial J and θ, the
restarts and the initialization diagnostics. Warnings (non-convergence, γ pulled by the
prior) are also printed to stdout.
"""
function write_optimization_log(path; results, info, model_settings, data, gamma_min, ll_opt, g_res)
    d = model_settings.d
    epsilon_J = model_settings.epsilon_J
    fixed = model_settings.fixed
    gp = gamma_param(model_settings)
    x_opt = Optim.minimizer(results)
    x_init = info.x_init
    warnings = String[]

    J_opt = compute_J(x_opt, d, epsilon_J)
    theta_opt = compute_theta(x_opt, d)
    J_init = compute_J(x_init, d, epsilon_J)
    theta_init = compute_theta(x_init, d)

    converged = Optim.converged(results)
    if !converged
        push!(warnings, "WARNING: optimization did NOT converge ($(Optim.iterations(results)) iterations, limit $(model_settings.iterations)).")
    end

    open(path, "w") do io
        print(io, "*** Optimization Results *** \n ", results, "\n")
        println(io, "converged: ", converged)
        println(io, "iterations: ", Optim.iterations(results))
        if !isnothing(get(info, :resumed_at, nothing))
            println(io, "resumed from checkpoint: restart ", info.resumed_at.restart, " at iteration ",
                info.resumed_at.iteration, " (iterations above count this session only; L-BFGS memory was reset)")
        end
        println(io, "objective: ", Optim.minimum(results))
        println(io, "lambda: ", model_settings.lambda, " (relative = ", get(model_settings, :lambda_relative, false),
            ") -> lambda_eff: ", lambda_eff(model_settings))
        if fixed == false
            γ_fin = get_gamma(x_opt, d; param=gp)
            γ_ini = get_gamma(x_init, d; param=gp)
            prior_term = gamma_prior_term(x_opt, d, model_settings.prior_gamma, gp)
            share = prior_term / abs(ll_opt)   # fraction of |objective| (the objective can be negative)
            println(io, "Gamma: ", γ_fin)
            println(io, "Gamma_init: ", γ_ini)
            println(io, "Gamma_min_empirical: ", gamma_min)
            println(io, "log(Gamma/Gamma_init): ", log(γ_fin / γ_ini))
            println(io, "gamma parametrization: ", gp)
            println(io, "gamma prior term at optimum: ", prior_term, " (objective ", ll_opt, ", share of |objective| ", share, ")")
            if abs(log(γ_fin / γ_ini)) > log(3.0) && abs(share) > 0.1
                push!(warnings, "WARNING: fitted gamma ($(γ_fin)) differs from gamma_init ($(γ_ini)) by more than a factor 3 " *
                    "while the gamma prior is $(round(100*share, digits=1))% of the objective: the fit is driven by the prior.")
            end
        end
        println(io, "|J_final - J_init| / |J_init|: ", norm(J_opt - J_init) / norm(J_init))
        println(io, "|theta_final|: ", norm(theta_opt), " (|theta_init|: ", norm(theta_init), ")")
        print(io, "extrema |J|: ", extrema(abs.(J_opt)), "\n")
        print(io, "extrema eig(J): ", extrema(eigvals(Symmetric(J_opt))), "\n")
        print(io, "extrema |h|: ", extrema(abs.(theta_opt)), "\n")
        if fixed == false
            print(io, "x[gamma]: ", x_opt[gamma_index(d)], "\n")
        end
        print(io, "extrema |x[J]|: ", extrema(abs.(x_opt[1:n_couplings(d)])), "\n")
        print(io, "extrema |x[h]|: ", extrema(abs.(x_opt[n_couplings(d)+1:n_couplings(d)+d])), "\n")
        print(io, "max |g|: ", maximum(abs.(g_res)), "\n")
        print(io, "max |g|/|f|: ", maximum(abs.(g_res))/abs(ll_opt), "\n")
        print(io, "\n")
        if length(info.restarts) > 1
            println(io, "*** Restarts ***")
            for r in info.restarts
                println(io, r)
            end
            println(io)
        end
        if haskey(info, :diag_init)
            print_initialization_diagnostics(io, info.diag_init, data)
        end
        for w in warnings
            println(io, w)
        end
        isempty(warnings) || println(io)
        print(io, "MODEL SETTINGS: \n ")
        for (name, value) in pairs(model_settings)
            println(io, "$(name): $(value)")
        end
    end

    for w in warnings
        println(w)
    end
    return warnings
end


"""
    write_optimization_trace(path_root, trace)

Write the per-iteration record of an Optim fit (`info.trace`, see `optimize_checkpointed`)
as a tab-separated table `<path_root>.trace.tsv`: one row per L-BFGS iteration with the
restart, the iteration, the objective, `g_norm` = max |∂f/∂x| (the quantity `g_abstol` is
compared with), γ and the seconds since the start of this session. Plot it with whatever
you like; nothing is plotted here.

The trace is what the optimizer saw: the first row is the initial point, and a fit resumed
from a checkpoint continues the trace of the earlier session (its `seconds` restart from 0
at each resume).
"""
function write_optimization_trace(path_root, trace; gamma::Bool=true)

    isempty(trace) && return nothing

    open(path_root * ".trace.tsv", "w") do io
        println(io, "restart\titeration\tobjective\tg_norm\tgamma\tseconds")
        for e in trace
            println(io, get(e, :restart, 1), "\t", e.iteration, "\t", e.value, "\t", e.g_norm,
                "\t", e.gamma, "\t", e.seconds)
        end
    end

    return path_root * ".trace.tsv"
end
