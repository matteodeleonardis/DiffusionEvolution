#=
    optimum_diagnostics.jl d out_root [lastout]

Is the optimum of a trained DHFR model a real, well-conditioned minimum, or a point on a
flat plateau the optimizer stopped on?

Three checks on the model saved in `<out_root>.pars.jld2` / `.settings.jld2`:

1. gradient at the optimum (max |∂f/∂x|), compared with the stopping tolerance;
2. the Hessian spectrum (finite differences of the exact Zygote gradient): all
   eigenvalues > 0 means a true local minimum, and the condition number says how flat the
   softest direction is. The γ direction is reported separately;
3. the profile of the objective along γ: the objective with the other parameters held at
   their fitted values, and the profile likelihood, i.e. the objective with J and θ
   re-optimized at each fixed γ. The latter is the honest answer to "would a smaller γ do
   just as well?".

Writes `<out_root>.optimum_diagnostics.txt` (the report) and `.gamma_profile.tsv` (the
two gamma scans as a table). Nothing is plotted: plot the tsv yourself.
=#

using DiffusionEvolution, JLD2, LinearAlgebra, Printf, Statistics, Optim, NLSolversBase
const DE = DiffusionEvolution

d = parse(Int, ARGS[1])
out_root = ARGS[2]
lastout = length(ARGS) >= 3 && ARGS[3] == "lastout"

x_opt = JLD2.load(out_root * ".pars.jld2", "x_opt")
settings = JLD2.load(out_root * ".settings.jld2", "model_settings")
gp = DE.gamma_param(settings)
λ = DE.lambda_eff(settings)
ϵJ, ϵΣ = settings.epsilon_J, settings.epsilon_sigma
pJ, pθ, pγ = settings.prior_J, settings.prior_theta, settings.prior_gamma

data_dir = joinpath(@__DIR__, "../../data")
files = [joinpath(data_dir, "dhfr", f) for f in
    ["Round1_Q15_C10_aa.aln", "Round2_Q15_C10_aa.aln", "Round3_Q15_C10_aa.aln",
     "Round4_Q15_C10_aa.aln", "Round5_Q15_C10_aa.aln", "Gen15_aa.aln"]]
times = [1, 2, 3, 4, 5, 15]
if lastout
    files, times = files[1:end-1], times[1:end-1]
end
data, pca = DE.process_data(joinpath(data_dir, "dhfr/mDHFR_clean.fasta"),
    joinpath(data_dir, "dhfr/mDHFR.fasta"), files, times;
    whiten=settings.whiten, weight=settings.weight, d=d, extreme=settings.extreme)

f(x) = DE.log_likelihood_gamma(x, data, λ, pJ, pθ, pγ, ϵJ, ϵΣ; gamma_param=gp)
function g(x)
    gr = zeros(length(x))
    DE.optim_wrapper_gamma(x, gr, data, λ, pJ, pθ, pγ, ϵJ, ϵΣ; gamma_param=gp)
    return gr
end

ig = DE.gamma_index(d)
γ_opt = DE.get_gamma(x_opt, d; param=gp)
f_opt = f(x_opt)
g_opt = g(x_opt)

io = open(out_root * ".optimum_diagnostics.txt", "w")
log(args...) = (println(args...); println(io, args...); flush(io))

log("*** Optimum diagnostics, d = ", d, " ***")
log("objective at the optimum: ", f_opt)
log("gamma: ", γ_opt)
log("max |g|: ", maximum(abs, g_opt), "   (g_abstol of the fit: 1.0e-4)")
log("|dg/dx_gamma|: ", abs(g_opt[ig]))
log()

# ---- 2. Hessian ----------------------------------------------------------------------
log("*** Hessian (central differences of the gradient) ***")
n = length(x_opt)
H = zeros(n, n)
h = 1.0e-5
for i in 1:n
    xp = copy(x_opt); xp[i] += h
    xm = copy(x_opt); xm[i] -= h
    H[:, i] = (g(xp) .- g(xm)) ./ (2h)
end
H = 0.5 * (H + H')
ev = eigvals(Symmetric(H))
log("eigenvalues: min = ", minimum(ev), ", max = ", maximum(ev))
log("number of eigenvalues <= 0: ", count(<=(0.0), ev), " / ", n)
log("condition number (max/min |eig|): ", maximum(abs, ev) / minimum(abs, ev))
log("smallest 5 eigenvalues: ", sort(ev)[1:min(5, n)])
log("H[gamma,gamma] (curvature along x_gamma at fixed J, theta): ", H[ig, ig])
# curvature of the profile along gamma: Schur complement, i.e. the other parameters follow
Hrest = H[setdiff(1:n, ig), setdiff(1:n, ig)]
hcross = H[setdiff(1:n, ig), ig]
schur = H[ig, ig] - dot(hcross, Hrest \ hcross)
log("profile curvature along x_gamma (Schur complement, J and theta relax): ", schur)
log("  -> standard error of log(gamma) from the curvature alone (1/sqrt): ",
    schur > 0 ? 1 / sqrt(schur) : NaN)
log()

# ---- 3. gamma profile ----------------------------------------------------------------
log("*** Objective along gamma ***")
factors = [1e-3, 1e-2, 0.1, 0.3, 0.5, 1.0, 2.0, 3.0, 10.0, 100.0, 1000.0]

# fixed-parameter scan: only gamma moves
fixed_scan = Float64[]
for c in factors
    x = copy(x_opt)
    x[ig] = DE.gamma_to_x(c * γ_opt, gp)
    push!(fixed_scan, f(x))
end

# profile: J and theta re-optimized at fixed gamma (the gamma component of the gradient is
# zeroed, so L-BFGS never moves it)
function fg_fixed_gamma!(F, G, x)
    ll = 0.0
    if G !== nothing
        ll = DE.optim_wrapper_gamma(x, G, data, λ, pJ, pθ, pγ, ϵJ, ϵΣ; gamma_param=gp)
        G[ig] = 0.0
    elseif F !== nothing
        ll = f(x)
    end
    return ll
end

profile = Float64[]
for c in factors
    x = copy(x_opt)
    x[ig] = DE.gamma_to_x(c * γ_opt, gp)
    res = Optim.optimize(NLSolversBase.only_fg!(fg_fixed_gamma!), x, Optim.LBFGS(),
        Optim.Options(iterations=2000, g_abstol=1.0e-4, x_abstol=1.0e-5, x_reltol=1.0e-5))
    push!(profile, Optim.minimum(res))
    @printf("  gamma = %.3e (x%.3g): fixed = %.6f, profile = %.6f (%d iters, converged %s)\n",
        c * γ_opt, c, fixed_scan[length(profile)], Optim.minimum(res), Optim.iterations(res),
        Optim.converged(res))
    println(io, @sprintf("  gamma = %.3e (x%.3g): fixed = %.6f, profile = %.6f (%d iters, converged %s)",
        c * γ_opt, c, fixed_scan[length(profile)], Optim.minimum(res), Optim.iterations(res),
        Optim.converged(res)))
    flush(io)
end

open(out_root * ".gamma_profile.tsv", "w") do tsv
    println(tsv, "factor\tgamma\tobjective_fixed\tobjective_profile")
    for (k, c) in enumerate(factors)
        println(tsv, c, "\t", c * γ_opt, "\t", fixed_scan[k], "\t", profile[k])
    end
end

log()
log("best factor of the profile: ", factors[argmin(profile)],
    " (the fit is a minimum in gamma if this is 1)")
log("profile - f_opt at gamma/10 and gamma*10: ",
    profile[findfirst(==(0.1), factors)] - f_opt, ", ",
    profile[findfirst(==(10.0), factors)] - f_opt)
close(io)

println("written: ", out_root, ".optimum_diagnostics.txt / .gamma_profile.tsv")
