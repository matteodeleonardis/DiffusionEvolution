# Acceptance tests of the full anisotropic fit (src/learn_anisotropic.jl), at small d,
# following §5 of the runbook "Anisotropic noise via a diagonal M" (rev. 2):
#
#   5.1  isotropic limit: u = log γ0 reproduces log_likelihood_gamma (data term and priors)
#   5.2  stationarity: Σ(t) → Γ^{-1} for strongly anisotropic m, independent of m
#   5.3  factor order: (I - Λ^{2t})Γ^{-1} ≠ Γ^{-1}(I - Λ^{2t}); the first is the kernel's
#   5.4  moment ODE: dΣ/dt = -BΣ - ΣB' + 2M, B = MΓ (finite differences in t)
#   5.5  reversibility: Λ^t Γ^{-1} = Γ^{-1} (Λ^t)', spectrum of MΓ real and positive
#   5.6  gradients of the full objective vs finite differences (warm start and random u)
#   5.7  Euler–Maruyama simulation (1e5 trajectories, d = 5, m over two decades) vs formulas
#   5.8  parameter recovery from simulated anisotropic data at the real observation
#        times, in the full and the leave-last-round-out settings
#
# Run with:  julia --project=. test/anisotropic_training_tests.jl

using DiffusionEvolution
using DiffusionEvolution: Data, Sample, compute_J, compute_theta, log_likelihood_gamma,
    log_likelihood_aniso, aniso_data_term, ou_data_term, mobility_workspace, npars,
    npars_gamma, n_couplings, Jindex, gamma_index, aniso_u, mobility_from_logm,
    learn_aniso_optim, aniso_objective_terms, log_likelihood_variants, transition_probability
using LinearAlgebra, Random, Test, Statistics, Printf

Random.seed!(20261215)

"Random SPD Γ with a spread-out spectrum."
function random_Γ(d; ϵ=1e-2)
    B = randn(d, d) ./ sqrt(d)
    return Symmetric(B * B' + ϵ * I) |> Matrix
end

"Parameter vector x (isotropic layout, γ slot set to x_γ) whose compute_J is ≈ Γ."
function x_from_Γ(Γ, θ, ϵ_J; extra)
    d = length(θ)
    # J = F F' with F upper triangular: F = reverse-Cholesky of Γ - ϵ_J I
    P = reverse(Matrix(I, d, d), dims=1)
    U = cholesky(Symmetric(P * (Γ - ϵ_J * I) * P)).L     # P Γ P = L L'  ->  Γ = (P L P)(P L P)'
    F = P * U * P                                        # upper triangular
    x = zeros(n_couplings(d))
    for j in 1:d, i in 1:j
        x[Jindex(i, j, d)] = i == j ? log(expm1(F[i, i])) : F[i, j]
    end
    return vcat(x, θ, extra)
end

"Weighted samples -> Data (uniform weights)."
function make_data(x0, X::Array{Float64,3}, times)
    d, n, T = size(X)
    rounds = [Sample(X[:, :, k], fill(1.0 / n, n)) for k in 1:T]
    return Data(Vector{Float64}(x0), rounds, collect(Int, times), n, d)
end

"Exact-kernel samples of the anisotropic model at `times`, independently from x0."
function sample_rounds(Γ, θ, m, x0, times, n)
    d = length(θ)
    X = zeros(d, n, length(times))
    for (k, t) in enumerate(times)
        ws = mobility_workspace(m, Γ, t)
        μ = θ .+ ws.Λ * (x0 .- θ)
        X[:, :, k] = μ .+ cholesky(Symmetric(ws.Σ0)).L * randn(d, n)
    end
    return X
end

Optim_converged(res) = DiffusionEvolution.Optim.converged(res)

const LOG = IOBuffer()
logp(args...) = (s = string(args...); println(s); println(LOG, s))

@testset "anisotropic training" begin
    d = 6
    ϵ_J, ϵ_Σ, λ = 1e-9, 1e-12, 1e-3
    prior_J, prior_θ, prior_γ = 0.01, 0.01, 1e-3
    Γ = random_Γ(d)
    θ = 0.5 .* randn(d)
    x0 = 0.3 .* randn(d)
    m_aniso = exp.(range(log(0.01), log(1.0), length=d))[randperm(d)]   # two decades

    @testset "5.1 isotropic limit" begin
        times = [1, 2, 3, 4, 5, 15]
        γ0 = 0.07
        X = sample_rounds(Γ, θ, fill(γ0, d), x0, times, 300)
        data = make_data(x0, X, times)
        x_iso = x_from_Γ(Γ, θ, ϵ_J; extra=[log(γ0)])
        x_an = aniso_x_from_isotropic(x_iso, d)
        f_iso = log_likelihood_gamma(x_iso, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ; gamma_param=:exp)
        f_an = log_likelihood_aniso(x_an, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ)
        t_iso = isotropic_objective_terms(x_iso, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ)
        t_an = aniso_objective_terms(x_an, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ)
        logp(@sprintf("5.1 objective iso %.15e  aniso %.15e  rel %.2e", f_iso, f_an, abs(f_iso - f_an) / abs(f_iso)))
        logp(@sprintf("    data term iso %.15e  aniso %.15e  rel %.2e", t_iso.data, t_an.data,
            abs(t_iso.data - t_an.data) / abs(t_iso.data)))
        @test isapprox(f_iso, f_an; rtol=1e-10)
        @test isapprox(t_iso.data, t_an.data; rtol=1e-10)
        @test isapprox(t_iso.prior_gamma, t_an.prior_gamma; rtol=1e-12)
        # per round as well
        for k in eachindex(times)
            dk = make_data(x0, X[:, :, k:k], times[k:k])
            a = ou_data_term(compute_J(x_iso, d, ϵ_J), θ, γ0, dk, λ, ϵ_Σ)
            b = aniso_data_term(compute_J(x_iso, d, ϵ_J), θ, fill(γ0, d), dk, λ, ϵ_Σ)
            @test isapprox(a, b; rtol=1e-10)
        end
    end

    @testset "5.2 stationarity, independent of m" begin
        iΓ = inv(Γ)
        errs = Float64[]
        for scale in (1e-2, 1.0, 1e2)
            m = scale .* m_aniso
            tbig = 60.0 / (minimum(m) * eigmin(Γ))
            Σ∞ = mobility_workspace(m, Γ, tbig).Σ0
            push!(errs, maximum(abs, Σ∞ - iΓ) / maximum(abs, iΓ))
        end
        logp("5.2 max rel |Σ(∞) - Γ^-1| for m scaled by 1e-2, 1, 1e2: ", errs)
        @test all(<(1e-8), errs)
    end

    @testset "5.3 factor order" begin
        t = 2.0
        ws = mobility_workspace(m_aniso, Γ, t)
        Λ2 = mobility_workspace(m_aniso, Γ, 2t).Λ
        right = (I - Λ2) * inv(Γ)
        wrong = inv(Γ) * (I - Λ2)
        e_right = maximum(abs, right - ws.Σ0) / maximum(abs, ws.Σ0)
        e_wrong = maximum(abs, wrong - ws.Σ0) / maximum(abs, ws.Σ0)
        logp(@sprintf("5.3 |(I-Λ^2t)Γ^-1 - Σ| = %.2e,  |Γ^-1(I-Λ^2t) - Σ| = %.2e", e_right, e_wrong))
        @test e_right < 1e-10
        @test e_wrong > 1e-3
        # and Λ is the matrix exponential of -tMΓ (reference, dense)
        @test maximum(abs, ws.Λ - exp(-t * Diagonal(m_aniso) * Γ)) < 1e-10
    end

    @testset "5.4 moment ODE" begin
        B = Diagonal(m_aniso) * Γ
        M = Diagonal(m_aniso)
        errs = Float64[]
        for t in (0.3, 2.0, 10.0)
            h = 1e-4 * t
            Σp = mobility_workspace(m_aniso, Γ, t + h).Σ0
            Σm = mobility_workspace(m_aniso, Γ, t - h).Σ0
            Σ = mobility_workspace(m_aniso, Γ, t).Σ0
            dΣ = (Σp - Σm) / (2h)
            rhs = -B * Σ - Σ * B' + 2M
            push!(errs, maximum(abs, dΣ - rhs) / maximum(abs, rhs))
        end
        logp("5.4 rel |dΣ/dt - (-BΣ - ΣB' + 2M)| at t = 0.3, 2, 10: ", errs)
        @test all(<(1e-6), errs)
    end

    @testset "5.5 reversibility" begin
        iΓ = inv(Γ)
        Λ = mobility_workspace(m_aniso, Γ, 1.5).Λ
        e = maximum(abs, Λ * iΓ - iΓ * Λ') / maximum(abs, iΓ)
        ev = eigvals(Diagonal(m_aniso) * Γ)
        logp(@sprintf("5.5 |Λ Γ^-1 - Γ^-1 Λ'| = %.2e, max |Im spec(MΓ)| = %.1e, min Re = %.3e",
            e, maximum(abs, imag.(ev)), minimum(real.(ev))))
        @test e < 1e-10
        @test maximum(abs, imag.(ev)) < 1e-10 && minimum(real.(ev)) > 0
        @test isapprox(sort(real.(ev)), aniso_rates(Γ, m_aniso); rtol=1e-8)
    end

    @testset "5.6 gradients" begin
        times = [1, 2, 3, 4, 5, 15]
        X = sample_rounds(Γ, θ, m_aniso, x0, times, 300)
        data = make_data(x0, X, times)
        x_iso = x_from_Γ(Γ, θ, ϵ_J; extra=[log(0.1)])
        for (name, x) in (("warm start", aniso_x_from_isotropic(x_iso, d)),
                          ("random u", vcat(x_iso[1:npars(d)], log(0.1) .+ 1.5 .* randn(d))))
            chk = check_aniso_gradient(x, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ;
                idx=collect(1:length(x)))
            logp(@sprintf("5.6 gradient (%s): max rel discrepancy over all %d coordinates = %.2e",
                name, length(x), chk.max_rel))
            @test chk.max_rel < 1e-6
        end
        # degenerate spectrum of A (Γ = I, m isotropic): the Loewner limit, no NaN
        xI = x_from_Γ(Matrix(1.0I, d, d), θ, ϵ_J; extra=[log(0.1)])
        chk = check_aniso_gradient(aniso_x_from_isotropic(xI, d), data, λ, prior_J, prior_θ, prior_γ,
            ϵ_J, ϵ_Σ; idx=collect(1:npars(d)+d))
        logp(@sprintf("5.6 gradient at the degenerate point Γ = I, m = γ: max rel = %.2e", chk.max_rel))
        @test chk.max_rel < 1e-6 && all(isfinite, chk.analytic)
        # u prior centred on log γ0: gradient, and the prior vanishes at the warm start
        xr = vcat(x_iso[1:npars(d)], log(0.1) .+ 1.5 .* randn(d))
        chk = check_aniso_gradient(xr, data, λ, prior_J, prior_θ, 10.0, ϵ_J, ϵ_Σ;
            idx=collect(1:length(xr)), u_center=log(0.1))
        logp(@sprintf("5.6 gradient with u_center = log γ0 (prior_γ = 10): max rel = %.2e", chk.max_rel))
        @test chk.max_rel < 1e-6
        tw = aniso_objective_terms(aniso_x_from_isotropic(x_iso, d), data, λ, prior_J, prior_θ, 10.0,
            ϵ_J, ϵ_Σ; u_center=log(0.1))
        @test abs(tw.prior_gamma) < 1e-14
    end

    @testset "variant likelihoods and transitions (rand_seq_analysis)" begin
        times = [1, 2, 3, 4, 5, 15]
        X = sample_rounds(Γ, θ, m_aniso, x0, times, 50)
        data = make_data(x0, X, times)
        x_iso = x_from_Γ(Γ, θ, ϵ_J; extra=[log(0.1)])
        xw = aniso_x_from_isotropic(x_iso, d)
        err_ll = maximum(maximum(abs, log_likelihood_variants_aniso(xw, data, t, λ, ϵ_J, ϵ_Σ) .-
            log_likelihood_variants(x_iso, data, t, λ, ϵ_J, ϵ_Σ; gamma_param=:exp)) for t in eachindex(times))
        ch = collect(1:10)
        err_tr = maximum(abs, transition_probability_aniso(xw, data, data, ch, 2, 6, λ, ϵ_J, ϵ_Σ) .-
            transition_probability(x_iso, data, data, ch, 2, 6, λ, ϵ_J, ϵ_Σ; gamma_param=:exp))
        logp(@sprintf("rand_seq: variant ll aniso vs iso at u = log γ: %.2e; transition: %.2e", err_ll, err_tr))
        @test err_ll < 1e-10 && err_tr < 1e-10
        # anisotropic m: variant ll is the Gaussian density with the kernel moments
        xa = vcat(x_iso[1:npars(d)], log.(m_aniso))
        Λ, Σ0 = aniso_kernel(compute_J(xa, d, ϵ_J), m_aniso, times[3])
        μ = θ .+ Λ * (x0 .- θ)
        Σr = (1 - λ) .* Σ0 + (λ + ϵ_Σ) * I
        ref = [(-0.5 * (logdet(Σr) + d * log(2π)) - 0.5 * dot(v .- μ, Σr \ (v .- μ))) / d for v in eachcol(data.round[3].x)]
        @test maximum(abs, log_likelihood_variants_aniso(xa, data, 3, λ, ϵ_J, ϵ_Σ) .- ref) < 1e-10
    end

    @testset "5.7 simulation" begin
        d5 = 5
        Γ5 = random_Γ(d5; ϵ=0.2)
        θ5 = randn(d5)
        x05 = zeros(d5)
        m5 = exp.(range(log(0.05), log(5.0), length=d5))       # two decades
        times = [0.5, 1.0, 3.0]
        n = 100_000
        dt = 1e-3
        X = simulate_ou_aniso(Γ5, θ5, m5, x05; nsamples=n, times=times, dt=dt)
        for (k, t) in enumerate(times)
            ws = mobility_workspace(m5, Γ5, t)
            μ = θ5 .+ ws.Λ * (x05 .- θ5)
            Xk = X[:, :, k]
            μ̂ = vec(mean(Xk, dims=2))
            Σ̂ = cov(Xk, dims=2)
            # Monte-Carlo standard errors
            se_μ = sqrt.(diag(ws.Σ0) ./ n)
            zμ = maximum(abs.(μ̂ .- μ) ./ se_μ)
            se_Σ = sqrt.((ws.Σ0 .^ 2 .+ diag(ws.Σ0) * diag(ws.Σ0)') ./ n)
            zΣ = maximum(abs.(Σ̂ .- ws.Σ0) ./ se_Σ)
            logp(@sprintf("5.7 t = %.1f: max |μ̂-μ|/se = %.2f, max |Σ̂-Σ|/se = %.2f (Euler dt = %g, %d paths)",
                t, zμ, zΣ, dt, n))
            # Euler bias is O(dt m Γ) ≲ 1e-2 relative; a transpose/order error is O(1)
            @test zμ < 6
            @test zΣ < 8
        end
    end

    @testset "5.8 parameter recovery" begin
        # strong signal: many samples, so the recovery measures identifiability, not noise
        for (label, times_full) in (("DHFR-like", [1, 2, 3, 4, 5, 15]), ("PSE1-like", [10, 20]))
            d8 = 4
            Γ8 = random_Γ(d8; ϵ=0.5)
            θ8 = randn(d8)
            x08 = 0.5 .* randn(d8)
            # rates ξ t ~ O(1) over the observation window, so m is identifiable
            scale = 1.0 / (maximum(times_full) * eigmax(Γ8))
            m8 = scale .* exp.(range(log(0.3), log(3.0), length=d8))[randperm(d8)]
            for setting in ("full", "lastout")
                times = setting == "full" ? times_full : times_full[1:end-1]
                X = sample_rounds(Γ8, θ8, m8, x08, times, 20_000)
                data = make_data(x08, X, times)
                # isotropic-like start: Γ = I, θ = 0, u = log(geomean m) * 1 (like a cold warm start)
                xs = x_from_Γ(Matrix(1.0I, d8, d8), zeros(d8), 1e-9; extra=fill(log(scale), d8))
                res, info = learn_aniso_optim(data, xs; lambda=1e-6, prior_J=0.0, prior_theta=0.0,
                    prior_gamma=0.0, epsilon_J=1e-9, epsilon_sigma=1e-12, iterations=5000,
                    g_abstol=1e-8)
                x̂ = res.minimizer
                m̂ = mobility_from_logm(aniso_u(x̂, d8))
                Γ̂ = compute_J(x̂, d8, 1e-9)
                θ̂ = compute_theta(x̂, d8)
                # objective at the truth (λ tiny, no priors): the optimizer must do at least as well
                xtrue = x_from_Γ(Γ8, θ8, 1e-9; extra=log.(m8))
                f_true = log_likelihood_aniso(xtrue, data, 1e-6, 0.0, 0.0, 0.0, 1e-9, 1e-12)
                f_hat = res.minimum
                em = maximum(abs, log.(m̂ ./ m8))
                eΓ = norm(Γ̂ - Γ8) / norm(Γ8)
                eθ = norm(θ̂ - θ8) / norm(θ8)
                logp(@sprintf("5.8 %s %-7s times=%s: converged=%s iters=%d  f(fit)-f(true) = %.2e  max|log m̂/m| = %.3f  |Γ̂-Γ|/|Γ| = %.3f  |θ̂-θ|/|θ| = %.3f",
                    label, setting, string(times), Optim_converged(res), info.iterations, f_hat - f_true, em, eΓ, eθ))
                @test Optim_converged(res)
                @test f_hat <= f_true + 1e-8
                if !(label == "PSE1-like" && setting == "lastout")
                    @test em < 0.15
                end
                # Γ and θ errors are reported, not required: with few observation times the
                # (Γ, θ) directions that move the mean little are weakly identified (§9).
                # PSE1 lastout: a single observation time; nothing is required but optimality.
            end
        end
    end
end


mkpath(joinpath(@__DIR__, "logs"))
open(joinpath(@__DIR__, "logs", "anisotropic_acceptance.txt"), "w") do io
    write(io, String(take!(LOG)))
end
