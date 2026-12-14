# Unit tests of the anisotropic-mobility extension (src/anisotropic_mobility.jl).
#
#   1. Λ^t and Σ(t) at M = γI reproduce compute_lambda / compute_sigma.
#   2. Σ(t) is symmetric for a genuinely anisotropic M, and C = J^{-1} is stationary
#      (Σ(t) → J^{-1} as t grows) for every M — the Einstein property.
#   3. aniso_cost at M = γI equals ou_data_term on the same rounds (the "warm start
#      reproduces the current objective value" check of §7.1 of the note).
#   4. The analytic gradient matches central finite differences, at u = 0 and away.
#   5. fit_mobility recovers a planted anisotropic M from exact moments.
#
# Run with:  julia --project=. test/anisotropic_mobility_tests.jl

using DiffusionEvolution
using DiffusionEvolution: compute_lambda, compute_sigma, ou_data_term, Data, Sample,
                          mobility_workspace
using LinearAlgebra, Random, Test, Statistics

Random.seed!(20251215)

"A random SPD coupling matrix with a spread-out spectrum."
function random_J(d; ϵ=1e-3)
    B = randn(d, d) ./ sqrt(d)
    J = B * B' + ϵ * I
    return 0.5 * (J + J')
end

@testset "anisotropic mobility" begin
    d = 12
    J = random_J(d)
    θ = 0.3 .* randn(d)
    x0 = 0.2 .* randn(d)
    γ = 0.35
    times = [1, 3, 7]
    λ, ϵ = 0.01, 1e-8

    @testset "isotropic limit" begin
        m = fill(γ, d)
        for t in times
            μ, Σ0, Λ = aniso_moments(m, J, θ, x0, t)
            Λiso = compute_lambda(J, γ, t)
            Σiso = compute_sigma(J, Λiso, d)
            μiso = Λiso * x0 + (I - Λiso) * θ
            @test maximum(abs, Λ - Λiso) < 1e-10
            @test maximum(abs, Σ0 - Σiso) < 1e-10
            @test maximum(abs, μ - μiso) < 1e-10
        end
    end

    @testset "Einstein property" begin
        m = exp.(randn(d))                      # strongly anisotropic
        for t in times
            _, Σ0, _ = aniso_moments(m, J, θ, x0, t)
            @test maximum(abs, Σ0 - Σ0') < 1e-12 * maximum(abs, Σ0)
        end
        # stationary covariance is J^{-1} whatever M
        _, Σinf, Λinf = aniso_moments(m, J, θ, x0, 10^6)
        @test maximum(abs, Σinf - inv(J)) < 1e-6 * maximum(abs, inv(J))
        @test maximum(abs, Λinf) < 1e-6
    end

    # ---- rounds: samples drawn from the isotropic model, kept as mean/cov ----
    nsamp = 400
    rounds = MobilityRound[]
    samples = Sample[]
    for t in times
        Λ = compute_lambda(J, γ, t)
        μ = Λ * x0 + (I - Λ) * θ
        Σ = (1 - λ) * compute_sigma(J, Λ, d) + (λ + ϵ) * I
        X = μ .+ cholesky(Symmetric(Σ)).L * randn(d, nsamp)
        w = fill(1 / nsamp, nsamp)
        push!(samples, Sample(X, w))
        mk = X * w
        Ck = (X .- mk) * ((X .- mk) .* w')'
        push!(rounds, MobilityRound(t, mk, 0.5 * (Ck + Ck')))
    end
    data = Data(x0, samples, times, nsamp, d)

    @testset "warm start reproduces the isotropic objective" begin
        iso = ou_data_term(J, θ, γ, data, λ, ϵ)
        ani, _ = aniso_cost(fill(γ, d), J, θ, x0, rounds; λ=λ, ϵ=ϵ)
        @test isapprox(iso, ani; rtol=1e-10)
        # and so does the u parametrisation at u = 0
        f0, _ = aniso_objective(zeros(d), J, θ, x0, rounds, γ; λ=λ, ϵ=ϵ, prior_noise=1.0)
        @test isapprox(f0, iso; rtol=1e-10)
    end

    @testset "analytic gradient" begin
        for u in (zeros(d), 0.4 .* randn(d))
            chk = check_mobility_gradient(J, θ, x0, rounds, γ; λ=λ, ϵ=ϵ,
                                          prior_noise=0.7, u=u, n=d)
            @test chk.max_rel < 1e-6
        end
    end

    @testset "recovery of a planted mobility" begin
        # exact moments of an anisotropic model, then refit M with J, θ fixed
        mtrue = γ .* exp.(2 .* (0.8 .* randn(d)))
        # the round statistics are the model's own moments, floor included: the minimum
        # of the objective then sits exactly at mtrue
        exact = MobilityRound[]
        for t in times
            μ, Σ0, _ = aniso_moments(mtrue, J, θ, x0, t)
            push!(exact, MobilityRound(t, μ, (1 - λ) .* Σ0 .+ (λ + ϵ) .* Matrix(I, d, d)))
        end

        fit = fit_mobility(J, θ, x0, exact, γ; λ=λ, ϵ=ϵ, prior_noise=0.0, iterations=500)
        @test fit.f1 < fit.f0
        rel = maximum(abs, log.(fit.m ./ mtrue))
        @info "planted-mobility recovery" max_log_error = rel f0 = fit.f0 f1 = fit.f1
        @test rel < 0.05
    end
end
