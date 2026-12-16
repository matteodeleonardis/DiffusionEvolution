# Tests of the full-noise OU model (src/learn_fullnoise.jl), M = L L' symmetric positive
# definite, at small d:
#
#   F.1  N = 0 reproduces the diagonal model (objective, data term, priors) exactly
#   F.2  kernel: Σ(t) = (I - Λ^{2t})Γ⁻¹, Σ(∞) = Γ⁻¹ for any M, moment ODE
#        dΣ/dt = -BΣ - ΣB' + 2M with B = MΓ, reversibility Λ Γ⁻¹ = Γ⁻¹ Λ'
#   F.3  gradient of the full objective vs central differences (all coordinates)
#   F.4  variant log-likelihoods / transitions match the direct Gaussian formula, and the
#        diagonal model at N = 0
#   F.5  recovery of a correlated M from simulated data at the real observation times
#
# Run with:  julia --project=. test/fullnoise_tests.jl

using DiffusionEvolution
using DiffusionEvolution: Data, Sample, compute_J, compute_theta, npars, n_couplings, Jindex,
    log_likelihood_aniso, aniso_data_term, full_data_term, full_x_from_aniso, aniso_u_range,
    log_likelihood_full, check_full_gradient, full_kernel, full_L, full_M, learn_full_optim,
    log_likelihood_variants_full, transition_probability_full, log_likelihood_variants_aniso,
    transition_probability_aniso, full_v_range, full_n_range, npars_full, aniso_kernel
using LinearAlgebra, Random, Test, Statistics, Printf

Random.seed!(20261216)

random_Γ(d; ϵ=1e-2) = (B = randn(d, d) ./ sqrt(d); Matrix(Symmetric(B * B' + ϵ * I)))

function x_from_Γ(Γ, θ, ϵ_J; extra)
    d = length(θ)
    P = reverse(Matrix(I, d, d), dims=1)
    U = cholesky(Symmetric(P * (Γ - ϵ_J * I) * P)).L
    F = P * U * P
    x = zeros(n_couplings(d))
    for j in 1:d, i in 1:j
        x[Jindex(i, j, d)] = i == j ? log(expm1(F[i, i])) : F[i, j]
    end
    return vcat(x, θ, extra)
end

make_data(x0, X, times) = (n = size(X, 2); Data(Vector{Float64}(x0),
    [Sample(X[:, :, k], fill(1.0 / n, n)) for k in axes(X, 3)], collect(Int, times), n, size(X, 1)))

function sample_rounds_full(Γ, θ, L, x0, times, n)
    d = length(θ)
    X = zeros(d, n, length(times))
    for (k, t) in enumerate(times)
        Λ, Σ0 = full_kernel(Γ, L, t)
        X[:, :, k] = (θ .+ Λ * (x0 .- θ)) .+ cholesky(Symmetric(Σ0)).L * randn(d, n)
    end
    return X
end

"Packed parameters [v; n] of a lower-triangular L with positive diagonal."
function vn_from_L(L)
    d = size(L, 1)
    s = diag(L)
    N = (L ./ s) - I
    return vcat(log.(s), [N[i, j] for j in 1:d for i in j+1:d])
end

const LOG = IOBuffer()
logp(args...) = (s = string(args...); println(s); println(LOG, s))

@testset "full-noise model" begin
    d = 5
    ϵ_J, ϵ_Σ, λ = 1e-9, 1e-12, 1e-3
    prior_J, prior_θ, prior_γ, prior_N = 0.01, 0.01, 1e-3, 0.01
    Γ = random_Γ(d)
    θ = 0.5 .* randn(d)
    x0 = 0.3 .* randn(d)
    # a correlated M over about one decade
    Ltrue = Matrix(LowerTriangular(0.4 .* randn(d, d)))
    Ltrue[diagind(Ltrue)] .= exp.(range(log(0.1), log(0.4), length=d))
    Mtrue = Ltrue * Ltrue'

    @testset "F.1 diagonal limit" begin
        times = [1, 2, 3, 4, 5, 15]
        X = sample_rounds_full(Γ, θ, Ltrue, x0, times, 200)
        data = make_data(x0, X, times)
        x_an = x_from_Γ(Γ, θ, ϵ_J; extra=log.(exp.(randn(d)) .* 0.1))
        xf = full_x_from_aniso(x_an, d)
        for uc in (0.0, log(0.1))
            fa = log_likelihood_aniso(x_an, data, λ, prior_J, prior_θ, prior_γ, ϵ_J, ϵ_Σ; u_center=uc)
            ff = log_likelihood_full(xf, data, λ, prior_J, prior_θ, prior_γ, prior_N, ϵ_J, ϵ_Σ; u_center=uc)
            logp(@sprintf("F.1 N = 0 (u_center = %.2f): full %.15e  diagonal %.15e  rel %.1e", uc, ff, fa, abs(ff - fa) / abs(fa)))
            @test abs(ff - fa) / abs(fa) < 1e-12
        end
    end

    @testset "F.2 kernel" begin
        for t in (0.5, 3.0, 20.0)
            Λ, Σ0 = full_kernel(Γ, Ltrue, t)
            B = Mtrue * Γ
            @test norm(Λ - exp(-t .* B)) / norm(Λ) < 1e-10
            @test norm(Σ0 - (I - Λ * Λ) / Γ) / norm(Σ0) < 1e-10
            @test norm(Λ / Γ - (Γ \ Λ')) / norm(Λ / Γ) < 1e-10
            h = 1e-5
            dΣ = (full_kernel(Γ, Ltrue, t + h)[2] - full_kernel(Γ, Ltrue, t - h)[2]) ./ (2h)
            ode = -B * Σ0 - Σ0 * B' + 2 .* Mtrue
            logp(@sprintf("F.2 t = %4.1f: |Λ - e^{-tB}| ok, ODE rel err %.1e", t, norm(dΣ - ode) / norm(ode)))
            @test norm(dΣ - ode) / norm(ode) < 1e-6
        end
        Λ, Σ0 = full_kernel(Γ, 30 .* Ltrue, 1.0e5)
        logp(@sprintf("F.2 Σ(∞) vs Γ⁻¹: rel %.1e", norm(Σ0 - inv(Γ)) / norm(inv(Γ))))
        @test norm(Σ0 - inv(Γ)) / norm(inv(Γ)) < 1e-8
    end

    @testset "F.3 gradient" begin
        times = [10, 20]
        X = sample_rounds_full(Γ, θ, Ltrue, x0, times, 200)
        data = make_data(x0, X, times)
        for (name, vn) in (("random L", vn_from_L(Ltrue) .+ 0.1 .* randn(d + div(d * (d - 1), 2))),
                           ("N = 0", vcat(log(0.2) .+ 0.3 .* randn(d), zeros(div(d * (d - 1), 2)))))
            x = x_from_Γ(Γ, θ, ϵ_J; extra=vn)
            chk = check_full_gradient(x, data, λ, prior_J, prior_θ, prior_γ, prior_N, ϵ_J, ϵ_Σ; u_center=log(0.05))
            logp(@sprintf("F.3 gradient (%s): max rel discrepancy over all %d coordinates = %.2e", name, length(x), chk.max_rel))
            @test chk.max_rel < 1e-6
        end
        # degenerate A (Γ = I, M = I)
        xI = x_from_Γ(Matrix(1.0I, d, d), θ, ϵ_J; extra=vcat(zeros(d), zeros(div(d * (d - 1), 2))))
        chk = check_full_gradient(xI, data, λ, prior_J, prior_θ, prior_γ, prior_N, ϵ_J, ϵ_Σ)
        logp(@sprintf("F.3 gradient at Γ = I, M = I: max rel %.2e", chk.max_rel))
        @test chk.max_rel < 1e-6 && all(isfinite, chk.analytic)
    end

    @testset "F.4 variant likelihoods" begin
        times = [1, 2, 3, 4, 5, 15]
        X = sample_rounds_full(Γ, θ, Ltrue, x0, times, 40)
        data = make_data(x0, X, times)
        x = x_from_Γ(Γ, θ, ϵ_J; extra=vn_from_L(Ltrue))
        @test norm(full_L(x, d) - Ltrue) < 1e-12
        Λ, Σ0 = full_kernel(compute_J(x, d, ϵ_J), Ltrue, times[3])
        μ = θ .+ Λ * (x0 .- θ)
        Σr = (1 - λ) .* Σ0 + (λ + ϵ_Σ) * I
        ref = [(-0.5 * (logdet(Σr) + d * log(2π)) - 0.5 * dot(v .- μ, Σr \ (v .- μ))) / d for v in eachcol(data.round[3].x)]
        @test maximum(abs, log_likelihood_variants_full(x, data, 3, λ, ϵ_J, ϵ_Σ) .- ref) < 1e-10
        x_an = x_from_Γ(Γ, θ, ϵ_J; extra=log.(diag(Mtrue)))
        xf = full_x_from_aniso(x_an, d)
        e1 = maximum(abs, log_likelihood_variants_full(xf, data, 4, λ, ϵ_J, ϵ_Σ) .- log_likelihood_variants_aniso(x_an, data, 4, λ, ϵ_J, ϵ_Σ))
        e2 = maximum(abs, transition_probability_full(xf, data, data, 1:10, 2, 6, λ, ϵ_J, ϵ_Σ) .-
                          transition_probability_aniso(x_an, data, data, 1:10, 2, 6, λ, ϵ_J, ϵ_Σ))
        logp(@sprintf("F.4 variant ll / transition full(N=0) vs diagonal: %.1e / %.1e", e1, e2))
        @test e1 < 1e-10 && e2 < 1e-10
    end

    @testset "F.5 recovery of a correlated M" begin
        # PSE1-like: M scaled down so that the modes are not saturated at t = 10, 20
        # (saturated modes leave M unidentified, as on the real data)
        for (label, times, ls) in (("DHFR-like", [1, 2, 3, 4, 5, 15], 1.0), ("PSE1-like", [10, 20], 0.25))
            Lt = ls .* Ltrue; Mt = Lt * Lt'
            Γ5 = random_Γ(d; ϵ=0.5) ./ 5
            θ5 = 0.5 .* randn(d); x05 = 0.3 .* randn(d)
            X = sample_rounds_full(Γ5, θ5, Lt, x05, times, 20000)
            data = make_data(x05, X, times)
            xtrue = x_from_Γ(Γ5, θ5, ϵ_J; extra=vn_from_L(Lt))
            # start: true Γ, θ, diagonal of the true M, no correlations
            xs = x_from_Γ(Γ5, θ5, ϵ_J; extra=vcat(0.5 .* log.(diag(Mt)), zeros(div(d * (d - 1), 2))))
            pr = (0.0, 0.0, 0.0, 1e-6)
            f(x) = log_likelihood_full(x, data, λ, 0.0, 0.0, 0.0, 1e-6, ϵ_J, ϵ_Σ)
            res, info = learn_full_optim(data, xs; lambda=λ, prior_N=1e-6, epsilon_J=ϵ_J, epsilon_sigma=ϵ_Σ,
                iterations=3000, g_abstol=1e-7)
            xh = DiffusionEvolution.Optim.minimizer(res)
            Mh = full_M(xh, d)
            corr(M) = (s = sqrt.(diag(M)); M ./ (s * s'))
            ec = norm(corr(Mh) - corr(Mt)) / norm(corr(Mt) - I)
            ec0 = 1.0
            logp(@sprintf("F.5 %-9s: f(start)-f(true) = %+.2e  f(fit)-f(true) = %+.2e  corr(M) error %.3f (diagonal M: %.3f)  |M̂-M|/|M| = %.3f",
                label, f(xs) - f(xtrue), f(xh) - f(xtrue), ec, ec0, norm(Mh - Mt) / norm(Mt)))
            @test f(xh) <= f(xtrue) + 1e-3 * abs(f(xtrue))   # L-BFGS stopping, finite sample
            @test ec < 0.3 * ec0
        end
    end
end

mkpath(joinpath(@__DIR__, "logs"))
write(joinpath(@__DIR__, "logs", "fullnoise_tests.txt"), take!(LOG))
