# Unit tests for the revised OU optimization (OU_optimization_fixes.md):
# J factorization / initialization, γ parametrization, objective gradient.

using DiffusionEvolution, Test, LinearAlgebra, Random, StatsBase
const DE = DiffusionEvolution

# small synthetic data set in d dimensions: M variants, weights per round
function synthetic_data(d; M=200, times=[1, 2, 3], seed=1)
    rng = MersenneTwister(seed)
    x0 = 0.3 .* randn(rng, d)
    X = x0 .+ 0.05 .* randn(rng, d, M)
    counts = rand(rng, M, length(times))
    return DE.collect_data(x0, X, counts, times)
end

# central finite differences
function fd_gradient(f, x; h=1e-6)
    g = similar(x)
    for i in eachindex(x)
        xp = copy(x); xp[i] += h
        xm = copy(x); xm[i] -= h
        g[i] = (f(xp) - f(xm)) / (2h)
    end
    return g
end

@testset "OU optimization fixes" begin

    @testset "upper_factor / compute_J of the initialization" begin
        rng = MersenneTwister(2)
        for d in (1, 3, 7)
            A = randn(rng, d, d)
            J_target = A * A' + 0.5I
            U = DE.upper_factor(J_target)
            @test istriu(U)
            @test all(diag(U) .> 0)
            @test U * U' ≈ J_target

            x = zeros(DE.npars_gamma(d))
            DE.set_J_parameters!(x, J_target, d)
            @test DE.compute_J(x, d, 0.0) ≈ J_target

            # round-based init: J = inverse covariance of the round
            X = randn(rng, d, 50)
            w = rand(rng, 50)
            DE.init_cov!(x, X, w; d=d, init_gamma=0.3)
            C = cov(X, Weights(w), 2)
            @test DE.compute_J(x, d, 0.0) ≈ inv(C) rtol = 1e-8
            @test DE.compute_theta(x, d) ≈ vec(mean(X, Weights(w), dims=2))
            @test x[DE.gamma_index(d)] == 0.3

            DE.init_id!(x; d=d, init_gamma=0.0)
            @test DE.compute_J(x, d, 0.0) ≈ Matrix(1.0I, d, d)
        end
    end

    @testset "natural-sequence initialization" begin
        d = 5
        data = synthetic_data(d)
        nat_var = [7.0, 2.0, 0.5, 0.1, 0.07]
        γ0 = DE.estimate_gamma(data)
        for gp in (:exp, :logistic)
            x = randn(DE.npars_gamma(d))
            DE.init_natural!(x, nat_var; d=d, init_gamma=DE.gamma_to_x(γ0, gp))
            @test DE.compute_J(x, d, 0.0) ≈ Diagonal(1 ./ nat_var)
            @test all(DE.compute_theta(x, d) .== 0.0)
            @test DE.get_gamma(x, d; param=gp) ≈ γ0
        end
        # through learn_gamma_optim's initialization path (0 iterations)
        res, info = DE.learn_gamma_optim(data; initialize=:natural, nat_var=nat_var, lambda=1e-4,
            prior_J=0.01, prior_theta=0.01, prior_gamma=1e-3, gamma_param=:exp, iterations=0)
        @test DE.compute_J(info.x_init, d, 0.0) ≈ Diagonal(1 ./ nat_var)
        @test DE.get_gamma(info.x_init, d; param=:exp) ≈ γ0
        @test info.gamma_init ≈ γ0
    end

    @testset "sufficient statistics: same value and gradient as the samples" begin
        rng = MersenneTwister(11)
        for d in (1, 3, 7), M in (50, 400)
            x0 = 0.3 .* randn(rng, d)
            X = x0 .+ 0.05 .* randn(rng, d, M)
            counts = rand(rng, M, 3)
            counts[rand(rng, M, 3) .< 0.5] .= 0.0        # rounds share X, most weights are 0
            data = DE.collect_data(x0, X, counts, [1, 2, 3])

            # the statistics match their definition (taken about x0)
            for t in 1:3
                w = data.round[t].w
                Y = data.round[t].x .- x0
                @test data.stats[t].wsum ≈ sum(w)
                @test data.stats[t].m ≈ Y * w
                @test data.stats[t].C ≈ (Y .* w') * Y'
            end

            # ou_data_term (statistics) == ou_data_term_dense (samples, one Cholesky per round)
            x = randn(rng, DE.npars_gamma(d))
            x[DE.gamma_index(d)] = log(1e-3)
            args = (1e-4, 1e-12)
            f(p) = DE.ou_data_term(DE.compute_J(p, d, 1e-9), DE.compute_theta(p, d),
                DE.get_gamma(p, d; param=:exp), data, args...)
            f_dense(p) = DE.ou_data_term_dense(DE.compute_J(p, d, 1e-9), DE.compute_theta(p, d),
                DE.get_gamma(p, d; param=:exp), data, args...)
            @test f(x) ≈ f_dense(x) rtol = 1e-9
            @test DE.Zygote.gradient(f, x)[1] ≈ DE.Zygote.gradient(f_dense, x)[1] rtol = 1e-7 atol = 1e-9
        end
    end

    @testset "ou_data_term gradient: degenerate and near-degenerate spectra of J" begin
        # the fits at large d reach J with eigenvalues collapsed onto the ϵ_J floor: the
        # gradient (Loewner adjoint) must stay exact there, and for J = I
        rng = MersenneTwister(21)
        for d in (1, 4, 9)
            data = synthetic_data(d; M=150, times=[1, 3, 15], seed=d)
            Q = Matrix(qr(randn(rng, d, d)).Q)
            spectra = Dict(
                :generic => sort(exp.(2 .* randn(rng, d))),
                :identity => ones(d),
                :collapsed => sort([fill(1e-9, min(2, d)) .+ [0.0, 3e-8][1:min(2, d)]; exp.(randn(rng, d - min(2, d)))]),
                :clustered => sort([fill(0.7, min(3, d)) .+ 1e-7 .* (0:min(3, d)-1); exp.(randn(rng, d - min(3, d)))]),
            )
            for (name, ω) in spectra
                x = zeros(DE.npars_gamma(d))
                DE.set_J_parameters!(x, Q * Diagonal(ω) * Q', d)
                x[DE.Hindex(1, d):DE.Hindex(d, d)] .= data.x0 .+ 0.5 .* randn(rng, d)
                x[DE.gamma_index(d)] = log(2e-2)
                for (λ, ϵ_J) in ((1e-4, 0.0), (0.3, 1e-9))
                    J_of(p) = DE.compute_J(p, d, ϵ_J)
                    f(p) = DE.ou_data_term(J_of(p), DE.compute_theta(p, d), DE.get_gamma(p, d; param=:exp), data, λ, 1e-12)
                    f_dense(p) = DE.ou_data_term_dense(J_of(p), DE.compute_theta(p, d), DE.get_gamma(p, d; param=:exp), data, λ, 1e-12)
                    g = DE.Zygote.gradient(f, x)[1]
                    @test all(isfinite, g)
                    @test f(x) ≈ f_dense(x) rtol = 1e-9
                    @test g ≈ DE.Zygote.gradient(f_dense, x)[1] rtol = 1e-6 atol = 1e-8
                    @test g ≈ fd_gradient(f, x; h=1e-6) rtol = 1e-4 atol = 1e-6
                    # fixed-γ objective (γ is a constant, not a parameter)
                    f1(p) = DE.ou_data_term(J_of(p), DE.compute_theta(p, d), 1.0, data, λ, 1e-12)
                    f1_dense(p) = DE.ou_data_term_dense(J_of(p), DE.compute_theta(p, d), 1.0, data, λ, 1e-12)
                    @test DE.Zygote.gradient(f1, x)[1] ≈ DE.Zygote.gradient(f1_dense, x)[1] rtol = 1e-6 atol = 1e-8
                end
            end
        end
    end

    @testset "subdata keeps the statistics consistent" begin
        data = synthetic_data(6; M=120)
        sub = DE.subdata(data, 3)
        @test sub.d == 3
        for t in eachindex(sub.round)
            @test sub.stats[t].m ≈ data.stats[t].m[1:3]
            @test sub.stats[t].C ≈ data.stats[t].C[1:3, 1:3]
        end
    end

    @testset "PCA cache: same data and same PCA as recomputing" begin
        rng = MersenneTwister(5)
        aa = collect("ACDEFGHIKLMNPQRSTVWY")
        L, d_max = 8, 5
        seqs(n) = [String(rand(rng, aa, L)) for _ in 1:n]
        mktempdir() do dir
            write_fasta(path, ss) = open(path, "w") do io
                for (i, x) in enumerate(ss); println(io, ">s$i"); println(io, x); end
            end
            file_nat = joinpath(dir, "nat.fasta"); write_fasta(file_nat, seqs(120))
            file_wt = joinpath(dir, "wt.fasta");  write_fasta(file_wt, seqs(1))
            rounds = [joinpath(dir, "r1.fasta"), joinpath(dir, "r2.fasta")]
            write_fasta(rounds[1], seqs(40)); write_fasta(rounds[2], seqs(40))
            times = [1, 2]
            cache = joinpath(dir, "pca_cache.jld2")

            DE.build_pca_cache(cache, file_nat, file_wt, rounds; d_max=d_max)
            @test isfile(cache)

            for d in (2, 3, d_max)
                ref, pca_ref = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=d)
                got, pca_got = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=d, cache=cache)
                @test got.d == d && got.M == ref.M && got.x0 ≈ ref.x0
                @test all(got.round[t].x ≈ ref.round[t].x for t in eachindex(times))
                @test all(got.round[t].w == ref.round[t].w for t in eachindex(times))
                @test all(got.stats[t].C ≈ ref.stats[t].C for t in eachindex(times))
                # the rebuilt PCA is the d-component one, not the d_max one
                @test size(DE.projection(pca_got)) == size(DE.projection(pca_ref))
                @test DE.projection(pca_got) ≈ DE.projection(pca_ref)
                @test DE.principalvars(pca_got) ≈ DE.principalvars(pca_ref)
                @test pca_got.tvar ≈ pca_ref.tvar
                @test pca_got.tprinvar ≈ pca_ref.tprinvar          # ratio_tvar of the saved model
                @test DE.natural_variances(pca_got, d) ≈ DE.natural_variances(pca_ref, d)
            end

            # a cache that is too small, or built from other files, is ignored
            _, pca_big = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=d_max + 1, cache=cache)
            @test size(DE.projection(pca_big), 2) == d_max + 1
            write_fasta(rounds[2], seqs(40))        # same name, different content
            ref2, _ = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=2)
            got2, _ = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=2, cache=cache)
            @test got2.round[2].x ≈ ref2.round[2].x
            # a missing cache is not an error
            rm(cache)
            got3, _ = DE.process_data(file_nat, file_wt, rounds, times; whiten=false, d=2, cache=cache)
            @test got3.round[1].x ≈ ref2.round[1].x
        end
    end

    @testset "gamma parametrization and settings fallbacks" begin
        d = 2
        x = zeros(DE.npars_gamma(d))
        x[DE.gamma_index(d)] = log(7e-4)
        @test DE.get_gamma(x, d; param=:exp) ≈ 7e-4
        x[DE.gamma_index(d)] = DE.gamma_to_x(0.2, :logistic)
        @test DE.get_gamma(x, d; param=:logistic) ≈ 0.2
        old = (d=d, lambda=0.01, initialize=5)
        new = (d=d, lambda=0.01, initialize=:natural, lambda_eff=3e-5, gamma_param=:exp, n_train_rounds=5)
        @test DE.gamma_param(old) == :logistic
        @test DE.gamma_param(new) == :exp
        @test DE.lambda_eff(old) == 0.01
        @test DE.lambda_eff(new) == 3e-5
        @test DE.n_train_rounds(old) == 5
        @test DE.n_train_rounds(new) == 5
        @test DE.restart_factors(1) == [1.0]
        @test DE.restart_factors(3) ≈ [0.1, 1.0, 10.0]
    end

    @testset "gamma prior is (log γ)^2 under both parametrizations" begin
        d = 2
        γ = 7e-4
        for gp in (:exp, :logistic)
            x = zeros(DE.npars_gamma(d))
            x[DE.gamma_index(d)] = DE.gamma_to_x(γ, gp)
            @test DE.gamma_prior_term(x, d, 1e-3, gp) ≈ 1e-3 * log(γ)^2
        end
    end

    @testset "objective gradient vs finite differences (d=3, γ = exp(x))" begin
        d = 3
        data = synthetic_data(d)
        nat_var = [0.5, 0.2, 0.1]
        rng = MersenneTwister(3)
        x = zeros(DE.npars_gamma(d))
        DE.init_natural!(x, nat_var; d=d, init_gamma=log(DE.estimate_gamma(data)))
        x[1:DE.npars(d)] .+= 0.1 .* randn(rng, DE.npars(d))   # move away from the symmetric point
        args = (data, 1e-4, 0.01, 0.01, 1e-3, 1e-9, 1e-12)
        f(z) = DE.log_likelihood_gamma(z, args...; gamma_param=:exp)
        g = zeros(length(x))
        ll = DE.optim_wrapper_gamma(x, g, args...; gamma_param=:exp)
        @test ll ≈ f(x)
        g_fd = fd_gradient(f, x)
        @test g ≈ g_fd rtol = 1e-5 atol = 1e-7
    end

    @testset "checkpoint / resume of learn_gamma_optim" begin
        d = 3
        data = synthetic_data(d)
        nat_var = [0.5, 0.2, 0.1]
        kw = (initialize=:natural, nat_var=nat_var, lambda=1e-4, prior_J=0.01, prior_theta=0.01,
            prior_gamma=1e-3, gamma_param=:exp, g_abstol=1e-8)
        mktempdir() do dir
            ck = joinpath(dir, "model.checkpoint.jld2")

            # reference: one uninterrupted fit
            ref, _ = DE.learn_gamma_optim(data; kw..., iterations=1000)

            # "killed" after 3 iterations: the checkpoint holds the iterate of the running restart
            part, info_p = DE.learn_gamma_optim(data; kw..., iterations=3)
            key = (kind=:gamma, d=d, lambda=1e-4, prior_J=0.01, prior_theta=0.01, prior_gamma=1e-3,
                epsilon_J=0.0, epsilon_sigma=0.0, gamma_param=:exp, n_restarts=1)
            DE.save_checkpoint(ck; key=key, x_init=info_p.x_init, done_r=NamedTuple[], done_x=Vector{Float64}[],
                current_x=copy(part.minimizer), current_iter=3)
            res, info = DE.learn_gamma_optim(data; kw..., iterations=1000, checkpoint=ck)
            @test info.resumed_at == (restart=1, iteration=3)
            @test info.restarts[1].iterations == 3 + DE.Optim.iterations(res)
            @test DE.Optim.minimum(res) ≈ DE.Optim.minimum(ref) rtol = 1e-6
            @test DE.Optim.converged(res)

            # the checkpoint now records the completed restart: a rerun skips it
            c = DE.JLD2.load(ck)
            @test isnothing(c["current_x"]) && length(c["done_r"]) == 1
            res2, info2 = DE.learn_gamma_optim(data; kw..., iterations=1000, checkpoint=ck)
            @test isnothing(info2.resumed_at)
            @test DE.Optim.minimum(res2) <= DE.Optim.minimum(res) + 1e-10
            @test DE.Optim.iterations(res2) < 20

            # a checkpoint of a different fit (other prior) is ignored
            res3, info3 = DE.learn_gamma_optim(data; kw..., prior_J=0.02, iterations=1000, checkpoint=ck)
            @test isnothing(info3.resumed_at)
            @test info3.restarts[1].iterations == DE.Optim.iterations(res3)
            rm(ck)

            # periodic saving during the fit, with restarts
            _, info4 = DE.learn_gamma_optim(data; kw..., n_restarts=2, iterations=50, checkpoint=ck,
                checkpoint_every=0.0)
            c = DE.JLD2.load(ck)
            @test length(c["done_r"]) == 2 && c["done_r"] == info4.restarts

            # mark_training_done writes .done and removes the checkpoint
            DE.mark_training_done(joinpath(dir, "model"))
            @test isfile(joinpath(dir, "model.done")) && !isfile(ck)
        end
    end
    @testset "transition probability: GEMM kernel vs per-parent loop" begin
        # the former loop of transition_probability, kept here as the reference
        function ref_max_logdensity(C, Λ, θ, Xp, wp, Xc; prior=false)
            d = size(Xc, 1)
            c0 = -0.5 * (logdet(C) + d * log(2π))
            best = fill(-Inf, size(Xc, 2))
            for p in axes(Xp, 2)
                wp[p] == 0.0 && continue
                μ = θ .+ Λ * (Xp[:, p] .- θ)
                xμ = Xc .- μ
                lp = c0 .- 0.5 .* vec(sum(xμ .* (C \ xμ), dims=1))
                prior && (lp .+= log(wp[p]))
                best .= max.(best, lp)
            end
            return best
        end

        rng = MersenneTwister(11)
        for d in (3, 40)
            B = randn(rng, d, d) ./ sqrt(d)
            Σ = Symmetric(B * B' + 0.05I)
            C = cholesky(Σ)
            Λ = exp(-0.3 .* Matrix(Symmetric(B' * B + 0.1I)))
            off = 50.0 .* ones(d)                 # far from the origin: tests the shift
            θ = off .+ randn(rng, d)
            Xp = off .+ 0.5 .* randn(rng, d, 301)
            wp = rand(rng, 301); wp[1:7:end] .= 0.0   # some parents absent
            Xc = off .+ 0.5 .* randn(rng, d, 57)
            for prior in (false, true), bs in (16, 2048)
                got = DE.max_transition_logdensity(C, Λ, θ, Xp, wp, Xc; prior=prior, blocksize=bs)
                ref = ref_max_logdensity(C, Λ, θ, Xp, wp, Xc; prior=prior)
                @test maximum(abs, got .- ref) < 1e-8 * max(1.0, maximum(abs, ref))
            end
        end

        # end to end, through transition_probability on a synthetic model
        d = 6
        data = synthetic_data(d; M=150, times=[1, 2, 5])
        x = vcat(0.3 .* randn(rng, DE.n_couplings(d)), data.x0 .+ 0.1 .* randn(rng, d), log(0.2))
        λ, ϵ_J, ϵ_Σ = 0.01, 1e-9, 1e-12
        J = DE.compute_J(x, d, ϵ_J); θ = DE.compute_theta(x, d)
        Λt = DE.compute_lambda(J, DE.get_gamma(x, d; param=:exp), 3)
        S = (1 - λ) .* DE.compute_sigma(J, Λt, d) + λ * I
        C = cholesky(0.5 .* (S + S') + ϵ_Σ * I)
        ch = 1:40
        got = DE.transition_probability(x, data, data, ch, 2, 3, λ, ϵ_J, ϵ_Σ; gamma_param=:exp)
        ref = ref_max_logdensity(C, Λt, θ, data.round[2].x, data.round[2].w, data.round[3].x[:, ch]) ./ d
        @test maximum(abs, got .- ref) < 1e-10
    end
end
