"""
Anisotropic diffusion for the OU model.

The model as fitted assumes the mutational noise is isotropic: `compute_sigma` returns
`J^{-1}(I - exp(-2γtJ))`, which solves the Lyapunov equation for the diffusion matrix
`D = 2γI`. Only two shapes are reachable that way, and the data sits in neither:

- where `γ·eig(J)·t ≪ 1` nothing has relaxed, `Σ(t) ≈ D·t`, and the predicted cloud is
  a sphere, carrying no information about J;
- where `γ·eig(J)·t ≫ 1` everything has relaxed, `Σ(t) → D/(2γ·eig(J))`, and the
  predicted cloud is frozen at its stationary shape, no longer depending on time.

Growth and shape are therefore mutually exclusive under isotropic diffusion, while the
observed population is both anisotropic and still spreading. With a general symmetric
positive semi-definite `D` the covariance is

    Σ(t) = ∫₀^t exp(-γJs) D exp(-γJs) ds

which, in the eigenbasis of `J = U·diag(ev)·U'`, is elementwise (`diffusion_kernel`):

    Σ̃(t)_ab = D̃_ab · (1 - exp(-γ(ev_a + ev_b)·t)) / (γ(ev_a + ev_b)),   D̃ = U'DU

`Σ` is *linear* in `D`, so fitting `D` to observed covariances is an elementwise least
squares problem with a closed-form solution (`fit_diffusion`): no optimizer, no
gradients, and nothing to retrain. Fitting it with `J` and `γ` held at the values the
existing fit produced also keeps `D` from absorbing J's role, which is the failure mode a
joint fit would risk — in the unrelaxed regime `Σ ≈ D·t` leaves J constrained only
through the mean, so a free `D` could drive J toward zero.

`isotropic_diffusion(γ, d)` reproduces `compute_sigma` exactly and is the control the
drivers check themselves against.
"""

"""
    diffusion_kernel(ev, γ, t)

The elementwise factor `(1 - exp(-γ(ev_a + ev_b)·t)) / (γ(ev_a + ev_b))` relating the
diffusion matrix to the covariance at time `t`, both expressed in the eigenbasis of `J`.
`ev` holds the eigenvalues of `J`. The limit `(1 - exp(-x·t))/x → t` is used where
`γ(ev_a + ev_b)` underflows, which happens for the near-null directions of `J`.
"""
function diffusion_kernel(ev::Vector{Float64}, γ::Float64, t::Real)

    d = length(ev)
    K = Matrix{Float64}(undef, d, d)
    for b in 1:d, a in 1:d
        x = γ * (ev[a] + ev[b])
        # x·t ≲ 1e-8: the series (1 - e^{-xt})/x = t(1 - xt/2 + …) is flat to machine
        # precision, and the ratio as written would be 0/0
        K[a, b] = abs(x * t) < 1e-8 ? float(t) : (1.0 - exp(-x * t)) / x
    end
    return K
end


"""
    ou_covariance(U, ev, γ, D, t)

`Σ(t) = ∫₀^t exp(-γJs)·D·exp(-γJs) ds` for the OU process with drift `γJ` and diffusion
matrix `D`, where `J = U·diag(ev)·U'`. `D` is given in the original basis. The result is
symmetrised but not regularised: callers add the model's `(1-λ)·Σ + (λ+ϵ)I` themselves,
so that the comparison against `compute_parameters` is exact.
"""
function ou_covariance(U::Matrix{Float64}, ev::Vector{Float64}, γ::Float64,
    D::AbstractMatrix, t::Real)

    Σ = U * ((U' * Matrix(D) * U) .* diffusion_kernel(ev, γ, t)) * U'
    return 0.5 * (Σ + Σ')
end


"""
    isotropic_diffusion(γ, d)

The diffusion matrix implied by the current model, `D = 2γI`. With it,
`ou_covariance(U, ev, γ, D, t)` equals `compute_sigma(J, exp(-γtJ), d)` to rounding, so
it is the control any driver should check before trusting a fitted `D`.
"""
isotropic_diffusion(γ::Float64, d::Int) = Matrix(2.0 * γ * I(d))


"""
    project_psd(M)

Nearest positive semi-definite matrix to the symmetric part of `M`, by clipping negative
eigenvalues to zero. The least-squares solution of `fit_diffusion` is elementwise and so
carries no positivity constraint; without this a fitted `D` can give a covariance that
`cholesky` rejects.
"""
function project_psd(M::AbstractMatrix)

    F = eigen(Symmetric(Matrix(M)))
    return F.vectors * Diagonal(max.(F.values, 0.0)) * F.vectors'
end


"""
    fit_diffusion(U, ev, γ, covs, times; weights=ones(length(times)))

Diffusion matrix `D` minimising `Σ_k w_k ‖Σ_D(t_k) - covs[k]‖²` over the observed
covariances `covs` at `times`, with `J = U·diag(ev)·U'` and `γ` held fixed.

Because `Σ_D(t)` is linear in `D` and diagonal in its action on each entry of `D̃ = U'DU`,
the normal equations decouple entry by entry and the solution is closed-form:

    D̃_ab = Σ_k w_k·K_ab(t_k)·S̃_ab(t_k) / Σ_k w_k·K_ab(t_k)²,   S̃(t) = U'·covs·U

The result is projected onto the positive semi-definite cone (`project_psd`). Pass only
the rounds the model was trained on: `covs` from a held-out round would leak it into the
prediction being tested.
"""
function fit_diffusion(U::Matrix{Float64}, ev::Vector{Float64}, γ::Float64,
    covs::Vector{<:AbstractMatrix}, times::Vector; weights=ones(length(times)))

    length(covs) == length(times) || error("fit_diffusion: $(length(covs)) covariances for $(length(times)) times")
    Ks = [diffusion_kernel(ev, γ, t) for t in times]
    num = sum(weights[k] * (Ks[k] .* (U' * Matrix(covs[k]) * U)) for k in eachindex(times))
    den = sum(weights[k] * Ks[k].^2 for k in eachindex(times))
    # den > 0 wherever any kernel is non-zero; the guard covers a null direction of J
    # paired with t = 0, which no caller should pass but which would otherwise give NaN
    D̃ = num ./ max.(den, eps())
    return project_psd(U * D̃ * U')
end


"""
    fit_diffusion_scale(U, ev, γ, D0, covs, times; weights=ones(length(times)))

The scalar `c` minimising `Σ_k w_k ‖Σ_{c·D0}(t_k) - covs[k]‖²`, for a diffusion matrix
`D0` whose *shape* is fixed in advance — the mutational diffusion of
`mutational_diffusion`, say. Only the scale is free, so this adds one parameter rather
than `d(d+1)/2`.

Note that the overall scale of `Σ` cancels out of any ranking of sequences by
log-density: `c` changes the likelihood, and so what a joint fit would make of `γ` and
`J`, but on its own it leaves AUC-style comparisons untouched.
"""
function fit_diffusion_scale(U::Matrix{Float64}, ev::Vector{Float64}, γ::Float64,
    D0::AbstractMatrix, covs::Vector{<:AbstractMatrix}, times::Vector;
    weights=ones(length(times)))

    D̃0 = U' * Matrix(D0) * U
    num = 0.0
    den = 0.0
    for k in eachindex(times)
        A = D̃0 .* diffusion_kernel(ev, γ, times[k])
        num += weights[k] * sum(A .* (U' * Matrix(covs[k]) * U))
        den += weights[k] * sum(abs2, A)
    end
    return den > 0 ? num / den : 0.0
end


"""
    mutational_diffusion(fmut_row, proj, signs, d)

The diffusion matrix of a site-independent mutation model, projected into PCA space.

`fmut_row` is one row of `compute_site_mut_stats`: the fraction of sequences mutated at
each site. A site mutated with probability `p`, the replacement drawn uniformly over the
19 residues other than the wild type, has one-hot mean `m` and covariance
`diag(m) - m·m'`; sites are independent, so the sequence-space diffusion is block
diagonal and `D = P'·D_seq·P` needs only one 21×21 block at a time.

The result is a *full* `d×d` matrix: diagonal in sequence space does not survive the
projection, and on these data 42% (d=100) to 65% (d=600) of its mass lies off the
diagonal, so truncating it to a diagonal would discard most of its structure.

`signs` is the `pca_signs` of the analysis file, applied so that the result sits in the
same orientation as the saved means and covariances.
"""
function mutational_diffusion(fmut_row::AbstractVector, proj::AbstractMatrix,
    signs::AbstractVector, d::Int)

    L = length(fmut_row)
    size(proj, 1) == 21 * L || error("mutational_diffusion: projection has $(size(proj,1)) rows, expected $(21*L)")
    D = zeros(d, d)
    m = Vector{Float64}(undef, 21)
    for s in 1:L
        fill!(m, fmut_row[s] / 19.0)
        m[1] = 0.0                      # the wild-type residue is not a replacement
        Ps = @view proj[(s-1)*21+1 : s*21, 1:d]
        D .+= Ps' * (Diagonal(m) - m * m') * Ps
    end
    sg = @view signs[1:d]
    return Symmetric((sg .* D) .* sg')
end
