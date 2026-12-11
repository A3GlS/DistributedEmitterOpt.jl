# Field order of the SERS trace formula (src/Physics/SERS.jl) against reciprocity.
#
# Optical reciprocity (e.g. E. C. Le Ru and P. G. Etchegoin, arXiv:physics/0509154): a molecule
# with induced dipole p = α Ep radiates into a collection channel the amplitude E ⋅ p (no complex
# conjugate), where E is the ordinary forward field of a plane wave incident from that channel.
# The reciprocal field v = M⁻ᴴ o of the complex-symmetric Maxwell operator (collection functional
# oᴴx, matching incident excitation b = conj(o)) is conj(E); it is this channel field, not the
# optimization adjoint of the objective.
# The orientation average of |E ⋅ (R α Rᵀ) Ep|² over rotations R is
#
#     (α_par² - 2α_perp²) |E⋅Ep|² + α_perp² |E|²|Ep|² + α_perp² |conj(E)⋅Ep|²,
#     α_par² = (|tr α|² + 2 tr(α αᴴ))/15,  α_perp² = (3 tr(α αᴴ) - |tr α|²)/30   (α symmetric).
#
# For an isotropic molecule in the elastic case (E = Ep) this is |E⋅E|², not |E|⁴; the two differ
# wherever the local field is not linearly polarized. These tests compare the package's integrand
# and objective with expressions derived from the statement above (an exact rotation average and
# independent integrals of the solved fields), not with the package's own formula.
#
# Run with: julia --project test/sers_reciprocity_tests.jl
include(joinpath(@__DIR__, "gradient_common.jl"))
using Gridap

const DEO = DistributedEmitterOpt

# ─── References that do not use the package ─────────────────────────────────────────────────

# Isotropic fourth-rank rotation average ⟨R_ia R_jb R_kc R_ld⟩ over SO(3).
function rotation_average4(i, j, k, l, a, b, c, d)
    δ(x, y) = x == y ? 1.0 : 0.0
    lab = (δ(i, j) * δ(k, l), δ(i, k) * δ(j, l), δ(i, l) * δ(j, k))
    mol = (δ(a, b) * δ(c, d), δ(a, c) * δ(b, d), δ(a, d) * δ(b, c))
    M = (4.0, -1.0, -1.0, -1.0, 4.0, -1.0, -1.0, -1.0, 4.0)
    return sum(lab[m] * M[3(m-1)+n] * mol[n] for m in 1:3, n in 1:3) / 30
end

# ⟨|E ⋅ (R α Rᵀ) Ep|²⟩: E ⋅ (R α Rᵀ) Ep = Σ E_i R_ia α_ab R_jb Ep_j (the reciprocity amplitude).
function orientation_average(E, Ep, α)
    s = 0.0 + 0.0im
    for i in 1:3, j in 1:3, k in 1:3, l in 1:3
        w = E[i] * Ep[j] * conj(E[k]) * conj(Ep[l])
        w == 0 && continue
        for a in 1:3, b in 1:3, c in 1:3, d in 1:3
            s += w * α[a, b] * conj(α[c, d]) * rotation_average4(i, j, k, l, a, b, c, d)
        end
    end
    return s
end

# Monte Carlo of the same average with random rotations (checks rotation_average4 itself).
function orientation_average_mc(E, Ep, α; n=200_000, rng=MersenneTwister(7))
    s = 0.0
    for _ in 1:n
        Q, R = qr(randn(rng, 3, 3))
        Q = Matrix(Q) * Diagonal(sign.(diag(R)))
        s += abs2(transpose(E) * (Q * α * transpose(Q)) * Ep)
    end
    return s / n
end

function invariants(α)
    S1, S2 = abs2(tr(α)), real(tr(α * α'))
    return (S1 + 2S2) / 15, (3S2 - S1) / 30, S1, S2
end

# T = |E⋅Ep|², H = |conj(E)⋅Ep|², N = |E|²|Ep|²
TNH(E, Ep) = (abs2(transpose(E) * Ep), sum(abs2, E) * sum(abs2, Ep), abs2(dot(E, Ep)))

function closed_form(E, Ep, α)
    ap, aq = invariants(α)
    T, N, H = TNH(E, Ep)
    return (ap - 2aq) * T + aq * N + aq * H
end

# The pre-correction value: T and H exchanged.
function closed_form_legacy(E, Ep, α)
    ap, aq = invariants(α)
    T, N, H = TNH(E, Ep)
    return (ap - 2aq) * H + aq * N + aq * T
end

# ─── The package's integrand at one point, through Gridap CellFields ────────────────────────

const UNIT_CUBE = let model = CartesianDiscreteModel((0, 1, 0, 1, 0, 1), (1, 1, 1))
    Ω = Triangulation(model)
    (; Ω, dΩ=Measure(Ω, 2))
end

function package_integrand(E, Ep, α; legacy::Bool)
    (; Ω, dΩ) = UNIT_CUBE
    Ecf, Epcf = CellField(VectorValue(E...), Ω), CellField(VectorValue(Ep...), Ω)
    αc1, αc2 = DEO.α_cellfields(Matrix{ComplexF64}(α), Ω)
    return sum(∫(DEO.sers_integrand(Ecf, Epcf, αc1, αc2, legacy))dΩ)   # unit volume
end

const TENSORS = let rng = MersenneTwister(2026)
    A = randn(rng, ComplexF64, 3, 3)
    [("identity", Matrix{ComplexF64}(I, 3, 3)),
     ("diag(0,1,0)", ComplexF64[0 0 0; 0 1 0; 0 0 0]),
     ("diag(1,0,0)", ComplexF64[1 0 0; 0 0 0; 0 0 0]),
     ("diag(1,1,1+1e-9)", ComplexF64[1 0 0; 0 1 0; 0 0 1+1e-9]),
     ("random complex symmetric", (A + transpose(A)) / 2)]
end

# Elliptically polarized fields: neither is a real vector times a phase.
const E_FWD = ComplexF64[0.8 + 0.3im, -0.2 + 0.9im, 0.4 - 0.5im]
const E_PUMP = ComplexF64[1.0 + 0.0im, 0.0 + 0.7im, -0.3 + 0.2im]

# ─── Objective-level helpers (small Maxwell solves) ─────────────────────────────────────────

# Forward fields and projected density at design p, as the objective sees them.
function solved_fields(prob, p)
    (; pt) = DEO.physical_density(p, prob)
    return solve_forward!(prob.pde, pt, prob.sim, prob.pool), pt
end

# The same problem (mesh, fields, solver) with another objective.
with_objective(prob, obj) = OptimizationProblem(prob.pde, obj, prob.sim, UmfpackSolver();
                                                foundry_mode=prob.foundry_mode, control=prob.control)

# ∫ f over the Raman region plus ∫ f (1 - pt) over the design region (the objective's volume measure).
function volume_integral(f, pt, sim)
    return sum(∫(f)sim.dΩ_raman) + sum(∫(f - f * pt)sim.dΩ_design)
end

@testset "SERS reciprocity and field order" begin
    @testset "rotation average reference" begin
        for (name, α) in TENSORS
            ref = orientation_average(E_FWD, E_PUMP, α)
            @test abs(imag(ref)) < 1e-12 * abs(ref)
            @test isapprox(real(ref), closed_form(E_FWD, E_PUMP, α); rtol=1e-12)
        end
        α = TENSORS[end][2]
        mc = orientation_average_mc(E_FWD, E_PUMP, α)
        println("SERS_RECIPROCITY rotation average: exact=$(real(orientation_average(E_FWD, E_PUMP, α))) monte_carlo=$mc")
        @test isapprox(mc, real(orientation_average(E_FWD, E_PUMP, α)); rtol=0.02)
    end

    @testset "integrand at a point: $name" for (name, α) in TENSORS
        ref = real(orientation_average(E_FWD, E_PUMP, α))
        old = closed_form_legacy(E_FWD, E_PUMP, α)
        _, _, S1, S2 = invariants(α)
        T, _, H = TNH(E_FWD, E_PUMP)

        # Inelastic (pump and emission fields differ)
        phys = package_integrand(E_FWD, E_PUMP, α; legacy=false)
        legacy = package_integrand(E_FWD, E_PUMP, α; legacy=true)
        @test abs(imag(phys)) <= 1e-12 * abs(phys)
        @test isapprox(real(phys), ref; rtol=1e-12)
        @test isapprox(real(legacy), old; rtol=1e-12)
        @test isapprox(real(legacy) - real(phys), (S1 - S2) / 6 * (H - T); rtol=1e-9, atol=1e-12 * ref)

        # The same through the bare function: the reciprocal-field slot holds conj(E).
        ap, aq = invariants(α)
        bare = DEO.α̂ₚ²(VectorValue(conj.(E_FWD)...), VectorValue(E_FWD...),
                       VectorValue(E_PUMP...), VectorValue(E_PUMP...), ap, aq)
        @test isapprox(real(bare), ref; rtol=1e-12)

        # Elastic (E = Ep)
        phys_el = real(package_integrand(E_FWD, E_FWD, α; legacy=false))
        @test isapprox(phys_el, real(orientation_average(E_FWD, E_FWD, α)); rtol=1e-12)
        @test isapprox(real(package_integrand(E_FWD, E_FWD, α; legacy=true)),
                       closed_form_legacy(E_FWD, E_FWD, α); rtol=1e-12)

        if S1 ≈ S2
            # Real rank-one tensors: both orders agree for every field.
            @test isapprox(real(legacy), real(phys); rtol=1e-13)
        else
            # The pre-correction order is visibly wrong for these fields.
            @test abs(real(legacy) - real(phys)) > 1e-3 * abs(real(phys))
        end
    end

    @testset "isotropic elastic signal is |E⋅E|², not |E|⁴" begin
        α = Matrix{ComplexF64}(I, 3, 3)
        EE = abs2(transpose(E_FWD) * E_FWD)
        E4 = sum(abs2, E_FWD)^2
        @test E4 > 1.5 * EE                       # the field is far from linearly polarized
        @test isapprox(real(package_integrand(E_FWD, E_FWD, α; legacy=false)), EE; rtol=1e-12)
        @test isapprox(real(package_integrand(E_FWD, E_FWD, α; legacy=true)), E4; rtol=1e-12)
        # Circular polarization: the isotropic elastic signal vanishes, |E|⁴ does not.
        Ec = ComplexF64[1, 1im, 0]
        @test abs(package_integrand(Ec, Ec, α; legacy=false)) < 1e-14
        @test isapprox(real(package_integrand(Ec, Ec, α; legacy=true)), 4.0; rtol=1e-14)
    end

    @testset "SERSObjective keyword" begin
        @test SERSObjective().legacy_field_order == false
        @test SERSObjective(legacy_field_order=true).legacy_field_order == true
    end

    # Objective values against integrals of the solved fields, computed here (3D sandbox mesh).
    @testset "objective vs independent field integrals" begin
        Random.seed!(1211)
        αI = Matrix{ComplexF64}(I, 3, 3)
        for (label, kw) in (("elastic", (;)), ("inelastic", (λ_pump=532.0, λ_emission=600.0)))
            @testset "$label" begin
                prob = build_test_problem(; foundry_mode=false, αₚ=αI, kw...)
                p = 0.4 .+ 0.2 .* rand(length(prob.p))
                fields, pt = solved_fields(prob, p)
                fc_in = prob.pde.inputs[1]
                fc_out = effective_outputs(prob.pde)[1]
                sim = default_sim(prob.sim)
                @test sim_for(prob.sim, fc_in) === sim && sim_for(prob.sim, fc_out) === sim
                Ep, Ee = fields[cache_key(fc_in)], fields[cache_key(fc_out)]
                T = abs2 ∘ (Ee ⋅ Ep)
                H = abs2 ∘ (Ee' ⋅ Ep)
                ref_phys = real(volume_integral(T, pt, sim))
                ref_old = real(volume_integral(H, pt, sim))
                w = fc_in.weight * fc_out.weight
                g = DEO.compute_objective(prob.objective, prob.pde, fields, pt, prob.sim)
                g_old = DEO.compute_objective(SERSObjective(αₚ=αI, legacy_field_order=true), prob.pde, fields, pt, prob.sim)
                println("SERS_RECIPROCITY $label identity: objective=$g ∫|Ee⋅Ep|²=$(w * ref_phys) " *
                        "legacy=$g_old ∫|Eeᴴ Ep|²=$(w * ref_old) legacy/physical=$(g_old / g)")
                @test isapprox(g, w * ref_phys; rtol=1e-10)
                @test isapprox(g_old, w * ref_old; rtol=1e-10)
                @test g_old > g * (1 + 1e-6)          # the solved near field is not linearly polarized
                # The full evaluation path returns the same value.
                @test isapprox(objective_and_gradient!(Float64[], p, prob), g; rtol=1e-10)
            end
        end

        # Real rank-one tensor: both orders give the same objective (elastic, inelastic, two outputs).
        αy = ComplexF64[0 0 0; 0 1 0; 0 0 0]
        for (label, kw) in (("elastic", (;)), ("inelastic", (λ_pump=532.0, λ_emission=600.0)),
                            ("two outputs", (complex_config=true,)))
            prob = build_test_problem(; foundry_mode=false, αₚ=αy, kw...)
            prob_old = with_objective(prob, SERSObjective(αₚ=αy, legacy_field_order=true))
            p = 0.4 .+ 0.2 .* rand(length(prob.p))
            gp, go = zeros(length(p)), zeros(length(p))
            g = objective_and_gradient!(gp, p, prob)
            g_old = objective_and_gradient!(go, p, prob_old)
            println("SERS_RECIPROCITY diag(0,1,0) $label: physical=$g legacy=$g_old")
            @test isapprox(g, g_old; rtol=1e-12)
            @test isapprox(gp, go; rtol=1e-10)
        end
    end
end
