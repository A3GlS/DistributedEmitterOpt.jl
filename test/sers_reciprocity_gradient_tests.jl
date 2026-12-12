# Finite-difference checks of the SERS objective gradient with the reciprocity field order
# (SERSObjective default, legacy_field_order=false): the pump adjoint source (factor 2, or 4 when
# the pump field is also the emission field) and the emission adjoint source (inelastic outputs).
#
# Cases: elastic, inelastic (two wavelengths) and two output polarizations; identity and a general
# complex symmetric Raman tensor; damage model off and active; volume and surface measures (the
# :tv_void measure with one and with two input/output pairs, which use different shell-density
# routines); 3D mesh DOFs and 2D foundry DOFs. Each case: central differences along random unit
# directions at several steps; the best step must agree with the adjoint to FD_TOL.
#
# These checks test consistency of the gradient with the value; the value itself is checked against
# independent references in sers_reciprocity_tests.jl. Negative controls: the previous field order's
# whole gradient, and (inelastic) its pump source alone and its emission source alone with the other
# source corrected, must each miss the corrected objective's finite differences by far more than
# FD_TOL. This shows that the checks see an old-order pump source or emission source on these
# fixtures; it is not a check of every possible error in every measure.
#
# Run with: julia --project test/sers_reciprocity_gradient_tests.jl
include(joinpath(@__DIR__, "gradient_common.jl"))
BLAS.set_num_threads(2)

const FD_STEPS = (1e-3, 1e-4, 1e-5)
# Best-step relative error, adjoint vs central difference. Observed 5e-10 to 4e-8 on most cases and 7e-7 on one
# 2D foundry two-output direction (truncation still falling at the smallest step); the previous field order's
# gradient misses by 0.2 to 0.6 (negative control below).
const FD_TOL = 1e-5
const FD_DIRECTIONS = 2

const GENERAL_TENSOR = let rng = MersenneTwister(1211)
    A = randn(rng, ComplexF64, 3, 3)
    (A + transpose(A)) / 2
end
const IDENTITY_TENSOR = Matrix{ComplexF64}(I, 3, 3)

# Active damage: E_threshold = 1 sits inside the range of |Ep|² on this mesh, so the factor varies.
const DAMAGE_ON = (use_damage=true, γ_damage=1.0, E_threshold=1.0)

"""Best-step relative error per direction: [(best_rel, rels_by_step)]."""
function fd_sweep(prob, p, grad; ndir=FD_DIRECTIONS, rng=MersenneTwister(5))
    out = Tuple{Float64,Vector{Float64}}[]
    for _ in 1:ndir
        d = randn(rng, length(p)); d ./= norm(d)
        rels = [only(central_fd_check(prob, p, grad, [d]; δ=h))[3] for h in FD_STEPS]
        push!(out, (minimum(rels), rels))
    end
    return out
end

function run_case(label; kw...)
    prob = build_test_problem(; kw...)
    p = 0.4 .+ 0.2 .* rand(MersenneTwister(31), length(prob.p))
    grad = zeros(length(p))
    g = objective_and_gradient!(grad, p, prob)
    res = fd_sweep(prob, p, grad)
    for (k, (best, rels)) in enumerate(res)
        println("SERS_FD $label dir=$k g=$g best=$best by_step=$(round.(rels; sigdigits=3))"); flush(stdout)
    end
    return g, res, prob, p
end

const CASES = [
    # label => build_test_problem keywords (3D mesh DOFs unless foundry_mode=true)
    ("3D elastic identity", (αₚ=IDENTITY_TENSOR,)),
    ("3D elastic general", (αₚ=GENERAL_TENSOR,)),
    ("3D elastic identity damage", (; αₚ=IDENTITY_TENSOR, DAMAGE_ON...)),
    ("3D elastic general damage", (; αₚ=GENERAL_TENSOR, DAMAGE_ON...)),
    ("3D inelastic identity", (αₚ=IDENTITY_TENSOR, λ_pump=532.0, λ_emission=600.0)),
    ("3D inelastic general", (αₚ=GENERAL_TENSOR, λ_pump=532.0, λ_emission=600.0)),
    ("3D inelastic identity damage", (; αₚ=IDENTITY_TENSOR, λ_pump=532.0, λ_emission=600.0, DAMAGE_ON...)),
    ("3D inelastic general damage", (; αₚ=GENERAL_TENSOR, λ_pump=532.0, λ_emission=600.0, DAMAGE_ON...)),
    ("3D two outputs identity", (αₚ=IDENTITY_TENSOR, complex_config=true)),
    ("3D two outputs general damage", (; αₚ=GENERAL_TENSOR, complex_config=true, DAMAGE_ON...)),
    ("3D surface band inelastic general", (αₚ=GENERAL_TENSOR, λ_pump=532.0, λ_emission=600.0,
                                           flag_volume=false, flag_surface=true)),
    ("3D surface tv_void inelastic general", (αₚ=GENERAL_TENSOR, λ_pump=532.0, λ_emission=600.0,
                                              flag_volume=false, flag_surface=true, surface_mode=:tv_void)),
    ("2D foundry inelastic general damage", (; αₚ=GENERAL_TENSOR, λ_pump=532.0, λ_emission=600.0,
                                             foundry_mode=true, DAMAGE_ON...)),
    ("2D foundry two outputs identity", (αₚ=IDENTITY_TENSOR, complex_config=true, foundry_mode=true)),
    # Two input/output pairs: the :tv_void density goes through shell_explicit_terms, one pair through
    # shell_explicit_density.
    ("3D surface tv_void two outputs general", (αₚ=GENERAL_TENSOR, complex_config=true,
                                                flag_volume=false, flag_surface=true, surface_mode=:tv_void)),
]

const DEO = DistributedEmitterOpt

"""
    mixed_order_gradient(prob, p, old_keys) -> Vector

The 3D gradient as compute_gradient_3d_opt! forms it, except that the adjoint sources of the
fields in `old_keys` come from the previous field order (`legacy_field_order=true`); all other
sources, the value and the explicit terms use the corrected order. Volume objectives only.
"""
function mixed_order_gradient(prob, p, old_keys)
    (; pde, objective, sim, pool, control) = prob
    sim0 = default_sim(sim)
    old = SERSObjective(αₚ=objective.αₚ, volume=objective.volume, surface=objective.surface,
                        legacy_field_order=true)
    (; pf, pt) = DEO.physical_density(p, prob)
    fields = solve_forward!(pde, pt, sim, pool)
    sources = compute_adjoint_sources(objective, pde, fields, pt, sim)
    sources_old = compute_adjoint_sources(old, pde, fields, pt, sim)
    for k in old_keys
        sources[k] = sources_old[k]
    end
    adjoints = solve_adjoint!(pde, sources, sim, pool)
    ∂g_∂pf = pde_sensitivity(pde, fields, adjoints, pf, pt, sim, control; space=sim0.Pf)
    ∂g_∂pf .+= explicit_sensitivity(objective, pde, fields, pf, pt, sim, control; space=sim0.Pf)
    return copy(DEO.filter_helmholtz_adjoint!(∂g_∂pf, default_pool(pool).filter_cache, sim0, control))
end

"""
    isolated_source_controls() -> (; rel_reassembled, pump_only, emission_only)

Inelastic identity-tensor problem (3D, volume). `rel_reassembled`: the reassembled gradient with
no old-order source against objective_and_gradient! (checks mixed_order_gradient itself).
`pump_only` / `emission_only`: fd_sweep results with only that source in the previous order.
"""
function isolated_source_controls()
    prob = build_test_problem(; foundry_mode=false, αₚ=IDENTITY_TENSOR, λ_pump=532.0, λ_emission=600.0)
    p = 0.4 .+ 0.2 .* rand(MersenneTwister(31), length(prob.p))
    grad = zeros(length(p))
    objective_and_gradient!(grad, p, prob)
    rel_reassembled = norm(mixed_order_gradient(prob, p, DEO.CacheKey[]) - grad) / norm(grad)
    key_pump = cache_key(prob.pde.inputs[1])
    key_emission = cache_key(effective_outputs(prob.pde)[1])
    @assert key_pump != key_emission
    pump_only = fd_sweep(prob, p, mixed_order_gradient(prob, p, [key_pump]))
    emission_only = fd_sweep(prob, p, mixed_order_gradient(prob, p, [key_emission]))
    return (; rel_reassembled, pump_only, emission_only)
end

@testset "SERS reciprocity gradients" begin
    for (label, kw) in CASES
        @testset "$label" begin
            g, res, _, _ = run_case(label; kw...)
            @test isfinite(g) && g > 0
            for (best, _) in res
                @test best < FD_TOL
            end
        end
    end

    # Negative control: the pre-correction gradient against the corrected objective's differences.
    # It must miss by far more than FD_TOL, or the checks above could not see a wrong field order.
    # This replaces the whole gradient; the isolated controls below replace one source at a time.
    @testset "negative control: $label" for (label, kw) in (
            ("3D elastic identity", (αₚ=IDENTITY_TENSOR,)),
            ("3D inelastic identity", (αₚ=IDENTITY_TENSOR, λ_pump=532.0, λ_emission=600.0)))
        prob = build_test_problem(; foundry_mode=false, kw...)
        # Same mesh, fields and solver; only the objective's field order differs.
        prob_old = OptimizationProblem(prob.pde, SERSObjective(αₚ=kw.αₚ, legacy_field_order=true), prob.sim,
                                       UmfpackSolver(); foundry_mode=false, control=prob.control)
        p = 0.4 .+ 0.2 .* rand(MersenneTwister(31), length(prob.p))
        grad_old = zeros(length(p))
        objective_and_gradient!(grad_old, p, prob_old)
        res = fd_sweep(prob, p, grad_old)
        for (k, (best, rels)) in enumerate(res)
            println("SERS_FD_NEGATIVE $label dir=$k best=$best by_step=$(round.(rels; sigdigits=3))"); flush(stdout)
            @test best > 100 * FD_TOL
        end
    end

    # Isolated controls (inelastic): only the pump source, or only the emission source, in the
    # previous order. Each alone must be visible to the finite-difference check.
    @testset "negative control: one source in the previous order" begin
        c = isolated_source_controls()
        println("SERS_FD_ISOLATED reassembled_vs_full rel=$(c.rel_reassembled)"); flush(stdout)
        @test c.rel_reassembled < 1e-10
        for (label, res) in (("pump source only", c.pump_only), ("emission source only", c.emission_only))
            for (k, (best, rels)) in enumerate(res)
                println("SERS_FD_ISOLATED $label dir=$k best=$best by_step=$(round.(rels; sigdigits=3))"); flush(stdout)
                @test best > 100 * FD_TOL
            end
        end
    end
end
