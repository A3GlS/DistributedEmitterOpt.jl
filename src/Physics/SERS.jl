"""
    SERS

SO(3)-averaged trace formula for SERS enhancement, plus an optional
molecular damage/quenching model. Used by SERSObjective.
"""

# ---------------------------------------------------------------------------
# Polarizability tensor invariants
# ---------------------------------------------------------------------------

"""
    α_invariants(αp) -> (α_par², α_perp²)

SO(3) invariants for orientational averaging of the Raman tensor.
"""
function α_invariants(αₚ::Matrix{ComplexF64})
    β = 1.0
    m = 3

    α_par² = (abs(tr(αₚ))^2 + tr(αₚ' * αₚ + conj.(αₚ) * αₚ)) * β / (m * (m * β + 2))
    α_perp² = (tr(αₚ' * αₚ) / 3 - α_par²) / 2

    return α_par², α_perp²
end

"""Build CellField constants for the alpha invariants over Ω."""
function α_cellfields(αₚ::Matrix{ComplexF64}, Ω)
    α_par², α_perp² = α_invariants(αₚ)
    CellField(α_par², Ω), CellField(α_perp², Ω)
end

# ---------------------------------------------------------------------------
# Trace formula integrand
# ---------------------------------------------------------------------------

"""
    α̂ₚ²(Ee, E′e, Ep, E′p, αc1, αc2) -> scalar

SO(3)-averaged SERS intensity integrand, written for the reciprocal (adjoint) emission
field: `Ee` is the reciprocal field `v`, `E′e = conj(v)`, `Ep` the pump field and `E′p`
the pump field again (it enters conjugated); `αc1 = α_par²`, `αc2 = α_perp²`.
With `a ⋅ b = Σ aᵢbᵢ` (no conjugate),

    α̂ₚ² = (αc1 - 2αc2) (E′e⋅Ep)(conj(E′p)⋅Ee) + αc2 (conj(E′p)⋅Ep)(E′e⋅Ee)
          + αc2 (E′e⋅conj(E′p))(Ep⋅Ee).

By optical reciprocity the reciprocal field is the complex conjugate of the ordinary
forward field `E` for a plane wave incident from the collection direction: for a reciprocal
medium (`M = Mᵀ`), a collection functional `oᴴx` and the matching incident excitation
`b = conj(o)`, `v = M⁻ᴴ o = conj(M⁻¹ b) = conj(E)`. (`v` is this channel field, not the
optimization adjoint of the objective.) So the signal is `α̂ₚ²(conj(E), E, Ep, Ep)` (see
`sers_integrand`):

    (α_par² - 2α_perp²) |E⋅Ep|² + α_perp² |E|²|Ep|² + α_perp² |conj(E)⋅Ep|².

For elastic scattering (`E = Ep`) with identity αp this reduces to `|E⋅E|²`, which equals
`|E|⁴` only where the local field is linearly polarized.
"""
function α̂ₚ²(Ee, E′e, Ep, E′p, αc1, αc2)
    return (
        αc1 * (E′e ⋅ (outer(Ep, E′p') ⋅ Ee)) +
        αc2 * (E′p' ⋅ Ep) * (E′e ⋅ Ee) -
        αc2 * (E′e ⋅ ((2 * outer(Ep, E′p') - conj(outer(E′p, Ep'))) ⋅ Ee))
    )
end

Gridap.zero(::typeof(α̂ₚ²)) = 0.0

# ---------------------------------------------------------------------------
# Signal and adjoint-source integrands for a forward-solved emission field
# ---------------------------------------------------------------------------
#
# `Ee` below is always the ordinary forward solution at the emission wavelength and `Ep`
# the pump field. The physical signal puts conj(Ee) in the reciprocal-field slot of α̂ₚ².
# `legacy_field_order = true` puts Ee itself there instead; this reproduces objective
# values and gradients computed before this correction. The two orders give the same value
# whenever |tr α|² = tr(α αᴴ), e.g. for a real rank-one tensor such as diag(0, 1, 0).
#
# The objective's adjoint sources are B_E = 2 ∂g/∂conj(E), defined by δg = Re(B_Eᴴ δE).
# The source helpers give ∂f/∂conj(field) of the integrand, with the real test function `v`
# in the slot that holds the conjugated field. Callers multiply by 2 (inelastic: one slot
# holds the conjugated field) or 4 (elastic: the pump field also fills the conjugated
# emission slot, and the two contributions are equal).

"""
    sers_integrand(Ee, Ep, αc1, αc2, legacy_field_order::Bool)

Orientation-averaged Raman signal density for the forward emission field `Ee` and pump
field `Ep`: `α̂ₚ²(conj(Ee), Ee, Ep, Ep)`, or the pre-correction `α̂ₚ²(Ee, conj(Ee), Ep, Ep)`
when `legacy_field_order` is true.
"""
sers_integrand(Ee, Ep, αc1, αc2, legacy_field_order::Bool) = legacy_field_order ?
    α̂ₚ² ∘ (Ee, Ee', Ep, Ep, αc1, αc2) :
    α̂ₚ² ∘ (Ee', Ee, Ep, Ep, αc1, αc2)

"""Pump adjoint-source integrand of `sers_integrand`: the conjugated pump slot holds the test function `v`."""
sers_pump_source(Ee, Ep, v, αc1, αc2, legacy_field_order::Bool) = legacy_field_order ?
    α̂ₚ² ∘ (Ee, Ee', Ep, v, αc1, αc2) :
    α̂ₚ² ∘ (Ee', Ee, Ep, v, αc1, αc2)

"""Emission adjoint-source integrand of `sers_integrand`: the slot that holds conj(Ee) takes the test function `v`."""
sers_emission_source(Ee, Ep, v, αc1, αc2, legacy_field_order::Bool) = legacy_field_order ?
    α̂ₚ² ∘ (Ee, v, Ep, Ep, αc1, αc2) :
    α̂ₚ² ∘ (v, Ee, Ep, Ep, αc1, αc2)

# ---------------------------------------------------------------------------
# |E|² helper
# ---------------------------------------------------------------------------

"""Squared magnitude of a VectorValue."""
sumabs2(E::VectorValue) = sum(abs.(Tuple(E)) .^ 2)
sumabs2(E::CellField) = Operation(sumabs2)(E)

# ---------------------------------------------------------------------------
# Damage / quenching model
# ---------------------------------------------------------------------------

"""
    damage_factor(E²; γ, E_th) -> Real

Molecular quenching factor: attenuates SERS signal at high field intensity.
Returns a value in (0, 1] (1 = no damage).
"""
function damage_factor(E²::Real; γ::Float64, E_th::Float64)
    if E_th == Inf || !isfinite(γ)
        return 1.0
    end
    val = 1.0 / (1.0 + exp(γ * (E² - E_th^2)))
    return (isnan(val) || isinf(val)) ? 1.0 : val
end

"""`2 ∂d/∂conj(E)` of the damage factor `d(|E|²)`: the factor 2 of the source convention
`B_E = 2 ∂g/∂conj(E)` is included, so callers add it once, without a further factor."""
function ∂damage_∂E(E::VectorValue; γ::Float64, E_th::Float64)
    if E_th == Inf || !isfinite(γ)
        return E * 0.0
    end
    E² = sumabs2(E)
    dmg = damage_factor(E²; γ, E_th)
    val = exp(γ * (E² - E_th^2)) * dmg * dmg
    total = -γ * 2 * E * val
    return (isnan(val) || isinf(val)) ? E * 0.0 : total
end
