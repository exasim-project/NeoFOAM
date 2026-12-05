// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

namespace NeoFOAM
{

/**
 * @brief Equation under-relaxation of an assembled system, as OpenFOAM's fvMatrix::relax(alpha).
 *
 * Per row, with D the assembled diagonal (boundary contributions included):
 *   D_dom     = max(|D + excess|, sumOff)
 *   D_relaxed = sign * D_dom / alpha
 *   rhs      += (D_relaxed - D) * psi
 * sumOff sums the magnitudes of the local and off-process off-diagonal coefficients. excess is
 * 2|iC| summed over the row's physical boundary faces with a negative internal coefficient iC
 * (scalar matrices only): fvMatrix::relax() adds iC to the diagonal by magnitude before the clamp.
 * sign is the sign of the diagonal summed over all ranks, so a row of the opposite sign is
 * relaxed like the rest, and both overall sign conventions keep rAU = V/D positive or negative
 * as assembled. The rhs correction keeps the fixed point of the unrelaxed system.
 *
 * Use it after assembly and before setReference; PDE::relax() selects alpha from fvSolution.
 * Runs as one kernel over the rows of the system (la::RowAccess).
 *
 * @code
 * NeoFOAM::relax(ueqn.linearSystem(), U, 0.7);
 * @endcode
 *
 * @param ls    the assembled system, relaxed in place
 * @param psi   the solved-for field; its internal vector is the previous iterate
 * @param alpha the relaxation factor: alpha <= 0 leaves ls bitwise unchanged, alpha == 1 applies
 *              only the dominance clamp
 */
template<typename MatrixValueType, typename RHSValueType>
void relax(
    NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& ls,
    const NeoN::finiteVolume::cellCentred::VolumeField<RHSValueType>& psi,
    NeoN::scalar alpha
);

/**
 * @brief Field under-relaxation, as OpenFOAM's GeometricField::relax(alpha).
 *
 * Blends the internal vector toward the previous iterate: psi = prev + alpha * (psi - prev).
 * Boundary values are left alone; call psi.correctBoundaryConditions() afterwards.
 * alpha <= 0 and alpha == 1 leave psi bitwise unchanged (prev + 1 * (psi - prev) need not
 * round-trip to psi), so the final outer iteration and an unset factor are exact no-ops.
 *
 * @code
 * NeoN::Vector<NeoN::scalar> prev(p.internalVector()); // before solving
 * // ... solve p ...
 * NeoFOAM::relax(p, prev, 0.3);
 * p.correctBoundaryConditions();
 * @endcode
 *
 * @param psi   the field, blended in place
 * @param prev  the previous iterate of psi's internal vector
 * @param alpha the relaxation factor
 */
template<typename ValueType>
void relax(
    NeoN::finiteVolume::cellCentred::VolumeField<ValueType>& psi,
    const NeoN::Vector<ValueType>& prev,
    NeoN::scalar alpha
);

} // namespace NeoFOAM
