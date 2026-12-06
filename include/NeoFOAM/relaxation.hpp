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
 * @brief The previous iterate of a field: its internal and boundary values.
 *
 * What OpenFOAM's storePrevIter() keeps for GeometricField::relax(alpha). Take it with
 * fieldRelaxationSnapshot() before the field is solved for; both vectors live on the field's
 * executor.
 */
template<typename ValueType>
struct FieldRelaxationSnapshot
{
    NeoN::Vector<ValueType> internal;
    NeoN::Vector<ValueType> boundary;
};

/**
 * @brief Copy psi's internal and boundary values, on its executor, as the previous iterate.
 *
 * @code
 * auto prev = NeoFOAM::fieldRelaxationSnapshot(p); // before solving
 * @endcode
 */
template<typename ValueType>
FieldRelaxationSnapshot<ValueType>
fieldRelaxationSnapshot(const NeoN::finiteVolume::cellCentred::VolumeField<ValueType>& psi);

/**
 * @brief Field under-relaxation, as OpenFOAM's GeometricField::relax(alpha).
 *
 * Blends the internal and the boundary values toward the previous iterate:
 * psi = prev + alpha * (psi - prev). The boundary values are blended, not re-evaluated, as
 * OpenFOAM's operator== does, so do not call psi.correctBoundaryConditions() afterwards.
 * alpha == 0 restores the previous iterate; alpha == 1 leaves psi bitwise unchanged
 * (prev + 1 * (psi - prev) need not round-trip to psi), so an unset factor is an exact no-op.
 * alpha < 0 throws: OpenFOAM reads no negative factor, so one is an error of the caller.
 *
 * @code
 * auto prev = NeoFOAM::fieldRelaxationSnapshot(p); // before solving
 * // ... solve p, p.correctBoundaryConditions() ...
 * NeoFOAM::relax(p, prev, 0.3);
 * @endcode
 *
 * @param psi   the field, blended in place
 * @param prev  the previous iterate of psi
 * @param alpha the relaxation factor, 0 <= alpha <= 1
 */
template<typename ValueType>
void relax(
    NeoN::finiteVolume::cellCentred::VolumeField<ValueType>& psi,
    const FieldRelaxationSnapshot<ValueType>& prev,
    NeoN::scalar alpha
);

} // namespace NeoFOAM
