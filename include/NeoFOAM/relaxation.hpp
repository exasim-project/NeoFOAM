// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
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
 * 2|iC| summed over the row's physical boundary faces with a negative internal coefficient iC:
 * fvMatrix::relax() adds iC to the diagonal by magnitude before the clamp. sign is the sign of
 * the diagonal summed over all ranks, so a row of the opposite sign is relaxed like the rest. The
 * rhs correction keeps the fixed point of the unrelaxed system.
 *
 * Use it after assembly and before setReference; PDE::relax() selects alpha from fvSolution.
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

} // namespace NeoFOAM
