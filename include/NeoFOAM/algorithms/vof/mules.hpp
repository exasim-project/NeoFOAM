// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The MULES limiter of interFoam's alphaEqn.H for a phase fraction in [0, 1], with rho == 1,
// Sp == Su == 0, a static mesh, an Euler time step and extremaCoeff == boundaryExtremaCoeff ==
// smoothLimiter == 0. The fluxes come from fluxes.hpp. Both functions throw on a mesh with
// processor patches.
//
// The per-cell sums use atomics: on CPU (threads) and GPU their order, and with it the round-off,
// changes from run to run, and the nonlinear limiter amplifies it.

/* @brief The (sub-)cycle's time step and fvSolution's nLimiterIter of one MULES call. */
struct MulesControls
{
    NeoN::scalar deltaT;
    int nLimiterIter = 3;
};

/* @brief MULES::explicitSolve: interFoam's explicit alpha update (MULESCorr off).
 *
 * @detail @p alpha, the current corrector's field, gives the upwind flux and the local extrema;
 * @p alphaOld, alpha at the start of the time step, is what the step advances from. It may be
 * @p alpha itself. @p alphaPhi holds the high-order flux on entry and the limited flux on exit.
 *
 * Unlike in OpenFOAM, the caller corrects the boundary values of @p alpha before and afterwards: an
 * inletOutlet patch needs the volumetric flux, which @p phi, interFoam's phiCN, need not be.
 *
 * @code
 * NeoFOAM::mulesExplicitSolve(alpha, alphaOld, phi, alphaPhi, {deltaT});
 * @endcode
 */
void mulesExplicitSolve(
    nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::VolumeField<NeoN::scalar>& alphaOld,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    nnfvcc::SurfaceField<NeoN::scalar>& alphaPhi,
    const MulesControls& controls
);

/* @brief MULES::correct: interFoam's corrector after an implicit upwind predictor (MULESCorr on).
 *
 * @detail Limits the correction flux @p phiCorr in place and applies it to @p alpha. @p phi marks
 * the outlets, the only boundary faces that are limited (phi + phiCorr > SMALL^2); interFoam passes
 * alphaPhiUn. @p relaxOld blends in that fraction of the alpha before the correction (interFoam's
 * 0.5 for aCorr > 0).
 *
 * Unlike in OpenFOAM, the caller corrects the boundary values of @p alpha afterwards: an
 * inletOutlet patch needs the volumetric flux, which @p phi is not.
 *
 * @code
 * // alphaPhiCorr = alphaPhiUn - upwindFlux(alpha) on entry, limited on exit
 * NeoFOAM::mulesCorrect(alpha, alphaPhiUn, alphaPhiCorr, {deltaT}, 0.0);
 * @endcode
 */
void mulesCorrect(
    nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    nnfvcc::SurfaceField<NeoN::scalar>& phiCorr,
    const MulesControls& controls,
    NeoN::scalar relaxOld
);

} // namespace NeoFOAM
