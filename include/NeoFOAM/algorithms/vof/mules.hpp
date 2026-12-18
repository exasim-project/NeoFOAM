// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The MULES limiter of interFoam's alphaEqn.H for a phase fraction bounded by [0, 1] (psiMax == 1,
// psiMin == 0). Use mulesExplicitSolve for the explicit alpha update (MULES::explicitSolve) and
// mulesCorrect for the semi-implicit corrector (MULES::correct after an implicit upwind
// predictor); both limit a flux in place. The fluxes come from fluxes.hpp.
//
// Boundary treatment (MULES::limiter): patches that fix the value (NeoN fixesValue, plus
// inletOutlet and outletInlet, which are mixed patches and fixesValue() in OpenFOAM) widen the
// local extrema of their face cells by the patch value. A processor face widens them by the
// neighbour rank's cell value, carries the upwind flux as phiBD, and its lambda is the smaller of
// both ranks' after every limiter sweep (syncFaceList); wedge patches do not exist in NeoN.
//
// Determinism: the per-cell sums (limiter sums, surfaceIntegrate) use atomics. Serial adds them
// in OpenFOAM's face order and matches OpenFOAM; on CPU (threads) and GPU the order changes from
// run to run, so results there agree with OpenFOAM and with each other only to round-off
// (amplified by the nonlinear limiter), not bit for bit.

/* @brief The time step and limiter sweeps of one MULES call.
 *
 * @detail @p deltaT is the (sub-)cycle's time step; @p nLimiterIter is fvSolution's
 * nLimiterIter of the alpha solver entry (OpenFOAM's default 3).
 *
 * @code
 * const NeoFOAM::MulesControls controls {runTime.deltaTValue() / nSubCycles, 3};
 * @endcode
 */
struct MulesControls
{
    NeoN::scalar deltaT;
    int nLimiterIter = 3;
};

/* @brief Bounded explicit MULES solve, Foam::MULES::explicitSolve (MULESTemplates.C).
 *
 * @detail Use it for interFoam's explicit alpha update (MULESCorr off); with MULESCorr on,
 * use mulesCorrect after an implicit upwind predictor instead.
 *
 * rho == 1, Sp == Su == 0, static mesh, Euler time step, extremaCoeff == boundaryExtremaCoeff
 * == smoothLimiter == 0. As in OpenFOAM, @p alpha (psi, the current corrector's field) gives
 * the upwind flux phiBD and the local extrema, while @p alphaOld (psi.oldTime(), alpha at the
 * start of the time step) enters the bound right-hand sides and the update alpha = (alphaOld*
 * rDeltaT - surfaceIntegrate(alphaPhi))/rDeltaT. Both are the same field for the first corrector
 * (nAlphaCorr == 1); @p alphaOld may alias @p alpha. @p phi is the volumetric flux: it defines
 * the upwind (donor) flux and is the BoundaryContext "phi" for alpha.correctBoundaryConditions,
 * which runs on entry and exit (as in OpenFOAM). Limits @p alphaPhi in place (high-order flux
 * in, limited flux out) and advances @p alpha conservatively. The boundary correction flux is
 * zero (phiBD_b == alphaPhi_b), so the boundary limiter is irrelevant.
 *
 * @code
 * NeoFOAM::vanLeerAlphaFlux(rt, alpha, phi, alphaPhi);       // the high-order flux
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

/* @brief MULES::correct (CMULESTemplates.C) for the VoF path.
 *
 * @detail Use it for interFoam's MULESCorr branch: limit the correction from the implicit
 * upwind predictor to the high-order flux; mulesExplicitSolve is the explicit alternative.
 *
 * Limits the correction flux @p phiCorr (internal and boundary faces) so that applying it
 * keeps alpha bounded, then applies it: alpha = (alpha*rDeltaT - surfaceIntegrate(phiCorr)) /
 * rDeltaT. @p phi plays the role of OpenFOAM's limiterCorr phi argument (interFoam passes
 * alphaPhiUn): a boundary face is limited only where phi_b + phiCorr_b > SMALL^2 (outlets).
 * @p relaxOld blends the result with the pre-correction field (interFoam aCorr > 0 branch,
 * 0.5); 0 disables it.
 *
 * Unlike OpenFOAM, the boundary values of @p alpha are NOT corrected here: an inletOutlet patch
 * needs the volumetric flux, which @p phi is not. Call correctBoundaryConditionsWithFlux
 * afterwards.
 *
 * @code
 * // alphaPhiCorr = alphaPhiUn - upwindFlux(alpha) on entry, limited on exit
 * NeoFOAM::mulesCorrect(alpha, alphaPhiUn, alphaPhiCorr, {deltaT}, 0.0);
 * NeoFOAM::correctBoundaryConditionsWithFlux(alpha, phi);
 * @endcode
 */
void mulesCorrect(
    nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    nnfvcc::SurfaceField<NeoN::scalar>& phiCorr,
    const MulesControls& controls,
    NeoN::scalar relaxOld
);

/* @brief alpha.correctBoundaryConditions with the volumetric flux @p phi in the
 * BoundaryContext under "phi", so inletOutlet patches switch per face on the flux sign.
 *
 * @detail Use it wherever OpenFOAM calls alpha.correctBoundaryConditions() on a field with
 * flux-dependent patches; the context-free NeoN overload treats every face as outflow.
 *
 * @code
 * NeoFOAM::correctBoundaryConditionsWithFlux(alpha, phi);
 * @endcode
 */
void correctBoundaryConditionsWithFlux(
    nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi
);

} // namespace NeoFOAM
