// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2025 NeoFOAM authors

#pragma once

#include "NeoFOAM/datastructures/pde.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"

#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"

namespace nnfvcc = NeoN::finiteVolume::cellCentred;
using scalar = NeoN::scalar;
using Vec3 = NeoN::Vec3;

namespace NeoFOAM
{

/* @brief Ensures HbyA satisfies velocity boundary constraints.
 *
 * On fixed-value velocity patches sets HbyA = U so downstream pressure
 * reconstruction does not contradict the imposed velocity. On fixed-flux
 * patches the pressure gradient is adjusted instead and HbyA is unchanged.
 */
void constrainHbyA(
    const nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& HbyA
);

/* @brief Constrain the wall pressure gradient for the flux projection.
 *
 * @detail Transcribes the geometricOneField / NullMRF branch of OpenFOAM's
 * Foam::constrainPressure (rho == 1, no MRF): for every boundary patch whose BC is
 * fixedFluxPressure, sets the per-face reference gradient
 *   refGrad_b = (phiHbyA_b - (Sf_b & U_b)) / (magSf_b * rAUf_b)
 * and corrects pRgh's boundary, the fixedFluxPressure values as OpenFOAM's
 * fixedGradientFvPatchField::evaluate rounds them (P + refGrad/deltaCoeffs). On noSlip walls
 * U_b == 0, so the wall gradient reduces to phiHbyA_b/(magSf_b*rAUf_b) — exactly the buoyancy
 * face flux carried in phiHbyA (via phig), which the pressure projection then cancels (zero
 * wall-normal flux). Patches with any other BC are left untouched.
 * @throws std::invalid_argument if the fields do not share one mesh
 */
void constrainPressure(
    nnfvcc::VolumeField<scalar>& pRgh,
    const nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::SurfaceField<scalar>& phiHbyA,
    const nnfvcc::SurfaceField<scalar>& rAUf
);

/* @brief Buoyant velocity corrector: U = HbyA + rAU*reconstruct(numeratorFlux/rAUf).
 *
 * @details buoyantBoussinesqPimpleFoam's (and interFoam's) velocity correction reconstructs
 * the buoyancy + pressure face-flux balance back onto the cell velocity, not just -grad(p):
 *   U = HbyA + rAU*fvc::reconstruct((phig - p_rghEqn.flux())/rAUf)
 * The caller passes numeratorFlux = phig - p_rghEqn.flux() (phig - (phiHbyA - phi) after
 * updateFaceVelocity). Only the internal cells are set; correct U's boundary after.
 * @throws std::invalid_argument if the fields do not share one mesh
 */
void updateVelocityBuoyant(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::SurfaceField<scalar>& numeratorFlux,
    const nnfvcc::SurfaceField<scalar>& rAUf,
    nnfvcc::VolumeField<Vec3>& U
);

/* @brief Face-normal gradient fvc::snGrad(field) with the case's snGrad scheme.
 *
 * The scheme is snGrad(<name>) of the snGradSchemes subdict of fvSchemes, else default, else
 * corrected, so corrected and limitedCorrected carry their non-orthogonal correction.
 */
nnfvcc::SurfaceField<scalar>
snGrad(const nnfvcc::VolumeField<scalar>& field, const NeoN::Dictionary& fvSchemes);

/* @brief fvc::snGrad(field) into out, with the scheme OpenFOAM selects, pattern keys included.
 *
 * Prefer it to snGrad() where a scheme that NeoN cannot follow must not pass unnoticed:
 * snGradSchemes must give corrected, with a Gauss linear grad(<name>), or uncorrected.
 * The ghost cells of field must be filled.
 * @throws std::runtime_error for other schemes
 * @throws std::invalid_argument if field or out is not on the runtime's mesh
 *
 * @code
 * NeoFOAM::snGradInto(runTime, rho, snGradRho);
 * @endcode
 */
void snGradInto(
    const RunTime& runTime,
    const nnfvcc::VolumeField<scalar>& field,
    nnfvcc::SurfaceField<scalar>& out
);

/* @brief The value of one cell, as OpenFOAM's getRefCellValue: summed over the ranks.
 *
 * In a parallel run every rank calls it, the owner with its local cell and the others with -1.
 * Reads the single value on the field's executor, so a device field is not copied to the host.
 * @throws std::out_of_range if cell is not a cell of the field, or negative in a serial run
 */
scalar cellValue(const nnfvcc::VolumeField<scalar>& field, NeoN::localIdx cell);

/* @brief Inverse of the assembled momentum matrix diagonal: rAU = 1/diag.
 */
nnfvcc::VolumeField<scalar> computeRAU(const PDE<Vec3>& expr);

/* @brief Inverse diagonal (rAU) and off-diagonal source (HbyA) of the assembled momentum matrix.
 *
 * rAU  = 1/diag
 * HbyA = offDiag/diag
 */
std::tuple<nnfvcc::VolumeField<scalar>, nnfvcc::VolumeField<Vec3>>
computeRAUandHByA(const PDE<Vec3>& expr);

/* @brief SIMPLEC consistent reciprocal diagonal: rAtU = 1/(1/rAU + sumOffDiag/V).
 *
 * Absorbs off-diagonal neighbour coupling into the diagonal, letting the pressure
 * equation remain consistent with an under-relaxation factor of 1.
 * Requires an assembled momentum system; processor-boundary coupling is folded in
 * via the off-diagonal matrix.
 */
nnfvcc::VolumeField<scalar>
computeRAtU(const PDESolver<Vec3>& expr, const nnfvcc::VolumeField<scalar>& rAU);

/* @brief SIMPLEC flux correction: phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf.
 *
 * The face-normal gradient scheme is resolved from the snGradSchemes subdict of fvSchemes,
 * as fvc::snGrad(p) does.
 */
void addConsistentFluxCorrection(
    nnfvcc::SurfaceField<scalar>& phiHbyA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p,
    const NeoN::Dictionary& fvSchemes
);

/* @brief SIMPLEC HbyA correction: hByA -= (rAU - rAtU)*grad(p).
 *
 * At convergence, combined with U = HbyA - rAtU*grad(p), this recovers
 * U = HbyA0 - rAU*grad(p), matching the plain-SIMPLE velocity corrector.
 */
void subtractConsistentHbyA(
    nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& rAtU,
    const nnfvcc::VolumeField<scalar>& p
);

/* @brief Updates the face flux: phi = phiHbyA - pEqn.flux().
 *
 * pEqn.flux() includes both the orthogonal matrix-coefficient flux and the non-orthogonal
 * face flux correction stashed in the linear system. Without the correction div(phi) != 0
 * on non-orthogonal meshes. Requires an assembled pressure system with
 * keepFaceFluxCorrection(true); throws std::runtime_error when its laplacian is corrected
 * and the correction was not kept.
 */
void updateFaceVelocity(
    const nnfvcc::SurfaceField<scalar>& predictedPhi,
    const PDE<scalar>& expr,
    nnfvcc::SurfaceField<scalar>& phi
);

/* @brief Velocity corrector: U = HbyA - rAU*grad(p).
 */
void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::GradOperatorFactory<NeoN::Vec3>& gradPScheme
);

/* @brief Velocity corrector using the gradSchemes entry configured for @p p.
 *
 * Resolves "grad(<p.name>)" through RunTime::gradScheme, which builds and caches the
 * operator, so solvers need not construct one themselves.
 */
void updateVelocity(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::VolumeField<scalar>& p,
    nnfvcc::VolumeField<Vec3>& U,
    RunTime& runTime
);

/* @brief Face flux from a volume vector field: phi = U·Sf.
 */
nnfvcc::SurfaceField<scalar> flux(const nnfvcc::VolumeField<Vec3>& volField);

/* @brief Face flux of an assembled scalar equation, OpenFOAM's fvMatrix::flux().
 *
 * The matrix-coefficient flux of the solved field plus the non-orthogonal face flux
 * correction stashed in the linear system (when the system kept it), on internal,
 * boundary and processor faces. The pressure corrector writes phi = phiHbyA - flux(pEqn).
 * Throws std::runtime_error when the equation has a corrected laplacian and its system did
 * not keep the correction (keepFaceFluxCorrection(true)).
 */
nnfvcc::SurfaceField<scalar> flux(const PDE<scalar>& expr);

}
