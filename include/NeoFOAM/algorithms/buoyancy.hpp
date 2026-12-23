// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include "NeoFOAM/datastructures/runTime.hpp"

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace nnfvcc = NeoN::finiteVolume::cellCentred;
using scalar = NeoN::scalar;
using Vec3 = NeoN::Vec3;

namespace NeoFOAM
{

/* @brief Constrain the wall pressure gradient for the flux projection.
 *
 * @detail Transcribes the geometricOneField / NullMRF branch of OpenFOAM's
 * Foam::constrainPressure (rho == 1, no MRF): for every boundary patch whose BC is
 * fixedFluxPressure, sets the per-face reference gradient
 *   refGrad_b = (phiHbyA_b - (Sf_b & U_b)) / (magSf_b * rAUf_b)
 * then calls pRgh.correctBoundaryConditions(). On noSlip walls U_b == 0, so the wall
 * gradient reduces to phiHbyA_b/(magSf_b*rAUf_b) — exactly the buoyancy face flux
 * carried in phiHbyA (via phig), which the pressure projection then cancels (zero wall-normal
 * flux). Patches with any other BC are left untouched.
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

/* @brief fvc::snGrad(field) into out, with the scheme OpenFOAM selects, pattern keys included.
 *
 * Prefer it to snGrad() where a scheme that NeoN cannot follow must not pass unnoticed:
 * snGradSchemes must give uncorrected, or corrected or limited with a Gauss linear grad(<name>).
 * @throws std::runtime_error for other schemes and on a mesh with processor faces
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

} // namespace NeoFOAM
