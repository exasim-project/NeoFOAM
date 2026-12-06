// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <memory>

#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

// interFoam's face forces and buoyant pressure-velocity terms, rounded as OpenFOAM rounds them.

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief gh/ghf of a domain in an accelerating frame, e.g. a braking road tanker.
 *
 * @detail The fluid sees g_eff(t) = g - a(t), with a(t) the Function1<vector> `acceleration` of
 * constant/frameAcceleration (the frame's acceleration in the inertial frame); g and hRef as gh.H
 * reads them. update sets gh = (g_eff(t) & C) - ghRef(g_eff(t)) and ghf likewise on the face
 * centres, internal and boundary values (the cell and internal face centres copied to the
 * executor once). Without that file the head
 * is gh.H's constant one, timeVarying() is false and update does nothing; a file that is there
 * must read as a dictionary with `acceleration`, else construction fails. Processor patches
 * throw.
 */
class FrameGravity
{
public:

    explicit FrameGravity(RunTime& rt);
    ~FrameGravity();

    /* @brief Whether constant/frameAcceleration exists, i.e. update changes gh/ghf. */
    bool timeVarying() const;

    /* @brief gh and ghf for g_eff(@p t), in place; fields of the runtime's mesh. */
    void update(
        NeoN::scalar t,
        nnfvcc::VolumeField<NeoN::scalar>& gh,
        nnfvcc::SurfaceField<NeoN::scalar>& ghf
    ) const;

private:

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/* @brief The gravity face force -ghf*snGrad(rho) of interFoam's UEqn.H / pEqn.H, into @p force.
 *
 * @detail Use it for the gravity part of `mixture.surfaceTensionForce() - ghf*fvc::snGrad(rho)`;
 * surfaceTensionFaceForce computes the first term, and their sum is the face force that
 * buoyancyFlux and buoyantMomentumFlux take. These functions require a mesh without processor
 * patches and operands on one mesh (std::invalid_argument otherwise); the Boussinesq solver's
 * parallel-capable terms (gh/ghf, pressureVelocityCoupling.hpp) round as NeoN does instead.
 *
 * snGrad follows fvc::snGrad with the snGradSchemes entry for rho: "uncorrected", or "corrected"
 * with the non-orthogonal correction from grad(rho) under "Gauss linear" (other schemes throw).
 * Internal faces use OpenFOAM's nonOrthDeltaCoeffs and weights (foamGeometry), so Serial matches
 * OpenFOAM bit for bit; boundary faces take the patch snGrad (see buoyantMomentumFlux), which
 * for rho's calculated patches is deltaCoeffs*(rho_b - rho_P). The correction's Gauss gradient
 * is summed atomically on CPU (threads) and GPU, so there the result varies from run to run in
 * the last bits. Processor patches throw; so does @p force being @p ghf
 * (std::invalid_argument), since snGrad(rho) is written into @p force before ghf is read.
 *
 * @code
 * NeoFOAM::gravityFaceForce(rt, ghf, rho, force);
 * NeoFOAM::surfaceTensionFaceForce(rt, sigmaK, alpha1, surfaceTension);
 * NeoFOAM::linearCombination(1.0, force, 1.0, surfaceTension, force); // UEqn.H's faceForce
 * @endcode
 */
void gravityFaceForce(
    RunTime& rt,
    const nnfvcc::SurfaceField<NeoN::scalar>& ghf,
    const nnfvcc::VolumeField<NeoN::scalar>& rho,
    nnfvcc::SurfaceField<NeoN::scalar>& force
);

/* @brief interfaceProperties::surfaceTensionForce, interpolate(sigmaK)*snGrad(alpha1), into
 * @p force.
 *
 * @detail Use it for the CSF surface tension part of UEqn.H's face force, with K from
 * interfaceCurvature; without surface tension, gravityFaceForce alone is the face force.
 * @p sigmaK is sigma*K on cells and boundary faces. interpolate is linear with
 * OpenFOAM's weights (boundary: the patch values of sigmaK); the interpolationSchemes entry for
 * sigmaK (or the default) must be linear, other schemes throw. snGrad(alpha1) as in
 * gravityFaceForce (atomic gradient sums included), with the snGradSchemes entry for alpha1.
 * Processor patches throw.
 *
 * @code
 * NeoFOAM::interfaceCurvature(nHatf, K);
 * NeoFOAM::linearCombination(sigma, K, 0.0, K, sigmaK); // sigma*K
 * NeoFOAM::surfaceTensionFaceForce(rt, sigmaK, alpha1, force);
 * @endcode
 */
void surfaceTensionFaceForce(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& sigmaK,
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    nnfvcc::SurfaceField<NeoN::scalar>& force
);

/* @brief pEqn.H's buoyancy flux phig = force*rAUf*magSf (internal and boundary faces).
 *
 * @detail Use it once per pressure corrector, after rAUf = interpolate(rAU): phig enters
 * phiHbyA, constrainPressure and updateVelocityBuoyantSplit. @p force is the face force:
 * gravityFaceForce's result, plus surfaceTensionFaceForce's. Never writes @p force or @p rAUf.
 *
 * @code
 * NeoFOAM::gravityFaceForce(rt, ghf, rho, force);
 * NeoFOAM::buoyancyFlux(force, rAUf, phig);
 * NeoFOAM::linearCombination(1.0, phiHbyA, 1.0, phig, phiHbyA); // pEqn.H's phiHbyA += phig
 * @endcode
 */
void buoyancyFlux(
    const nnfvcc::SurfaceField<NeoN::scalar>& force,
    const nnfvcc::SurfaceField<NeoN::scalar>& rAUf,
    nnfvcc::SurfaceField<NeoN::scalar>& phig
);

/* @brief UEqn.H's momentum-source face flux (force - snGrad(p_rgh))*magSf, into @p flux.
 *
 * @detail Use it for the momentum predictor: fvc::reconstruct of it (see reconstruct) is the
 * right-hand side of `UEqn == reconstruct(...)`. snGrad(p_rgh) as in gravityFaceForce, except that
 * the boundary takes the patch snGrad by type: refGrad on fixedGradient and fixedFluxPressure
 * patches (OpenFOAM's fixedGradient::snGrad returns the gradient), deltaCoeffs*(p_b - p_P)
 * elsewhere. @p flux must not be @p force (std::invalid_argument): snGrad(p_rgh) is written into it
 * first.
 *
 * @code
 * NeoFOAM::buoyantMomentumFlux(rt, force, p_rgh, flux);
 * NeoFOAM::reconstruct(flux, momentumSource);
 * @endcode
 */
void buoyantMomentumFlux(
    RunTime& rt,
    const nnfvcc::SurfaceField<NeoN::scalar>& force,
    const nnfvcc::VolumeField<NeoN::scalar>& p_rgh,
    nnfvcc::SurfaceField<NeoN::scalar>& flux
);

/* @brief fvc::reconstruct(ssf) into @p out, as OpenFOAM evaluates it.
 *
 * @detail Use it where interFoam calls fvc::reconstruct on a mesh without processor patches;
 * NeoN's reconstruct handles processor patches but sums atomically and regularises 2-D meshes
 * differently. inv(surfaceSum(SfHat*Sf)) & surfaceSum(SfHat*ssf) with SfHat = Sf/magSf, the full
 * (non-symmetric) tensor and Tensor::safeInv's handling of 2-D meshes. Every cell gathers its
 * faces in fvc::surfaceSum's order (cellFaces), without atomics, so the result is OpenFOAM's on
 * Serial and CPU bit for bit and reproducible on the GPU. Boundary values are the owner-cell
 * values (extrapolatedCalculated). Processor patches throw.
 *
 * @code
 * NeoFOAM::reconstruct(phi, U); // U from the face flux phi
 * @endcode
 */
void reconstruct(
    const nnfvcc::SurfaceField<NeoN::scalar>& ssf,
    nnfvcc::VolumeField<NeoN::Vec3>& out
);

/* @brief interFoam's velocity correction U = HbyA + rAU*reconstruct(numeratorFlux/rAUf).
 *
 * @detail pEqn.H's `U = HbyA + rAU()*fvc::reconstruct((phig - p_rghEqn.flux())/rAUf)`, with
 * @p numeratorFlux = phig - p_rghEqn.flux(). Use it to match interFoam's rounding on a mesh
 * without processor patches; updateVelocityBuoyant (pressureVelocityCoupling.hpp) takes the
 * same operands but reconstructs with NeoN's operator, which also handles processor patches.
 * This one reconstructs as OpenFOAM does (see reconstruct), divides by @p rAUf face by face
 * inside the gather, so no surface field is allocated, and throws on processor patches. Only
 * the internal values of @p U are written: call U.correctBoundaryConditions() afterwards, as
 * pEqn.H does.
 *
 * @code
 * NeoFOAM::linearCombination(1.0, phiHbyA, -1.0, phi, numeratorFlux); // p_rghEqn.flux()
 * NeoFOAM::linearCombination(1.0, phig, -1.0, numeratorFlux, numeratorFlux);
 * NeoFOAM::updateVelocityBuoyantSplit(hByA, rAU, numeratorFlux, rAUf, U);
 * U.correctBoundaryConditions();
 * @endcode
 */
void updateVelocityBuoyantSplit(
    const nnfvcc::VolumeField<NeoN::Vec3>& hByA,
    const nnfvcc::VolumeField<NeoN::scalar>& rAU,
    const nnfvcc::SurfaceField<NeoN::scalar>& numeratorFlux,
    const nnfvcc::SurfaceField<NeoN::scalar>& rAUf,
    nnfvcc::VolumeField<NeoN::Vec3>& U
);

/* @brief The static pressure p == p_rgh + rho*gh of pEqn.H (internal and boundary values).
 *
 * @detail Use it after the last pressure corrector of a time step, once p_rgh is solved and
 * corrected. Without the pressure-reference levelling pEqn.H adds when p_rgh needs a
 * reference: on a closed domain, level p and p_rgh afterwards.
 *
 * @code
 * NeoFOAM::updateStaticPressure(p_rgh, rho, gh, p);
 * @endcode
 */
void updateStaticPressure(
    const nnfvcc::VolumeField<NeoN::scalar>& p_rgh,
    const nnfvcc::VolumeField<NeoN::scalar>& rho,
    const nnfvcc::VolumeField<NeoN::scalar>& gh,
    nnfvcc::VolumeField<NeoN::scalar>& p
);

} // namespace NeoFOAM
