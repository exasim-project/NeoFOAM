// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The face fluxes of interFoam's alphaEqn.H on the device. The high-order phase flux alphaPhiUn
// is vanLeerAlphaFlux plus addInterfaceCompressionFlux (phic from interfaceCompressionVelocity,
// nHatf from computeNHatf); upwindAlphaFlux is MULES' donor flux, and linearCombination does the
// corrector loop's in-place field updates. The limiter itself is in mules.hpp.
//
// Each operator returning a field has an overload writing into an existing one, for buffers
// reused across correctors and time steps: on the device a new field costs an allocation.
//
// On processor faces the face operators interpolate like OpenFOAM's coupled patches, with the
// neighbour rank's values from the ghost cells of the fields, so the fields' boundary
// conditions must be corrected (which exchanges the ghost cells). Those taking a RunTime need
// their fields on the runtime's mesh (std::invalid_argument otherwise) and executor.

/* @brief Interface unit-normal flux nHatf = nHatfv & Sf.
 *
 * @detail Use it for the interface compression flux (addInterfaceCompressionFlux).
 * nHatfv = gradAlphaf / (|gradAlphaf| + deltaN), with gradAlphaf = interpolate(grad(alpha1))
 * (Gauss-Green grad, linear face interpolation) and deltaN = 1e-8 / cbrt(mean(cell volume)).
 * Follows interfaceProperties::calculateK
 * without the contact-angle correction. The gradient is summed in OpenFOAM's face order with
 * OpenFOAM's linear weights, so Serial results match OpenFOAM to the last bit even where
 * gradAlpha is round-off, which the 1/deltaN normalisation amplifies. On CPU (threads) and GPU
 * the gradient is summed with atomics in an order that changes from run to run, so there nHatf
 * (and every flux built on it) is reproducible only to round-off amplified by 1/deltaN, not bit
 * for bit. Boundary values use the gaussGrad boundary correction.
 *
 * The weights (and vanLeerAlphaFlux's owner-to-neighbour deltas) are copied from the OpenFOAM
 * mesh in @p rt to the device once and cached in the NeoN mesh's stencil database.
 */
nnfvcc::SurfaceField<NeoN::scalar>
computeNHatf(RunTime& rt, const nnfvcc::VolumeField<NeoN::scalar>& alpha1);

/* @brief computeNHatf into an existing field (internal and boundary values overwritten).
 *
 * @code
 * NeoFOAM::computeNHatf(rt, alpha1, nHatf);
 * @endcode
 */
void computeNHatf(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    nnfvcc::SurfaceField<NeoN::scalar>& nHatf
);

/* @brief fvc::flux(phi, alpha, "Gauss vanLeer"): vanLeer-limited face flux phi_f * alpha_f.
 *
 * @detail Use it for interFoam's convective alpha flux under div(phi,alpha) Gauss vanLeer, the
 * first part of alphaPhiUn. Transcribes Foam::LimitedScheme::calcLimiter + NVDTVD::r +
 * vanLeerLimiter and surfaceInterpolationScheme::interpolate (alpha_f = w*(alpha_P - alpha_N)
 * + alpha_N). The limiter's cell gradient is summed atomically on CPU (threads) and GPU, so
 * results there vary in the last bits from run to run.
 * Linear weights and the cell-to-cell delta are OpenFOAM's (cached per mesh, see computeNHatf).
 * Boundary flux is phi_b * alpha_b (non-coupled patch value).
 */
nnfvcc::SurfaceField<NeoN::scalar> vanLeerAlphaFlux(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi
);

/* @brief vanLeerAlphaFlux into an existing field (internal and boundary values overwritten).
 *
 * @code
 * NeoFOAM::vanLeerAlphaFlux(rt, alpha1, phi, alphaPhi);
 * @endcode
 */
void vanLeerAlphaFlux(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    nnfvcc::SurfaceField<NeoN::scalar>& flux
);

/* @brief Upwind face flux phi_f * alpha_upwind(f) as upwind<scalar>::flux computes it;
 * boundary phi_b * alpha_b.
 *
 * @detail Use it for the flux of MULESCorr's implicit upwind predictor, which mulesCorrect's
 * correction flux is taken against.
 */
nnfvcc::SurfaceField<NeoN::scalar> upwindAlphaFlux(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi
);

/* @brief upwindAlphaFlux into an existing field (internal and boundary values overwritten).
 *
 * @code
 * NeoFOAM::upwindAlphaFlux(alpha1, phi, alphaPhiUpwind);
 * @endcode
 */
void upwindAlphaFlux(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    nnfvcc::SurfaceField<NeoN::scalar>& flux
);

/* @brief out = a*x + b*y on the internal and boundary values; @p out may be @p x or @p y.
 *
 * @detail Use it for the in-place field updates of the MULES corrector loop (alphaPhi10 +=
 * corr, the 0.5 blend, phiCN), which field arithmetic would do through a temporary field per
 * operation.
 *
 * @code
 * // alphaPhi10 += alphaPhiCorr
 * NeoFOAM::linearCombination(1.0, alphaPhi10, 1.0, alphaPhiCorr, alphaPhi10);
 * @endcode
 */
void linearCombination(
    NeoN::scalar a,
    const nnfvcc::VolumeField<NeoN::scalar>& x,
    NeoN::scalar b,
    const nnfvcc::VolumeField<NeoN::scalar>& y,
    nnfvcc::VolumeField<NeoN::scalar>& out
);

/* @brief linearCombination of surface fields. */
void linearCombination(
    NeoN::scalar a,
    const nnfvcc::SurfaceField<NeoN::scalar>& x,
    NeoN::scalar b,
    const nnfvcc::SurfaceField<NeoN::scalar>& y,
    nnfvcc::SurfaceField<NeoN::scalar>& out
);

/* @brief alphaEqn.H interface compression velocity phic = cAlpha*|phi/magSf|.
 *
 * @detail Use it once per alpha solve for addInterfaceCompressionFlux's phic. Zero on the
 * boundary faces of non-coupled patches, as interFoam zeroes it there; kept on processor faces.
 */
nnfvcc::SurfaceField<NeoN::scalar>
interfaceCompressionVelocity(const nnfvcc::SurfaceField<NeoN::scalar>& phi, NeoN::scalar cAlpha);

/* @brief interfaceCompressionVelocity into an existing field.
 *
 * @code
 * NeoFOAM::interfaceCompressionVelocity(phi, cAlpha, phic);
 * @endcode
 */
void interfaceCompressionVelocity(
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    NeoN::scalar cAlpha,
    nnfvcc::SurfaceField<NeoN::scalar>& phic
);

/* @brief alphaPhi += the interface compression flux of alphaEqn.H, internal and boundary faces.
 *
 * @detail Use it after vanLeerAlphaFlux into the same @p alphaPhi to form interFoam's
 * alphaPhiUn (linear alpharScheme, icAlpha == scAlpha == 0). The compression flux is
 * fvc::flux(-fvc::flux(-phir, alpha2, linear), alpha1, linear) with phir = phic*nHatf and
 * alpha2 = 1 - alpha1: internal faces (phir*alpha2_f)*alpha1_f with OpenFOAM's linear weights
 * (cached per mesh, see computeNHatf), so Serial matches OpenFOAM bit for bit; boundary faces
 * (phir_b*alpha2_b)*alpha1_b, zero where interfaceCompressionVelocity zeroed phic. Forms phir,
 * the compression flux and the sum face by face in one kernel, without intermediate fields.
 *
 * @code
 * NeoFOAM::vanLeerAlphaFlux(rt, alpha1, phi, alphaPhiUn);
 * NeoFOAM::interfaceCompressionVelocity(phi, cAlpha, phic);
 * NeoFOAM::computeNHatf(rt, alpha1, nHatf);
 * NeoFOAM::addInterfaceCompressionFlux(rt, alpha1, phic, nHatf, alphaPhiUn);
 * @endcode
 */
void addInterfaceCompressionFlux(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    const nnfvcc::SurfaceField<NeoN::scalar>& phic,
    const nnfvcc::SurfaceField<NeoN::scalar>& nHatf,
    nnfvcc::SurfaceField<NeoN::scalar>& alphaPhi
);

} // namespace NeoFOAM
