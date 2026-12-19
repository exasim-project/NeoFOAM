// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The interface compression flux of interFoam's alphaEqn.H. The functions overwrite an existing
// field (internal and boundary values), so a time loop reuses its buffers. The ghost cells of a
// volume field they read must be filled.

/* @brief Interface unit-normal flux of interfaceProperties::calculateK, without contact angle.
 *
 * @detail nHatf = gradAlphaf/(|gradAlphaf| + deltaN) & Sf with the linearly interpolated Gauss
 * gradient of @p alpha1 and deltaN = 1e-8/cbrt(average(V)). Dividing by deltaN amplifies the
 * round-off of a vanishing gradient to ~1e-8, so nHatf, and every flux built on it, agrees with
 * OpenFOAM and between executors only to that.
 */
void computeNHatf(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    nnfvcc::SurfaceField<NeoN::scalar>& nHatf
);

/* @brief Interface curvature K = -fvc::div(nHatf); boundary faces take their cell's value.
 *
 * @throws std::invalid_argument if nHatf and K do not share one mesh
 *
 * @code
 * NeoFOAM::computeNHatf(alpha1, nHatf);
 * NeoFOAM::interfaceCurvature(nHatf, K);
 * @endcode
 */
void interfaceCurvature(
    const nnfvcc::SurfaceField<NeoN::scalar>& nHatf,
    nnfvcc::VolumeField<NeoN::scalar>& K
);

/* @brief alphaEqn.H's compression velocity phic = cAlpha*|phi/magSf|, zero on boundary faces. */
void interfaceCompressionVelocity(
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    NeoN::scalar cAlpha,
    nnfvcc::SurfaceField<NeoN::scalar>& phic
);

/* @brief alphaPhi += fvc::flux(-fvc::flux(-phir, 1 - alpha1, linear), alpha1, linear) with
 * phir = phic*nHatf.
 *
 * @detail Added to fvc::flux(phi, alpha1, "Gauss vanLeer") it gives interFoam's alphaPhiUn (linear
 * alpharScheme, icAlpha == scAlpha == 0).
 *
 * @code
 * NeoFOAM::interfaceCompressionVelocity(phi, cAlpha, phic);
 * NeoFOAM::computeNHatf(alpha1, nHatf);
 * NeoFOAM::addInterfaceCompressionFlux(alpha1, phic, nHatf, alphaPhiUn);
 * @endcode
 */
void addInterfaceCompressionFlux(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    const nnfvcc::SurfaceField<NeoN::scalar>& phic,
    const nnfvcc::SurfaceField<NeoN::scalar>& nHatf,
    nnfvcc::SurfaceField<NeoN::scalar>& alphaPhi
);

} // namespace NeoFOAM
