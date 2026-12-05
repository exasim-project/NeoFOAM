// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <utility>

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief Flow and interface Courant numbers of advectorVoF's setDeltaT.H, as {CoNum, alphaCoNum}.
 *
 * @detail Use it for the adaptive time step of a VoF solver (setDeltaT.H with maxCo and
 * maxAlphaCo). sumPhi = fvc::surfaceSum(mag(phi)), CoNum = 0.5*gMax(sumPhi/V)*deltaT
 * (CourantNo.H) and alphaCoNum = 0.5*gMax(pos(alpha - 0.01)*pos(0.99 - alpha)*sumPhi/V)*deltaT
 * (advectorVoF's alphaCourantNo.H, with strict inequalities). interFoam's alphaCourantNo.H
 * selects the cells with interfaceProperties::nearInterface(), pos0(alpha - 0.01)*pos0(0.99 -
 * alpha), which also counts alpha == 0.01 and alpha == 0.99; this follows advectorVoF, so the
 * two differ only where alpha is exactly one of the two bounds. Each cell sums its faces in
 * OpenFOAM's order (internal faces by index, then boundary faces), so the result is
 * bitwise OpenFOAM's on every executor. The cell-to-face map is built once per mesh and cached
 * in its stencil database. Only the internal field of @p alpha is read.
 *
 * @code
 * const auto [coNum, alphaCoNum] = NeoFOAM::courantNumbers(alpha1, phi, deltaT);
 * @endcode
 */
std::pair<NeoN::scalar, NeoN::scalar> courantNumbers(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha,
    const nnfvcc::SurfaceField<NeoN::scalar>& phi,
    NeoN::scalar deltaT
);

} // namespace NeoFOAM
