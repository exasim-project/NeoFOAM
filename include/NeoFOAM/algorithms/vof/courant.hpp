// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <utility>

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief {CoNum, alphaCoNum} of advectorVoF's setDeltaT.H, for a VoF solver's adaptive time step.
 *
 * @detail CoNum = 0.5*gMax(surfaceSum(mag(phi))/V)*deltaT (CourantNo.H); alphaCoNum takes the
 * maximum over the cells with 0.01 < alpha < 0.99 only. interFoam's nearInterface() includes the
 * two bounds. Every cell sums its faces in OpenFOAM's order, so the result is OpenFOAM's double on
 * every executor.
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
