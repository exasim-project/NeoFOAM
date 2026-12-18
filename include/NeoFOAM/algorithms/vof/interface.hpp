// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief The interface curvature K = -fvc::div(nHatf) of interfaceProperties::calculateK.
 *
 * @detail Use it after computeNHatf wherever interFoam recomputes the mixture's curvature;
 * sigma*K then feeds surfaceTensionFaceForce. fvc::surfaceIntegrate's sums (owner +,
 * neighbour -, boundary owner +, then / V), negated; boundary values are the owner-cell values
 * (extrapolatedCalculated), processor faces the neighbour rank's. Every cell gathers its faces in
 * surfaceIntegrate's order (cellFaces), without atomics, so K is OpenFOAM's for a given nHatf on
 * Serial and CPU bit for bit and reproducible on the GPU. @p nHatf and @p K must share one mesh.
 *
 * @code
 * NeoFOAM::computeNHatf(rt, alpha1, nHatf);
 * NeoFOAM::interfaceCurvature(nHatf, K);
 * @endcode
 */
void interfaceCurvature(
    const nnfvcc::SurfaceField<NeoN::scalar>& nHatf,
    nnfvcc::VolumeField<NeoN::scalar>& K
);

} // namespace NeoFOAM
