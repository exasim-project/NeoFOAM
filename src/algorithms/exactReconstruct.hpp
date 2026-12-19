// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The values of fvc::reconstruct(flux) in the owned cells, rounded as OpenFOAM's. NeoN::reconstruct
// shifts the tensor it inverts where the determinant is below 1e-12*trace^3, which flat 3-D cells
// reach: at an aspect ratio of 1e6 its velocity is 4 % off.
NeoN::Vector<NeoN::Vec3> exactReconstruct(const nnfvcc::SurfaceField<NeoN::scalar>& flux);

} // namespace NeoFOAM
