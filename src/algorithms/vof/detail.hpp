// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <stdexcept>
#include <string>

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoFOAM
{

namespace
{

using NeoN::scalar;

// OpenFOAM doubleScalar constants (doubleScalar.H).
constexpr scalar small = 1.0e-15;
constexpr scalar rootVSmall = 1.0e-150;

// surfaceInterpolationScheme::interpolate writes the face value as w*(P - N) + N; any other
// arrangement of the same weights rounds differently.
KOKKOS_INLINE_FUNCTION scalar faceValue(scalar w, scalar valueP, scalar valueN)
{
    return w * (valueP - valueN) + valueN;
}

// The VoF kernels treat every boundary face as a face of a non-coupled patch; a processor face
// would need the neighbour rank's cell values, which they do not exchange.
inline void requireNoProcessorFaces(const NeoN::UnstructuredMesh& mesh, const std::string& what)
{
    if (mesh.nProcBoundaryFaces() > 0)
    {
        throw std::runtime_error(what + ": coupled (processor) patches are not supported");
    }
}

} // namespace

} // namespace NeoFOAM
