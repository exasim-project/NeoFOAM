// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/fields/haloExchange.hpp"
#include "NeoN/mesh/unstructured/haloMap.hpp"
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

// surfaceInterpolationScheme::dotInterpolate on a coupled patch: lerp(N, P, w); on an internal face
// OpenFOAM writes w*(P - N) + N instead, see faceValue.
template<typename ValueType>
KOKKOS_INLINE_FUNCTION ValueType coupledFaceValue(scalar w, ValueType valueP, ValueType valueN)
{
    return (1.0 - w) * valueN + w * valueP;
}

// The neighbour rank's values of @p cells, one per processor face: what OpenFOAM's
// patchNeighbourField returns for a cell quantity a kernel computes itself.
template<typename ValueType>
NeoN::Vector<ValueType>
ghostCellValues(const NeoN::UnstructuredMesh& mesh, const NeoN::Vector<ValueType>& cells)
{
    NeoN::HaloExchange<ValueType> exchange(cells.exec());
#ifdef NF_WITH_MPI_SUPPORT
    exchange.start(NeoN::cellHaloMap(mesh), cells.view());
#endif
    return exchange.halo();
}

// Fills the ghost cells of @p field, and the processor-face slots that copy them, with the
// neighbour rank's values, whatever the field's patch types: for a cell quantity a kernel has just
// computed into the owned cells.
template<typename FieldType>
void exchangeGhostCells(FieldType& field)
{
#ifdef NF_WITH_MPI_SUPPORT
    const auto& mesh = field.mesh();
    field.boundaryData().startHaloExchange(
        NeoN::cellHaloMap(mesh),
        field.internalVector().view(),
        field.ghostView(),
        static_cast<NeoN::localIdx>(mesh.nProcBoundaryFaces())
    );
    field.boundaryData().waitAll();
#endif
}

} // namespace

} // namespace NeoFOAM
