// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/finiteVolume/cellCentred/stencil/cellToFaceStencil.hpp"

#include "exactReconstruct.hpp"

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Tensor;
using NeoN::Vec3;

// TensorI.H's det and inv, in their operation order.
KOKKOS_INLINE_FUNCTION scalar determinant(const Tensor& t)
{
    return t(0, 0) * t(1, 1) * t(2, 2) + t(0, 1) * t(1, 2) * t(2, 0) + t(0, 2) * t(1, 0) * t(2, 1)
         - t(0, 0) * t(1, 2) * t(2, 1) - t(0, 1) * t(1, 0) * t(2, 2) - t(0, 2) * t(1, 1) * t(2, 0);
}

KOKKOS_INLINE_FUNCTION Tensor inverse(const Tensor& t, scalar det)
{
    return {
        (t(1, 1) * t(2, 2) - t(2, 1) * t(1, 2)) / det,
        (t(0, 2) * t(2, 1) - t(0, 1) * t(2, 2)) / det,
        (t(0, 1) * t(1, 2) - t(0, 2) * t(1, 1)) / det,
        (t(2, 0) * t(1, 2) - t(1, 0) * t(2, 2)) / det,
        (t(0, 0) * t(2, 2) - t(0, 2) * t(2, 0)) / det,
        (t(1, 0) * t(0, 2) - t(0, 0) * t(1, 2)) / det,
        (t(1, 0) * t(2, 1) - t(1, 1) * t(2, 0)) / det,
        (t(0, 1) * t(2, 0) - t(0, 0) * t(2, 1)) / det,
        (t(0, 0) * t(1, 1) - t(1, 0) * t(0, 1)) / det
    };
}

// Tensor::safeInv: the empty direction of a 2-D mesh gets a unit diagonal, which makes the tensor
// invertible, and loses it again.
KOKKOS_INLINE_FUNCTION Tensor safeInverse(Tensor t)
{
    constexpr scalar small = 1.0e-15;
    constexpr scalar rootVSmall = 1.0e-150;
    const scalar threshold = small * (t(0, 0) * t(0, 0) + t(1, 1) * t(1, 1) + t(2, 2) * t(2, 2));
    scalar added[3];
    for (int i = 0; i < 3; ++i)
    {
        added[i] = t(i, i) * t(i, i) < threshold ? 1.0 : 0.0;
        t(i, i) += added[i];
    }
    const scalar det = determinant(t);
    if (Kokkos::fabs(det) < rootVSmall) return Tensor();
    Tensor result = inverse(t, det);
    for (int i = 0; i < 3; ++i)
    {
        result(i, i) -= added[i];
    }
    return result;
}

} // namespace

NeoN::Vector<Vec3> exactReconstruct(const nnfvcc::SurfaceField<scalar>& flux)
{
    const auto& mesh = flux.mesh();
    const auto cellFaces = nnfvcc::readOrCreateCellFaces(mesh);
    const auto [faces, offsets, areas, magAreas, boundaryAreas, boundaryMagAreas, fluxI, fluxB] =
        NeoN::views(
            cellFaces->values(),
            cellFaces->segments(),
            mesh.faceNormals(),
            mesh.faceAreas(),
            mesh.boundaryMesh().faceNormals(),
            mesh.boundaryMesh().faceAreas(),
            flux.internalVector(),
            flux.boundaryData().value()
        );
    const localIdx nInternal = mesh.nInternalAndProcFaces();
    NeoN::Vector<Vec3> reconstructed(mesh.exec(), mesh.nCells());
    auto result = reconstructed.view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            Tensor sumAreas; // surfaceSum(SfHat*Sf)
            Vec3 sumFlux(0.0, 0.0, 0.0);
            for (localIdx i = offsets[c]; i < offsets[c + 1]; ++i)
            {
                const localIdx f = faces[i];
                const bool internal = f < nInternal;
                const localIdx bf = f - nInternal;
                const Vec3 area = internal ? areas[f] : boundaryAreas[bf];
                const Vec3 normal = area / (internal ? magAreas[f] : boundaryMagAreas[bf]);
                for (int row = 0; row < 3; ++row)
                {
                    for (int col = 0; col < 3; ++col)
                    {
                        sumAreas(row, col) += normal[row] * area[col];
                    }
                }
                sumFlux += normal * (internal ? fluxI[f] : fluxB[bf]);
            }
            result[c] = safeInverse(sumAreas) & sumFlux;
        },
        "exactReconstruct"
    );
    return reconstructed;
}

} // namespace NeoFOAM
