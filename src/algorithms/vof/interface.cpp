// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "NeoN/core/parallelAlgorithms.hpp"

#include "NeoFOAM/algorithms/vof/interface.hpp"
#include "../detail.hpp"
#include "detail.hpp"
#include "foamGeometry.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

using NeoN::localIdx;
using NeoN::scalar;

void interfaceCurvature(const fvcc::SurfaceField<scalar>& nHatf, fvcc::VolumeField<scalar>& K)
{
    const auto& mesh = nHatf.mesh();
    requireSameMesh(mesh, K.mesh(), "interface_curvature", "out");
    const CellFaces& faceLists = cellFaces(mesh);
    const auto [offsets, faces, own, nHatfInternal, nHatfBoundary, V] = NeoN::views(
        faceLists.offsets,
        faceLists.faces,
        mesh.faceOwners(),
        nHatf.internalVector(),
        nHatf.boundaryData().value(),
        mesh.cellVolumes()
    );
    const localIdx nInternal = mesh.nInternalFaces();
    auto curvature = K.internalVector().view();
    // fvc::surfaceIntegrate gathered per cell: cellFaces lists each cell's faces in the order
    // surfaceIntegrate visits them (internal faces, then boundary faces), so the sum rounds as
    // OpenFOAM's scatter does, without atomics.
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            scalar sum = 0.0;
            for (localIdx i = offsets[c]; i < offsets[c + 1]; ++i)
            {
                const localIdx f = faces[i];
                if (f >= nInternal)
                {
                    sum += nHatfBoundary[f - nInternal];
                }
                else if (own[f] == c)
                {
                    sum += nHatfInternal[f];
                }
                else
                {
                    sum -= nHatfInternal[f];
                }
            }
            curvature[c] = -(sum / V[c]);
        },
        "vof::curvature"
    );
    // extrapolatedCalculated: every patch face takes its owner-cell value; a processor face the
    // neighbour rank's cell value, as the processor patch's evaluate does.
    const NeoN::Vector<scalar> curvatureHalo = ghostCellValues(mesh, K.internalVector());
    const auto neighbourCurvature = curvatureHalo.view();
    const auto boundaryOwner = mesh.boundaryMesh().faceOwners().view();
    const localIdx nBoundaryFaces = mesh.nBoundaryFaces();
    auto boundaryCurvature = K.boundaryData().value().view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, nBoundaryFaces + mesh.nProcBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            boundaryCurvature[bf] = bf < nBoundaryFaces ? curvature[boundaryOwner[bf]]
                                                        : neighbourCurvature[bf - nBoundaryFaces];
        },
        "vof::kBoundary"
    );
}

} // namespace NeoFOAM
