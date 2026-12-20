// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cmath>
#include <memory>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/distributed/reduce.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/linear.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/surfaceIntegrate.hpp"

#include "NeoFOAM/algorithms/vof/fluxes.hpp"
#include "../meshChecks.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;

template<typename ValueType>
fvcc::SurfaceField<ValueType> linearFaceValues(const fvcc::VolumeField<ValueType>& field)
{
    return fvcc::SurfaceInterpolation<ValueType>(
               field.exec(),
               field.mesh(),
               std::make_unique<fvcc::Linear<ValueType>>(field.exec(), field.mesh())
    )
        .interpolate(field);
}

// interfaceProperties' deltaN = 1e-8/cbrt(average(V)), the same on all ranks.
scalar interfaceDeltaN(const NeoN::UnstructuredMesh& mesh)
{
    auto& cache = mesh.stencilDB();
    if (cache.contains("interfaceDeltaN"))
    {
        return cache.get<scalar>("interfaceDeltaN");
    }
    const auto V = mesh.cellVolumes().view();
    scalar volume = 0.0;
    NeoN::parallelReduce(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c, scalar& sum) { sum += V[c]; },
        volume
    );
    std::array<scalar, 2> sums {volume, static_cast<scalar>(mesh.nCells())};
    NeoN::mpi::reduce(mesh, sums, NeoN::mpi::ReduceOp::Sum);
    const scalar deltaN = 1e-8 / std::cbrt(sums[0] / sums[1]);
    cache.insert("interfaceDeltaN", deltaN);
    return deltaN;
}

void unitNormalFlux(
    const NeoN::Vector<NeoN::Vec3>& gradAlpha,
    const NeoN::Vector<NeoN::Vec3>& faceAreas,
    scalar deltaN,
    NeoN::Vector<scalar>& nHatf
)
{
    const auto [g, sf] = NeoN::views(gradAlpha, faceAreas);
    auto n = nHatf.view();
    NeoN::parallelFor(
        nHatf.exec(),
        {0, nHatf.size()},
        NEON_LAMBDA(const localIdx f) { n[f] = (g[f] / (NeoN::mag(g[f]) + deltaN)) & sf[f]; },
        "vof::unitNormalFlux"
    );
}

void addCompressionFlux(
    const NeoN::Vector<scalar>& alphaFaces,
    const NeoN::Vector<scalar>& phic,
    const NeoN::Vector<scalar>& nHatf,
    NeoN::Vector<scalar>& alphaPhi
)
{
    const auto [a, pc, n] = NeoN::views(alphaFaces, phic, nHatf);
    auto flux = alphaPhi.view();
    NeoN::parallelFor(
        alphaPhi.exec(),
        {0, alphaPhi.size()},
        NEON_LAMBDA(const localIdx f) { flux[f] += pc[f] * n[f] * (1.0 - a[f]) * a[f]; },
        "vof::addCompressionFlux"
    );
}

} // namespace

void computeNHatf(const fvcc::VolumeField<scalar>& alpha1, fvcc::SurfaceField<scalar>& nHatf)
{
    const auto& mesh = alpha1.mesh();
    auto gradAlpha = fvcc::GaussGreenGrad(alpha1.exec(), mesh).grad(alpha1);
    gradAlpha.exchangeGhostCells();
    const auto gradAlphaf = linearFaceValues(gradAlpha);
    const scalar deltaN = interfaceDeltaN(mesh);
    unitNormalFlux(gradAlphaf.internalVector(), mesh.faceNormals(), deltaN, nHatf.internalVector());
    unitNormalFlux(
        gradAlphaf.boundaryData().value(),
        mesh.boundaryMesh().faceNormals(),
        deltaN,
        nHatf.boundaryData().value()
    );
}

void interfaceCurvature(const fvcc::SurfaceField<scalar>& nHatf, fvcc::VolumeField<scalar>& K)
{
    const auto& mesh = nHatf.mesh();
    requireSameMesh(mesh, K.mesh(), "interface_curvature", "out");
    NeoN::fill(K.internalVector(), 0.0);
    fvcc::SurfaceIntegrate<scalar>(nHatf).explicitOperation(K.internalVector());
    K.internalVector() *= -1.0;
    K.exchangeGhostCells();
    const auto [own, cells] = NeoN::views(mesh.boundaryMesh().faceOwners(), K.internalVector());
    auto faces = K.boundaryData().value().view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) { faces[bf] = cells[own[bf]]; },
        "vof::curvatureBoundary"
    );
}

void interfaceCompressionVelocity(
    const fvcc::SurfaceField<scalar>& phi,
    scalar cAlpha,
    fvcc::SurfaceField<scalar>& phic
)
{
    const auto& mesh = phi.mesh();
    const auto [phiI, magSf] = NeoN::views(phi.internalVector(), mesh.faceAreas());
    auto phicI = phic.internalVector().view();
    NeoN::parallelFor(
        phi.exec(),
        {0, mesh.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx f) { phicI[f] = cAlpha * Kokkos::fabs(phiI[f] / magSf[f]); },
        "vof::compressionVelocity"
    );
    NeoN::fill(phic.boundaryData().value(), 0.0);
}

void addInterfaceCompressionFlux(
    const fvcc::VolumeField<scalar>& alpha1,
    const fvcc::SurfaceField<scalar>& phic,
    const fvcc::SurfaceField<scalar>& nHatf,
    fvcc::SurfaceField<scalar>& alphaPhi
)
{
    const auto alphaFaces = linearFaceValues(alpha1);
    addCompressionFlux(
        alphaFaces.internalVector(),
        phic.internalVector(),
        nHatf.internalVector(),
        alphaPhi.internalVector()
    );
    addCompressionFlux(
        alphaFaces.boundaryData().value(),
        phic.boundaryData().value(),
        nHatf.boundaryData().value(),
        alphaPhi.boundaryData().value()
    );
}

} // namespace NeoFOAM
