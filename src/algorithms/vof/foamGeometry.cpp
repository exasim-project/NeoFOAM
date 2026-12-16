// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cmath>
#include <stdexcept>
#include <memory>
#include <numeric>
#include <vector>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"

#include "NeoFOAM/auxiliary/readers.hpp"
#include "detail.hpp"
#include "foamGeometry.hpp"

#include "processorFvPatch.H"
#include "surfaceFields.H"
#include "volFields.H"

namespace NeoFOAM
{

using NeoN::localIdx;
using NeoN::scalar;

namespace
{

} // namespace

const FoamGeometry& foamGeometry(RunTime& rt, const NeoN::UnstructuredMesh& mesh)
{
    if (&mesh != &rt.nfMesh)
    {
        throw std::invalid_argument("VoF: the field lives on another mesh than the runtime");
    }
    auto& db = rt.nfMesh.stencilDB();
    if (!db.contains("FoamGeometry"))
    {
        const Foam::vectorField& centres = rt.mesh.C();
        const Foam::labelUList& owner = rt.mesh.owner();
        const Foam::labelUList& neighbour = rt.mesh.neighbour();
        Foam::vectorField delta(owner.size());
        forAll(delta, f)
        {
            delta[f] = centres[neighbour[f]] - centres[owner[f]];
        }
        // processorFvPatch::delta, the owner-to-neighbour vector of a processor face
        for (const auto& patch : rt.mesh.boundary())
        {
            if (Foam::isA<Foam::processorFvPatch>(patch))
            {
                delta.append(patch.delta());
            }
        }
        db.insert(
            "FoamGeometry",
            std::make_shared<FoamGeometry>(FoamGeometry {
                fromFoamField(rt.exec, withProcessorFaces(rt.mesh.weights())),
                fromFoamField(rt.exec, delta),
                fromFoamField(rt.exec, withProcessorFaces(rt.mesh.nonOrthDeltaCoeffs())),
                fromFoamField(rt.exec, withProcessorFaces(rt.mesh.nonOrthCorrectionVectors())),
                1e-8 / std::cbrt(Foam::gAverage(rt.mesh.V()))
            })
        );
    }
    return *db.get<std::shared_ptr<FoamGeometry>>("FoamGeometry");
}

const CellFaces& cellFaces(const NeoN::UnstructuredMesh& mesh)
{
    auto& db = mesh.stencilDB();
    if (!db.contains("VofCellFaces"))
    {
        const auto ownHost = mesh.faceOwners().copyToHost();
        const auto neiHost = mesh.faceNeighbors().copyToHost();
        const auto bOwnHost = mesh.boundaryMesh().faceOwners().copyToHost();
        const auto own = ownHost.view();
        const auto nei = neiHost.view();
        const auto bOwn = bOwnHost.view();
        const localIdx nInternal = mesh.nInternalFaces();
        const auto nProc = static_cast<localIdx>(mesh.nProcFaces());
        const auto nBoundary = static_cast<localIdx>(bOwn.size());

        std::vector<localIdx> offsets(static_cast<std::size_t>(mesh.nCells()) + 1, 0);
        for (localIdx f = 0; f < nInternal; ++f)
        {
            ++offsets[own[f] + 1];
            ++offsets[nei[f] + 1];
        }
        for (localIdx bf = 0; bf < nBoundary; ++bf)
        {
            ++offsets[bOwn[bf] + 1];
        }
        for (localIdx f = nInternal; f < nInternal + nProc; ++f)
        {
            ++offsets[own[f] + 1];
        }
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());

        // the processor faces after the physical ones, as OpenFOAM's processor patches follow the
        // others
        std::vector<localIdx> next(offsets.begin(), offsets.end() - 1);
        std::vector<localIdx> faces(offsets.back());
        for (localIdx f = 0; f < nInternal; ++f)
        {
            faces[next[own[f]]++] = f;
            faces[next[nei[f]]++] = f;
        }
        for (localIdx bf = 0; bf < nBoundary; ++bf)
        {
            faces[next[bOwn[bf]]++] = nInternal + nProc + bf;
        }
        for (localIdx f = nInternal; f < nInternal + nProc; ++f)
        {
            faces[next[own[f]]++] = f;
        }
        db.insert(
            "VofCellFaces",
            std::make_shared<CellFaces>(CellFaces {
                NeoN::Vector<localIdx>(mesh.exec(), offsets),
                NeoN::Vector<localIdx>(mesh.exec(), faces)
            })
        );
    }
    return *db.get<std::shared_ptr<CellFaces>>("VofCellFaces");
}

NeoN::Vector<NeoN::Vec3>
gaussLinearGrad(const nnfvcc::VolumeField<scalar>& psi, NeoN::View<const scalar> weights)
{
    const auto& mesh = psi.mesh();
    const auto exec = psi.exec();
    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto sf = mesh.faceNormals().view();
    const auto bSf = mesh.boundaryMesh().faceNormals().view();
    const auto V = mesh.cellVolumes().view();
    const auto psiI = psi.internalVector().view();
    const auto psiB = psi.boundaryData().value().view();
    const localIdx nInternal = mesh.nInternalFaces();
    const auto nProc = static_cast<localIdx>(mesh.nProcFaces());
    if (nProc > 0)
    {
        NeoN::requireGhostCells(psi, NeoN::ghostFaceAddressing(mesh));
    }

    // the owned cells, then the ghost cells
    NeoN::Vector<NeoN::Vec3> grad(
        exec,
        mesh.nCells() + mesh.nGhostCells(),
        NeoN::Vec3(0.0, 0.0, 0.0)
    );
    auto g = grad.view();
    NeoN::parallelFor(
        exec,
        {0, nInternal},
        NEON_LAMBDA(const localIdx f) {
            const NeoN::Vec3 sfPsi = sf[f] * faceValue(weights[f], psiI[own[f]], psiI[nei[f]]);
            for (int i = 0; i < 3; ++i)
            {
                Kokkos::atomic_add(&g[own[f]][i], sfPsi[i]);
                Kokkos::atomic_sub(&g[nei[f]][i], sfPsi[i]);
            }
        },
        "vof::gradInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const NeoN::Vec3 sfPsi = bSf[bf] * psiB[bf];
            for (int i = 0; i < 3; ++i)
            {
                Kokkos::atomic_add(&g[bOwn[bf]][i], sfPsi[i]);
            }
        },
        "vof::gradBoundary"
    );
    // the processor faces after the patch faces, as OpenFOAM's processor patches follow the
    // others; their neighbour is the ghost cell
    NeoN::parallelFor(
        exec,
        {nInternal, nInternal + nProc},
        NEON_LAMBDA(const localIdx f) {
            const NeoN::Vec3 sfPsi =
                sf[f] * coupledFaceValue(weights[f], psiI[own[f]], psiI[nei[f]]);
            for (int i = 0; i < 3; ++i)
            {
                Kokkos::atomic_add(&g[own[f]][i], sfPsi[i]);
            }
        },
        "vof::gradProcessor"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) { g[c] = g[c] / V[c]; },
        "vof::gradVolume"
    );
    exchangeGhostTail(mesh, grad);
    return grad;
}

} // namespace NeoFOAM
