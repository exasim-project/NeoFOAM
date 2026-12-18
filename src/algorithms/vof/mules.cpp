// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstddef>
#include <optional>
#include <string>

#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"

#include "NeoFOAM/algorithms/vof/mules.hpp"
#include "detail.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;

// The internal faces followed by the processor faces, whose neighbour is a ghost cell. The
// kernels visit the processor faces after the patch faces, as OpenFOAM's processor patches follow
// the others.
localIdx nFaces(const NeoN::UnstructuredMesh& mesh)
{
    return mesh.nInternalFaces() + static_cast<localIdx>(mesh.nProcFaces());
}

// fvc::surfaceIntegrate: owner += flux, neighbour -= flux, boundary owner += flux, then / V.
// NeoN's surfaceIntegrate multiplies by 1/V, which rounds differently from OpenFOAM's division.
NeoN::Vector<scalar> integrateFlux(
    const NeoN::UnstructuredMesh& mesh,
    NeoN::View<const scalar> flux,
    NeoN::View<const scalar> bFlux
)
{
    const auto exec = mesh.exec();
    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto V = mesh.cellVolumes().view();
    NeoN::Vector<scalar> result(exec, mesh.nCells(), 0.0);
    auto res = result.view();
    NeoN::parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            Kokkos::atomic_add(&res[own[f]], flux[f]);
            Kokkos::atomic_sub(&res[nei[f]], flux[f]);
        },
        "vof::integrateInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) { Kokkos::atomic_add(&res[bOwn[bf]], bFlux[bf]); },
        "vof::integrateBoundary"
    );
    NeoN::parallelFor(
        exec,
        {mesh.nInternalFaces(), nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) { Kokkos::atomic_add(&res[own[f]], flux[f]); },
        "vof::integrateProcessor"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) { res[c] /= V[c]; },
        "vof::integrateVolume"
    );
    return result;
}

// fvPatchField::fixesValue() as OpenFOAM answers it: NeoN marks its mixed patches (inletOutlet,
// outletInlet) as not fixing the value, but OpenFOAM's are mixedFvPatchFields, whose
// fixesValue() is true.
bool fixesValueInOpenFOAM(const fvcc::VolumeBoundary<scalar>& bc)
{
    return bc.attributes().fixesValue || bc.name() == "inletOutlet" || bc.name() == "outletInlet";
}

// The VoF bounds of alpha, MULES' psiMax and psiMin.
constexpr scalar alphaMax = 1.0;
constexpr scalar alphaMin = 0.0;

// A correction flux on the internal and processor faces, and on the patch faces.
struct CorrectionFlux
{
    NeoN::View<const scalar> internal;
    NeoN::View<const scalar> boundary;
};

// Per-cell inputs of the FCT limiter: local extrema psiMaxn/psiMinn (only the neighbours and
// fixed-value boundary values, as in MULES::limiter; the cell's own value is not included) and
// the sums of the outgoing (sumPhip) and incoming (mSumPhim) correction fluxes.
struct LimiterSums
{
    NeoN::Vector<scalar> psiMaxn;
    NeoN::Vector<scalar> psiMinn;
    NeoN::Vector<scalar> sumPhip;
    NeoN::Vector<scalar> mSumPhim;
};

void addInternalExtremaAndSums(
    const fvcc::VolumeField<scalar>& psi,
    NeoN::View<const scalar> phiCorr,
    LimiterSums& sums
)
{
    const auto& mesh = psi.mesh();
    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto psiI = psi.internalVector().view();
    auto psiMaxn = sums.psiMaxn.view();
    auto psiMinn = sums.psiMinn.view();
    auto sumPhip = sums.sumPhip.view();
    auto mSumPhim = sums.mSumPhim.view();
    NeoN::parallelFor(
        psi.exec(),
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            const localIdx o = own[f];
            const localIdx n = nei[f];
            Kokkos::atomic_max(&psiMaxn[o], psiI[n]);
            Kokkos::atomic_min(&psiMinn[o], psiI[n]);
            Kokkos::atomic_max(&psiMaxn[n], psiI[o]);
            Kokkos::atomic_min(&psiMinn[n], psiI[o]);
            const scalar pc = phiCorr[f];
            if (pc > 0.0)
            {
                Kokkos::atomic_add(&sumPhip[o], pc);
                Kokkos::atomic_add(&mSumPhim[n], pc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumPhim[o], pc);
                Kokkos::atomic_sub(&sumPhip[n], pc);
            }
        },
        "mules::sumsInternal"
    );
}

void widenFixedValueExtrema(const fvcc::VolumeField<scalar>& psi, LimiterSums& sums)
{
    const auto bOwn = psi.mesh().boundaryMesh().faceOwners().view();
    const auto psiB = psi.boundaryData().value().view();
    auto psiMaxn = sums.psiMaxn.view();
    auto psiMinn = sums.psiMinn.view();
    const auto bcs = psi.boundaryConditions();
    for (std::size_t patchi = 0; patchi < bcs.size(); ++patchi)
    {
        const auto [start, end] = psi.boundaryData().range(static_cast<localIdx>(patchi));
        if (start == end)
        {
            continue;
        }
        if (!fixesValueInOpenFOAM(bcs[patchi]))
        {
            continue;
        }
        NeoN::parallelFor(
            psi.exec(),
            {start, end},
            NEON_LAMBDA(const localIdx bf) {
                Kokkos::atomic_max(&psiMaxn[bOwn[bf]], psiB[bf]);
                Kokkos::atomic_min(&psiMinn[bOwn[bf]], psiB[bf]);
            },
            "mules::fixedValueExtrema"
        );
    }
}

// MULES widens the extrema of a cell on a coupled patch by the patchNeighbourField of psi.
void widenProcessorExtrema(const fvcc::VolumeField<scalar>& psi, LimiterSums& sums)
{
    const auto& mesh = psi.mesh();
    NeoN::requireGhostCells(psi, NeoN::ghostFaceAddressing(mesh));
    const auto [own, nei, psiI] =
        NeoN::views(mesh.faceOwners(), mesh.faceNeighbors(), psi.internalVector());
    auto psiMaxn = sums.psiMaxn.view();
    auto psiMinn = sums.psiMinn.view();
    NeoN::parallelFor(
        psi.exec(),
        {mesh.nInternalFaces(), nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) {
            Kokkos::atomic_max(&psiMaxn[own[f]], psiI[nei[f]]);
            Kokkos::atomic_min(&psiMinn[own[f]], psiI[nei[f]]);
        },
        "mules::processorExtrema"
    );
}

void addBoundarySums(
    const NeoN::UnstructuredMesh& mesh,
    const CorrectionFlux& phiCorr,
    LimiterSums& sums
)
{
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto own = mesh.faceOwners().view();
    const auto pcI = phiCorr.internal;
    const auto bPhiCorr = phiCorr.boundary;
    auto sumPhip = sums.sumPhip.view();
    auto mSumPhim = sums.mSumPhim.view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const scalar pc = bPhiCorr[bf];
            if (pc > 0.0)
            {
                Kokkos::atomic_add(&sumPhip[bOwn[bf]], pc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumPhim[bOwn[bf]], pc);
            }
        },
        "mules::sumsBoundary"
    );
    NeoN::parallelFor(
        mesh.exec(),
        {mesh.nInternalFaces(), nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) {
            const scalar pc = pcI[f];
            if (pc > 0.0)
            {
                Kokkos::atomic_add(&sumPhip[own[f]], pc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumPhim[own[f]], pc);
            }
        },
        "mules::sumsProcessor"
    );
}

LimiterSums limiterSums(const fvcc::VolumeField<scalar>& psi, const CorrectionFlux& phiCorr)
{
    const auto exec = psi.exec();
    const auto nCells = psi.mesh().nCells();
    LimiterSums sums {
        NeoN::Vector<scalar>(exec, nCells, alphaMin),
        NeoN::Vector<scalar>(exec, nCells, alphaMax),
        NeoN::Vector<scalar>(exec, nCells, 0.0),
        NeoN::Vector<scalar>(exec, nCells, 0.0)
    };
    addInternalExtremaAndSums(psi, phiCorr.internal, sums);
    widenFixedValueExtrema(psi, sums);
    widenProcessorExtrema(psi, sums);
    addBoundarySums(psi.mesh(), phiCorr, sums);
    return sums;
}

struct Lambdas
{
    NeoN::Vector<scalar> internal;
    NeoN::Vector<scalar> boundary;
};

// The per-iteration sums of the limited correction flux, sumlPhip and mSumlPhim; cellLambdas
// overwrites them with lambdam and lambdap, as MULES reuses the arrays.
struct LimitedSums
{
    NeoN::Vector<scalar> sumlPhip;
    NeoN::Vector<scalar> mSumlPhim;
};

void sumLimitedFlux(
    const NeoN::UnstructuredMesh& mesh,
    const CorrectionFlux& phiCorr,
    const Lambdas& lambdas,
    LimitedSums& suml
)
{
    const auto exec = mesh.exec();
    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto pc = phiCorr.internal;
    const auto bPc = phiCorr.boundary;
    const auto lambda = lambdas.internal.view();
    const auto bLambda = lambdas.boundary.view();
    auto sumlPhip = suml.sumlPhip.view();
    auto mSumlPhim = suml.mSumlPhim.view();
    // A local kernel, not NeoN::fill: an nvcc extended lambda instantiated from a NeoN
    // header template here can resolve to a foreign copy and call a null slot (#410).
    NeoN::parallelFor(
        exec,
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            sumlPhip[c] = 0.0;
            mSumlPhim[c] = 0.0;
        },
        "mules::zeroSuml"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            const scalar lpc = lambda[f] * pc[f];
            if (lpc > 0.0)
            {
                Kokkos::atomic_add(&sumlPhip[own[f]], lpc);
                Kokkos::atomic_add(&mSumlPhim[nei[f]], lpc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumlPhim[own[f]], lpc);
                Kokkos::atomic_sub(&sumlPhip[nei[f]], lpc);
            }
        },
        "mules::sumlInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const scalar lpc = bLambda[bf] * bPc[bf];
            if (lpc > 0.0)
            {
                Kokkos::atomic_add(&sumlPhip[bOwn[bf]], lpc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumlPhim[bOwn[bf]], lpc);
            }
        },
        "mules::sumlBoundary"
    );
    NeoN::parallelFor(
        exec,
        {mesh.nInternalFaces(), nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) {
            const scalar lpc = lambda[f] * pc[f];
            if (lpc > 0.0)
            {
                Kokkos::atomic_add(&sumlPhip[own[f]], lpc);
            }
            else
            {
                Kokkos::atomic_sub(&mSumlPhim[own[f]], lpc);
            }
        },
        "mules::sumlProcessor"
    );
}

void cellLambdas(const NeoN::UnstructuredMesh& mesh, const LimiterSums& sums, LimitedSums& suml)
{
    const auto psiMaxn = sums.psiMaxn.view();
    const auto psiMinn = sums.psiMinn.view();
    const auto sumPhip = sums.sumPhip.view();
    const auto mSumPhim = sums.mSumPhim.view();
    auto sumlPhip = suml.sumlPhip.view();
    auto mSumlPhim = suml.mSumlPhim.view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            sumlPhip[c] = Kokkos::max(
                Kokkos::min((sumlPhip[c] + psiMaxn[c]) / (mSumPhim[c] + rootVSmall), 1.0),
                0.0
            );
            mSumlPhim[c] = Kokkos::max(
                Kokkos::min((mSumlPhim[c] + psiMinn[c]) / (sumPhip[c] + rootVSmall), 1.0),
                0.0
            );
        },
        "mules::lambdaCells"
    );
}

void limitInternalFaces(
    const NeoN::UnstructuredMesh& mesh,
    NeoN::View<const scalar> phiCorr,
    const LimitedSums& cellLambda,
    Lambdas& lambdas
)
{
    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto lambdam = cellLambda.sumlPhip.view();
    const auto lambdap = cellLambda.mSumlPhim.view();
    auto lambda = lambdas.internal.view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            if (phiCorr[f] > 0.0)
            {
                lambda[f] = Kokkos::min(lambda[f], Kokkos::min(lambdap[own[f]], lambdam[nei[f]]));
            }
            else
            {
                lambda[f] = Kokkos::min(lambda[f], Kokkos::min(lambdam[own[f]], lambdap[nei[f]]));
            }
        },
        "mules::lambdaInternal"
    );
}

// limiterCorr limits the outlet faces, bOutletPhi + bPhiCorr > SMALL^2, by their owner cell.
void limitOutletFaces(
    const NeoN::UnstructuredMesh& mesh,
    NeoN::View<const scalar> bPhiCorr,
    NeoN::View<const scalar> bOutletPhi,
    const LimitedSums& cellLambda,
    Lambdas& lambdas
)
{
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto lambdam = cellLambda.sumlPhip.view();
    const auto lambdap = cellLambda.mSumlPhim.view();
    auto bLambda = lambdas.boundary.view();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            if (bOutletPhi[bf] + bPhiCorr[bf] > small * small)
            {
                const scalar ownerLambda =
                    (bPhiCorr[bf] > 0.0) ? lambdap[bOwn[bf]] : lambdam[bOwn[bf]];
                bLambda[bf] = Kokkos::min(bLambda[bf], ownerLambda);
            }
        },
        "mules::lambdaOutlets"
    );
}

// MULES limits a coupled face by its owner cell, then syncFaceList takes the smaller lambda of
// the two ranks sharing the face.
void limitProcessorFaces(
    const NeoN::UnstructuredMesh& mesh,
    NeoN::View<const scalar> phiCorr,
    const LimitedSums& cellLambda,
    Lambdas& lambdas
)
{
    const localIdx nInternal = mesh.nInternalFaces();
    const auto nProc = static_cast<localIdx>(mesh.nProcFaces());
    const std::pair<localIdx, localIdx> procFaces {nInternal, nInternal + nProc};
    const auto own = mesh.faceOwners().view();
    const auto lambdam = cellLambda.sumlPhip.view();
    const auto lambdap = cellLambda.mSumlPhim.view();
    auto lambda = lambdas.internal.view();
    NeoN::parallelFor(
        mesh.exec(),
        procFaces,
        NEON_LAMBDA(const localIdx f) {
            const scalar ownerLambda = (phiCorr[f] > 0.0) ? lambdap[own[f]] : lambdam[own[f]];
            lambda[f] = Kokkos::min(lambda[f], ownerLambda);
        },
        "mules::lambdaProcessor"
    );
    NeoN::HaloExchange<scalar> exchange(mesh.exec());
#ifdef NF_WITH_MPI_SUPPORT
    exchange.start(NeoN::faceHaloMap(mesh), lambda.subview(nInternal, nProc));
#endif
    const auto neighbourLambda = exchange.halo().view();
    NeoN::parallelFor(
        mesh.exec(),
        procFaces,
        NEON_LAMBDA(const localIdx f) {
            lambda[f] = Kokkos::min(lambda[f], neighbourLambda[f - nInternal]);
        },
        "mules::lambdaProcessorSync"
    );
}

// The nLimiterIter sweep of MULES::limiter / limiterCorr. psiMaxn/psiMinn are the bound
// right-hand sides (already multiplied by V/deltaT). Patch lambda stays 1 (non-coupled
// patches) unless @p bOutletPhi is non-empty: then the outlet faces are limited too.
Lambdas fctLambda(
    const NeoN::UnstructuredMesh& mesh,
    const CorrectionFlux& phiCorr,
    NeoN::View<const scalar> bOutletPhi,
    const LimiterSums& sums,
    int nLimiterIter
)
{
    const auto exec = mesh.exec();
    Lambdas lambdas {
        NeoN::Vector<scalar>(exec, nFaces(mesh), 1.0),
        NeoN::Vector<scalar>(exec, mesh.nBoundaryFaces(), 1.0)
    };
    LimitedSums suml {
        NeoN::Vector<scalar>(exec, mesh.nCells(), 0.0),
        NeoN::Vector<scalar>(exec, mesh.nCells(), 0.0)
    };
    for (int j = 0; j < nLimiterIter; ++j)
    {
        sumLimitedFlux(mesh, phiCorr, lambdas, suml);
        cellLambdas(mesh, sums, suml);
        limitInternalFaces(mesh, phiCorr.internal, suml, lambdas);
        if (bOutletPhi.size() > 0)
        {
            limitOutletFaces(mesh, phiCorr.boundary, bOutletPhi, suml, lambdas);
        }
        limitProcessorFaces(mesh, phiCorr.internal, suml, lambdas);
    }
    return lambdas;
}

} // namespace

void mulesExplicitSolve(
    fvcc::VolumeField<scalar>& alpha,
    const fvcc::VolumeField<scalar>& alphaOld,
    const fvcc::SurfaceField<scalar>& phi,
    fvcc::SurfaceField<scalar>& alphaPhi,
    const MulesControls& controls
)
{
    const auto& mesh = alpha.mesh();
    const auto exec = alpha.exec();
    const auto nCells = mesh.nCells();
    const auto nInt = mesh.nInternalFaces();
    const scalar rDeltaT = 1.0 / controls.deltaT;

    correctBoundaryConditionsWithFlux(alpha, phi);

    const auto own = mesh.faceOwners().view();
    const auto nei = mesh.faceNeighbors().view();
    const auto bOwn = mesh.boundaryMesh().faceOwners().view();
    const auto V = mesh.cellVolumes().view();
    // MULES uses psi (the current corrector's alpha) for phiBD and the local extrema, and psi0
    // (psi.oldTime()) for the bound right-hand sides and the update.
    auto a = alpha.internalVector().view();
    const auto a0 = alphaOld.internalVector().view();
    auto ap = alphaPhi.internalVector().view();
    auto apB = alphaPhi.boundaryData().value().view();
    const auto phiI = phi.internalVector().view();

    // MULES::limit: phiBD = upwind flux; on non-coupled patches phiBD = alphaPhi, so the
    // boundary correction flux is zero there.
    // the internal and processor faces
    NeoN::Vector<scalar> phiBDVec(exec, nFaces(mesh), 0.0);
    NeoN::Vector<scalar> phiCorrVec(exec, nFaces(mesh), 0.0);
    auto phiBD = phiBDVec.view();
    auto phiCorr = phiCorrVec.view();
    NeoN::parallelFor(
        exec,
        {0, nInt},
        NEON_LAMBDA(const localIdx f) {
            const scalar w = (phiI[f] >= 0.0) ? 1.0 : 0.0;
            phiBD[f] = phiI[f] * faceValue(w, a[own[f]], a[nei[f]]);
            phiCorr[f] = ap[f] - phiBD[f];
        },
        "mules::phiBD"
    );

    const localIdx nBoundaryFaces = mesh.nBoundaryFaces();
    NeoN::Vector<scalar> bPhiBDVec(exec, nBoundaryFaces, 0.0);
    NeoN::Vector<scalar> bPhiCorrVec(exec, nBoundaryFaces, 0.0);
    auto bPhiBD = bPhiBDVec.view();
    auto bPhiCorr = bPhiCorrVec.view();
    NeoN::parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bf) {
            bPhiBD[bf] = apB[bf];
            bPhiCorr[bf] = apB[bf] - bPhiBD[bf];
        },
        "mules::phiBDBoundary"
    );
    // a processor face takes the upwind value with the ghost cell like a coupled patch
    NeoN::requireGhostCells(alpha, NeoN::ghostFaceAddressing(mesh));
    NeoN::parallelFor(
        exec,
        {nInt, nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) {
            const scalar w = (phiI[f] >= 0.0) ? 1.0 : 0.0;
            phiBD[f] = phiI[f] * coupledFaceValue(w, a[own[f]], a[nei[f]]);
            phiCorr[f] = ap[f] - phiBD[f];
        },
        "mules::phiBDProcessor"
    );

    const CorrectionFlux correction {phiCorr, bPhiCorr};
    LimiterSums sums = limiterSums(alpha, correction);

    NeoN::Vector<scalar> sumPhiBDVec(exec, nCells, 0.0);
    auto sumPhiBD = sumPhiBDVec.view();
    NeoN::parallelFor(
        exec,
        {0, nInt},
        NEON_LAMBDA(const localIdx f) {
            Kokkos::atomic_add(&sumPhiBD[own[f]], phiBD[f]);
            Kokkos::atomic_sub(&sumPhiBD[nei[f]], phiBD[f]);
        },
        "mules::sumPhiBDInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, nBoundaryFaces},
        NEON_LAMBDA(const localIdx bf) { Kokkos::atomic_add(&sumPhiBD[bOwn[bf]], bPhiBD[bf]); },
        "mules::sumPhiBDBoundary"
    );
    NeoN::parallelFor(
        exec,
        {nInt, nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) { Kokkos::atomic_add(&sumPhiBD[own[f]], phiBD[f]); },
        "mules::sumPhiBDProcessor"
    );

    auto psiMaxn = sums.psiMaxn.view();
    auto psiMinn = sums.psiMinn.view();
    NeoN::parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx c) {
            const scalar mx = Kokkos::min(psiMaxn[c], scalar {alphaMax});
            const scalar mn = Kokkos::max(psiMinn[c], scalar {alphaMin});
            psiMaxn[c] = V[c] * (rDeltaT * mx - rDeltaT * a0[c]) + sumPhiBD[c];
            psiMinn[c] = V[c] * (rDeltaT * a0[c] - rDeltaT * mn) - sumPhiBD[c];
        },
        "mules::boundRHS"
    );

    Lambdas lambdas =
        fctLambda(mesh, correction, NeoN::View<const scalar> {}, sums, controls.nLimiterIter);
    const auto lambda = lambdas.internal.view();

    // the internal and processor faces; the patch faces keep alphaPhi: their phiCorr is zero and
    // lambda one
    NeoN::parallelFor(
        exec,
        {0, nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) { ap[f] = phiBD[f] + lambda[f] * phiCorr[f]; },
        "mules::applyLimiter"
    );

    // MULES::explicitSolve: psi = (psi0*rDeltaT - surfaceIntegrate(alphaPhi))/rDeltaT.
    NeoN::Vector<scalar> divVec = integrateFlux(mesh, ap, apB);
    const auto div = divVec.view();
    NeoN::parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx c) { a[c] = (a0[c] * rDeltaT - div[c]) / rDeltaT; },
        "mules::update"
    );
    correctBoundaryConditionsWithFlux(alpha, phi);
}

void mulesCorrect(
    fvcc::VolumeField<scalar>& alpha,
    const fvcc::SurfaceField<scalar>& phi,
    fvcc::SurfaceField<scalar>& phiCorr,
    const MulesControls& controls,
    scalar relaxOld
)
{
    const auto& mesh = alpha.mesh();
    const auto exec = alpha.exec();
    const auto nCells = mesh.nCells();
    const scalar rDeltaT = 1.0 / controls.deltaT;

    std::optional<NeoN::Vector<scalar>> alphaPre;
    if (relaxOld != 0.0)
    {
        alphaPre.emplace(alpha.internalVector());
    }

    const auto V = mesh.cellVolumes().view();
    auto a = alpha.internalVector().view();
    auto pc = phiCorr.internalVector().view();
    auto pcB = phiCorr.boundaryData().value().view();

    const CorrectionFlux correction {pc, pcB};
    LimiterSums sums = limiterSums(alpha, correction);
    auto psiMaxn = sums.psiMaxn.view();
    auto psiMinn = sums.psiMinn.view();
    NeoN::parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx c) {
            const scalar mx = Kokkos::min(psiMaxn[c], scalar {alphaMax});
            const scalar mn = Kokkos::max(psiMinn[c], scalar {alphaMin});
            psiMaxn[c] = V[c] * (rDeltaT * mx - a[c] * rDeltaT);
            psiMinn[c] = V[c] * (-(rDeltaT * mn) + a[c] * rDeltaT);
        },
        "mulesCorr::boundRHS"
    );

    Lambdas lambdas =
        fctLambda(mesh, correction, phi.boundaryData().value().view(), sums, controls.nLimiterIter);
    const auto lambda = lambdas.internal.view();
    const auto bLambda = lambdas.boundary.view();
    NeoN::parallelFor(
        exec,
        {0, nFaces(mesh)},
        NEON_LAMBDA(const localIdx f) { pc[f] *= lambda[f]; },
        "mulesCorr::lambdaInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) { pcB[bf] *= bLambda[bf]; },
        "mulesCorr::lambdaBoundary"
    );

    // MULES::correct: psi = (psi*rDeltaT - surfaceIntegrate(phiCorr))/rDeltaT.
    NeoN::Vector<scalar> divVec = integrateFlux(mesh, pc, pcB);
    const auto div = divVec.view();
    NeoN::parallelFor(
        exec,
        {0, nCells},
        NEON_LAMBDA(const localIdx c) { a[c] = (a[c] * rDeltaT - div[c]) / rDeltaT; },
        "mulesCorr::apply"
    );

    if (alphaPre)
    {
        const auto pre = alphaPre->view();
        const scalar w = relaxOld;
        NeoN::parallelFor(
            exec,
            {0, nCells},
            NEON_LAMBDA(const localIdx c) { a[c] = (1.0 - w) * a[c] + w * pre[c]; },
            "mulesCorr::underRelax"
        );
    }
}

void correctBoundaryConditionsWithFlux(
    fvcc::VolumeField<scalar>& alpha,
    const fvcc::SurfaceField<scalar>& phi
)
{
    fvcc::BoundaryContext ctx;
    ctx.insert("phi", phi);
    alpha.correctBoundaryConditions(ctx);
}

} // namespace NeoFOAM
