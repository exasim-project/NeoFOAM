// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstddef>

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/fields/ghostCells.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/boundaryContext.hpp"
#include "NeoN/finiteVolume/cellCentred/interpolation/upwind.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/surfaceIntegrate.hpp"

#include "NeoFOAM/algorithms/vof/mules.hpp"
#include "NeoFOAM/auxiliary/fieldAlgebra.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;
using ScalarVector = NeoN::Vector<scalar>;

// The per-cell vectors have entries for the ghost cells too, so the face loops treat a processor
// face like an internal face. What they add up in a ghost cell is incomplete and never read.

// OpenFOAM doubleScalar constants (doubleScalar.H).
constexpr scalar rootVSmall = 1.0e-150;
constexpr scalar small = 1.0e-15;

// The bounds of alpha, MULES' psiMax and psiMin.
constexpr scalar alphaMax = 1.0;
constexpr scalar alphaMin = 0.0;

// A per-cell quantity of the alpha entering and of the alpha leaving the cell.
struct InOut
{
    ScalarVector in;
    ScalarVector out;

    explicit InOut(const NeoN::UnstructuredMesh& mesh)
        : in(mesh.exec(), mesh.nCells() + mesh.nGhostCells())
        , out(mesh.exec(), mesh.nCells() + mesh.nGhostCells())
    {}
};

void correctBoundaryConditions(
    fvcc::VolumeField<scalar>& alpha,
    const fvcc::SurfaceField<scalar>& phi
)
{
    fvcc::BoundaryContext ctx;
    ctx.insert("phi", phi);
    alpha.correctBoundaryConditions(ctx);
}

// fvc::flux(phi, alpha, "Gauss upwind"), MULES' bounded donor flux.
void upwindFlux(
    const fvcc::VolumeField<scalar>& alpha,
    const fvcc::SurfaceField<scalar>& phi,
    fvcc::SurfaceField<scalar>& flux
)
{
    fvcc::Upwind<scalar>(alpha.exec(), alpha.mesh(), {}).interpolate(phi, alpha, flux);
    flux.internalVector() *= phi.internalVector();
    flux.boundaryData().value() *= phi.boundaryData().value();
}

// The explicit Euler step alpha = alphaOld - deltaT*surfaceIntegrate(flux).
void advance(
    const ScalarVector& alphaOld,
    const fvcc::SurfaceField<scalar>& flux,
    scalar deltaT,
    ScalarVector& alpha
)
{
    ScalarVector divergence(alpha.exec(), alpha.size(), 0.0);
    fvcc::SurfaceIntegrate<scalar>(flux).explicitOperation(divergence);
    linearCombination(1.0, alphaOld, -deltaT, divergence, alpha);
}

// fvPatchField::fixesValue() as OpenFOAM answers it: NeoN marks its mixed patches (inletOutlet,
// outletInlet) as not fixing the value, but OpenFOAM's are mixedFvPatchFields, whose
// fixesValue() is true.
bool fixesValueInOpenFOAM(const fvcc::VolumeBoundary<scalar>& bc)
{
    return bc.attributes().fixesValue || bc.name() == "inletOutlet" || bc.name() == "outletInlet";
}

struct Extrema
{
    ScalarVector max;
    ScalarVector min;
};

// MULES' local extrema over the neighbours and the fixed boundary values; the cell's own value is
// not included.
Extrema localExtrema(const fvcc::VolumeField<scalar>& alpha)
{
    fvcc::requireGhostCells(alpha);
    const auto& mesh = alpha.mesh();
    Extrema extrema {
        ScalarVector(mesh.exec(), alpha.size(), alphaMin),
        ScalarVector(mesh.exec(), alpha.size(), alphaMax)
    };
    const auto [own, nei, bOwn, a, aB] = NeoN::views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.boundaryMesh().faceOwners(),
        alpha.internalVector(),
        alpha.boundaryData().value()
    );
    auto [highest, lowest] = NeoN::views(extrema.max, extrema.min);
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx f) {
            Kokkos::atomic_max(&highest[own[f]], a[nei[f]]);
            Kokkos::atomic_min(&lowest[own[f]], a[nei[f]]);
            Kokkos::atomic_max(&highest[nei[f]], a[own[f]]);
            Kokkos::atomic_min(&lowest[nei[f]], a[own[f]]);
        },
        "mules::extremaInternal"
    );
    const auto& bcs = alpha.boundaryConditions();
    for (std::size_t patchi = 0; patchi < bcs.size(); ++patchi)
    {
        if (!fixesValueInOpenFOAM(bcs[patchi]))
        {
            continue;
        }
        NeoN::parallelFor(
            mesh.exec(),
            alpha.boundaryData().range(static_cast<localIdx>(patchi)),
            NEON_LAMBDA(const localIdx bf) {
                Kokkos::atomic_max(&highest[bOwn[bf]], aB[bf]);
                Kokkos::atomic_min(&lowest[bOwn[bf]], aB[bf]);
            },
            "mules::extremaFixedValue"
        );
    }
    return extrema;
}

// The alpha flux a cell holding @p alphaStart can still take up (in) or give off (out) before it
// leaves the local extrema of @p alpha, clipped to [0, 1].
InOut fluxCapacity(
    const fvcc::VolumeField<scalar>& alpha,
    const ScalarVector& alphaStart,
    scalar deltaT
)
{
    const auto& mesh = alpha.mesh();
    const Extrema extrema = localExtrema(alpha);
    const auto [V, a, highest, lowest] =
        NeoN::views(mesh.cellVolumes(), alphaStart, extrema.max, extrema.min);
    InOut capacity(mesh);
    auto [in, out] = NeoN::views(capacity.in, capacity.out);
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            in[c] = V[c] / deltaT * (Kokkos::min(highest[c], scalar {alphaMax}) - a[c]);
            out[c] = V[c] / deltaT * (a[c] - Kokkos::max(lowest[c], scalar {alphaMin}));
        },
        "mules::fluxCapacity"
    );
    return capacity;
}

void sumLimitedFlux(
    const fvcc::SurfaceField<scalar>& flux,
    const fvcc::SurfaceField<scalar>& lambda,
    InOut& sums
)
{
    const auto& mesh = flux.mesh();
    const auto [own, nei, bOwn, pc, pcB, l, lB] = NeoN::views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.boundaryMesh().faceOwners(),
        flux.internalVector(),
        flux.boundaryData().value(),
        lambda.internalVector(),
        lambda.boundaryData().value()
    );
    NeoN::fill(sums.in, 0.0);
    NeoN::fill(sums.out, 0.0);
    auto [in, out] = NeoN::views(sums.in, sums.out);
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx f) {
            const scalar limited = l[f] * pc[f];
            const bool leavesOwner = limited > 0.0;
            Kokkos::atomic_add(&out[leavesOwner ? own[f] : nei[f]], Kokkos::fabs(limited));
            Kokkos::atomic_add(&in[leavesOwner ? nei[f] : own[f]], Kokkos::fabs(limited));
        },
        "mules::sumInternal"
    );
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const scalar limited = lB[bf] * pcB[bf];
            Kokkos::atomic_add(
                limited > 0.0 ? &out[bOwn[bf]] : &in[bOwn[bf]],
                Kokkos::fabs(limited)
            );
        },
        "mules::sumBoundary"
    );
}

KOKKOS_INLINE_FUNCTION scalar clampFraction(scalar value)
{
    return Kokkos::max(Kokkos::min(value, scalar(1)), scalar(0));
}

// The fraction of its full correction fluxes each cell accepts: what enters may use the capacity
// and, in addition, what the limited fluxes take out, and the other way round.
void updateCellLimits(
    const NeoN::UnstructuredMesh& mesh,
    const InOut& capacity,
    const InOut& full,
    const InOut& limited,
    InOut& limits
)
{
    const auto [capacityIn, capacityOut, fullIn, fullOut, limitedIn, limitedOut] =
        NeoN::views(capacity.in, capacity.out, full.in, full.out, limited.in, limited.out);
    auto [in, out] = NeoN::views(limits.in, limits.out);
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            in[c] = clampFraction((limitedOut[c] + capacityIn[c]) / (fullIn[c] + rootVSmall));
            out[c] = clampFraction((limitedIn[c] + capacityOut[c]) / (fullOut[c] + rootVSmall));
        },
        "mules::cellLimits"
    );
    NeoN::exchangeGhostCells(mesh, limits.in);
    NeoN::exchangeGhostCells(mesh, limits.out);
}

// Each face takes the smaller limit of its two cells. A boundary face is limited, by its only
// cell, where alpha flows out: phi + flux > SMALL^2 (MULES::limiterCorr).
void limitFaces(
    const InOut& limits,
    const fvcc::SurfaceField<scalar>& flux,
    const fvcc::SurfaceField<scalar>& phi,
    fvcc::SurfaceField<scalar>& lambda
)
{
    const auto& mesh = flux.mesh();
    const auto [own, nei, bOwn, in, out, pc, pcB, phiB] = NeoN::views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        mesh.boundaryMesh().faceOwners(),
        limits.in,
        limits.out,
        flux.internalVector(),
        flux.boundaryData().value(),
        phi.boundaryData().value()
    );
    auto [l, lB] = NeoN::views(lambda.internalVector(), lambda.boundaryData().value());
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nInternalAndProcFaces()},
        NEON_LAMBDA(const localIdx f) {
            const bool leavesOwner = pc[f] > 0.0;
            const scalar from = out[leavesOwner ? own[f] : nei[f]];
            const scalar to = in[leavesOwner ? nei[f] : own[f]];
            l[f] = Kokkos::min(l[f], Kokkos::min(from, to));
        },
        "mules::limitInternal"
    );
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            if (phiB[bf] + pcB[bf] > small * small)
            {
                lB[bf] = Kokkos::min(lB[bf], pcB[bf] > 0.0 ? out[bOwn[bf]] : in[bOwn[bf]]);
            }
        },
        "mules::limitOutlets"
    );
}

// The nLimiterIter sweeps of MULES::limiter and limiterCorr: scales @p flux so that no cell
// exceeds its @p capacity.
void limitFlux(
    const InOut& capacity,
    const fvcc::SurfaceField<scalar>& phi,
    int nLimiterIter,
    fvcc::SurfaceField<scalar>& flux
)
{
    const auto& mesh = flux.mesh();
    fvcc::SurfaceField<scalar> lambda(flux);
    NeoN::fill(lambda.internalVector(), 1.0);
    NeoN::fill(lambda.boundaryData().value(), 1.0);
    InOut full(mesh);
    InOut limited(mesh);
    InOut limits(mesh);
    sumLimitedFlux(flux, lambda, full);
    for (int sweep = 0; sweep < nLimiterIter; ++sweep)
    {
        sumLimitedFlux(flux, lambda, limited);
        updateCellLimits(mesh, capacity, full, limited, limits);
        limitFaces(limits, flux, phi, lambda);
    }
    flux.internalVector() *= lambda.internalVector();
    flux.boundaryData().value() *= lambda.boundaryData().value();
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
    correctBoundaryConditions(alpha, phi);

    // MULES' phiBD: the upwind flux, but alphaPhi itself on the (non-coupled) patches, whose
    // correction is therefore zero.
    fvcc::SurfaceField<scalar> phiBD(alphaPhi);
    upwindFlux(alpha, phi, phiBD);
    phiBD.boundaryData().value() = alphaPhi.boundaryData().value();

    ScalarVector upwindAlpha(alphaOld.internalVector());
    advance(alphaOld.internalVector(), phiBD, controls.deltaT, upwindAlpha);

    linearCombination(1.0, alphaPhi, -1.0, phiBD, alphaPhi);
    limitFlux(
        fluxCapacity(alpha, upwindAlpha, controls.deltaT),
        phi,
        controls.nLimiterIter,
        alphaPhi
    );
    linearCombination(1.0, phiBD, 1.0, alphaPhi, alphaPhi);

    advance(alphaOld.internalVector(), alphaPhi, controls.deltaT, alpha.internalVector());
    correctBoundaryConditions(alpha, phi);
}

void mulesCorrect(
    fvcc::VolumeField<scalar>& alpha,
    const fvcc::SurfaceField<scalar>& phi,
    fvcc::SurfaceField<scalar>& phiCorr,
    const MulesControls& controls,
    scalar relaxOld
)
{
    auto& values = alpha.internalVector();
    limitFlux(fluxCapacity(alpha, values, controls.deltaT), phi, controls.nLimiterIter, phiCorr);
    // (1 - relaxOld)*corrected + relaxOld*previous is the step with the scaled deltaT
    advance(values, phiCorr, (1.0 - relaxOld) * controls.deltaT, values);
    alpha.markGhostsStale();
}

} // namespace NeoFOAM
