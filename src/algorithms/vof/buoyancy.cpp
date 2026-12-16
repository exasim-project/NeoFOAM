// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <stdexcept>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"

#include "NeoFOAM/algorithms/vof/buoyancy.hpp"
#include "NeoFOAM/auxiliary/gravity.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"
#include "../detail.hpp"
#include "detail.hpp"
#include "foamGeometry.hpp"

#include "Function1.H"
#include "IOdictionary.H"
#include "OSspecific.H"
#include "surfaceFields.H"
#include "volFields.H"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Vec3;

// Whether the snGradSchemes entry of psi asks for the non-orthogonal correction.
bool snGradCorrected(RunTime& rt, const std::string& name)
{
    const Foam::ITstream& scheme = rt.mesh.snGradScheme("snGrad(" + name + ")");
    // Only the two schemes interFoam cases use are implemented.
    if (scheme.size() == 1 && scheme[0].isWord())
    {
        if (scheme[0].wordToken() == "corrected")
        {
            return true;
        }
        if (scheme[0].wordToken() == "uncorrected")
        {
            return false;
        }
    }
    throw std::runtime_error(
        "snGrad(" + name + "): only the corrected and uncorrected snGrad schemes are supported"
    );
}

void requireGaussLinearGrad(RunTime& rt, const std::string& name)
{
    const Foam::ITstream& scheme = rt.mesh.gradScheme("grad(" + name + ")");
    const bool gaussLinear = scheme.size() == 2 && scheme[0].isWord() && scheme[1].isWord()
                          && scheme[0].wordToken() == "Gauss" && scheme[1].wordToken() == "linear";
    if (!gaussLinear)
    {
        throw std::runtime_error(
            "snGrad(" + name + ") corrected: the correction needs grad(" + name
            + ") under Gauss linear"
        );
    }
}

// fvc::interpolate(psi) is evaluated linearly: throw for any other interpolation scheme.
void requireLinearInterpolation(RunTime& rt, const std::string& name)
{
    const Foam::ITstream& scheme = rt.mesh.interpolationScheme("interpolate(" + name + ")");
    if (!(scheme.size() == 1 && scheme[0].isWord() && scheme[0].wordToken() == "linear"))
    {
        throw std::runtime_error(
            "interpolate(" + name + "): only the linear interpolation scheme is supported"
        );
    }
}

// The kernels below write out before they read their input faces, so out must not be an input.
void requireNotAliased(const void* input, const void* out, const std::string& what)
{
    if (input == out)
    {
        throw std::invalid_argument(what + ": out must not be an input field");
    }
}

// snGrad on the processor faces as on a coupled patch: nonOrthDeltaCoeffs*(N - P), plus the
// correction vector & lerp(grad N, grad P, w) if @p gradPsi holds the cell gradient (corrected).
void snGradProcessorFaces(
    const NeoN::UnstructuredMesh& mesh,
    const fvcc::VolumeField<scalar>& psi,
    const FoamGeometry& geometry,
    const NeoN::Vector<Vec3>& gradPsi,
    fvcc::SurfaceField<scalar>& out
)
{
    const localIdx nBoundaryFaces = mesh.nBoundaryFaces();
    const bool corrected = gradPsi.size() > 0;
    const NeoN::Vector<Vec3> gradHalo =
        corrected ? ghostCellValues(mesh, gradPsi) : NeoN::Vector<Vec3>(psi.exec(), 0);
    const auto [bOwn, bWeights, psiI, psiB, deltaCoeffs, correctionVectors] = NeoN::views(
        mesh.boundaryMesh().faceOwners(),
        mesh.boundaryMesh().weights(),
        psi.internalVector(),
        psi.boundaryData().value(),
        geometry.procNonOrthDeltaCoeffs,
        geometry.procNonOrthCorrectionVectors
    );
    const auto cellGrad = gradPsi.view();
    const auto neighbourGrad = gradHalo.view();
    auto outBoundary = out.boundaryData().value().view();
    NeoN::parallelFor(
        psi.exec(),
        {nBoundaryFaces, nBoundaryFaces + mesh.nProcBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const localIdx i = bf - nBoundaryFaces;
            const localIdx owner = bOwn[bf];
            outBoundary[bf] = deltaCoeffs[i] * (psiB[bf] - psiI[owner]);
            if (corrected)
            {
                outBoundary[bf] +=
                    correctionVectors[i]
                    & coupledFaceValue(bWeights[bf], cellGrad[owner], neighbourGrad[i]);
            }
        },
        "buoyancy::snGradProcessor"
    );
}

// fvc::snGrad(psi) into out (internal and boundary faces), rounded as OpenFOAM's schemes do.
void snGrad(RunTime& rt, const fvcc::VolumeField<scalar>& psi, fvcc::SurfaceField<scalar>& out)
{
    const auto& mesh = psi.mesh();
    const auto exec = psi.exec();
    // snGradScheme::snGrad with OpenFOAM's nonOrthDeltaCoeffs: NeoFOAM::snGrad (NeoN's
    // FaceNormalGradient) takes NeoN's delta coefficients, which round differently.
    const FoamGeometry& geometry = foamGeometry(rt, mesh);
    const auto [own, nei, deltaCoeffs, psiI] = NeoN::views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        geometry.nonOrthDeltaCoeffs,
        psi.internalVector()
    );
    auto outInternal = out.internalVector().view();
    NeoN::parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            outInternal[f] = deltaCoeffs[f] * (psiI[nei[f]] - psiI[own[f]]);
        },
        "buoyancy::snGradInternal"
    );

    // correctedSnGrad's fullGradCorrection, on the internal and processor faces: the correction
    // vectors of non-coupled boundary faces are zero.
    const bool corrected = snGradCorrected(rt, psi.name);
    NeoN::Vector<Vec3> gradPsi(exec, 0);
    if (corrected)
    {
        requireGaussLinearGrad(rt, psi.name);
        const auto weights = geometry.weights.view();
        const auto correctionVectors = geometry.nonOrthCorrectionVectors.view();
        gradPsi = gaussLinearGrad(psi, weights);
        const auto cellGrad = gradPsi.view();
        NeoN::parallelFor(
            exec,
            {0, mesh.nInternalFaces()},
            NEON_LAMBDA(const localIdx f) {
                const scalar weight = weights[f];
                const Vec3 ownerGrad = cellGrad[own[f]];
                const Vec3 neighbourGrad = cellGrad[nei[f]];
                const Vec3 faceGrad(
                    faceValue(weight, ownerGrad[0], neighbourGrad[0]),
                    faceValue(weight, ownerGrad[1], neighbourGrad[1]),
                    faceValue(weight, ownerGrad[2], neighbourGrad[2])
                );
                outInternal[f] += correctionVectors[f] & faceGrad;
            },
            "buoyancy::snGradCorrection"
        );
    }

    const auto [boundaryOwner, boundaryDeltaCoeffs, psiB, refGrad] = NeoN::views(
        mesh.boundaryMesh().faceOwners(),
        mesh.boundaryMesh().deltaCoeffs(),
        psi.boundaryData().value(),
        psi.boundaryData().refGrad()
    );
    auto outBoundary = out.boundaryData().value().view();
    const auto& bcs = psi.boundaryConditions();
    for (std::size_t patchi = 0; patchi < bcs.size(); ++patchi)
    {
        const std::string type = bcs[patchi].name();
        if (type == "processor") continue;
        // fvPatchField::snGrad, which fixedGradient patches (fixedFluxPressure among them)
        // override to return the gradient.
        const bool gradientPatch = type == "fixedGradient" || type == "fixedFluxPressure";
        NeoN::parallelFor(
            exec,
            psi.boundaryData().range(static_cast<localIdx>(patchi)),
            NEON_LAMBDA(const localIdx bf) {
                outBoundary[bf] =
                    gradientPatch ? refGrad[bf]
                                  : boundaryDeltaCoeffs[bf] * (psiB[bf] - psiI[boundaryOwner[bf]]);
            },
            "buoyancy::snGradBoundary"
        );
    }
    snGradProcessorFaces(mesh, psi, geometry, gradPsi, out);
}

// A full (non-symmetric) 3x3 tensor, as fvc::reconstruct's per-cell solve needs it.
struct FullTensor
{
    scalar xx, xy, xz, yx, yy, yz, zx, zy, zz;
};

// TensorI.H's det, in its operation order.
KOKKOS_INLINE_FUNCTION scalar determinantOf(const FullTensor& tensor)
{
    return tensor.xx * tensor.yy * tensor.zz + tensor.xy * tensor.yz * tensor.zx
         + tensor.xz * tensor.yx * tensor.zy - tensor.xx * tensor.yz * tensor.zy
         - tensor.xy * tensor.yx * tensor.zz - tensor.xz * tensor.yy * tensor.zx;
}

// TensorI.H's inv(const Tensor&, const scalar).
KOKKOS_INLINE_FUNCTION FullTensor adjunctOver(const FullTensor& tensor, scalar determinant)
{
    return {
        (tensor.yy * tensor.zz - tensor.zy * tensor.yz) / determinant,
        (tensor.xz * tensor.zy - tensor.xy * tensor.zz) / determinant,
        (tensor.xy * tensor.yz - tensor.xz * tensor.yy) / determinant,
        (tensor.zx * tensor.yz - tensor.yx * tensor.zz) / determinant,
        (tensor.xx * tensor.zz - tensor.xz * tensor.zx) / determinant,
        (tensor.yx * tensor.xz - tensor.xx * tensor.yz) / determinant,
        (tensor.yx * tensor.zy - tensor.yy * tensor.zx) / determinant,
        (tensor.xy * tensor.zx - tensor.xx * tensor.zy) / determinant,
        (tensor.xx * tensor.yy - tensor.yx * tensor.xy) / determinant
    };
}

// Tensor::safeInv (TensorI.H).
KOKKOS_INLINE_FUNCTION FullTensor safeInv(FullTensor tensor)
{
    const scalar magSqrXx = tensor.xx * tensor.xx;
    const scalar magSqrYy = tensor.yy * tensor.yy;
    const scalar magSqrZz = tensor.zz * tensor.zz;
    const scalar threshold = small * (magSqrXx + magSqrYy + magSqrZz);
    const bool smallXx = magSqrXx < threshold;
    const bool smallYy = magSqrYy < threshold;
    const bool smallZz = magSqrZz < threshold;
    // 2-D meshes: a unit diagonal in the empty direction makes the tensor invertible.
    if (smallXx) tensor.xx += 1.0;
    if (smallYy) tensor.yy += 1.0;
    if (smallZz) tensor.zz += 1.0;
    const scalar determinant = determinantOf(tensor);
    if (Kokkos::fabs(determinant) < rootVSmall)
    {
        return {0, 0, 0, 0, 0, 0, 0, 0, 0};
    }
    FullTensor inverse = adjunctOver(tensor, determinant);
    if (smallXx) inverse.xx -= 1.0;
    if (smallYy) inverse.yy -= 1.0;
    if (smallZz) inverse.zz -= 1.0;
    return inverse;
}

// A surface field's value on face f in cellFaces' indexing (internal, then boundary faces).
struct FieldFlux
{
    NeoN::View<const scalar> internal;
    NeoN::View<const scalar> boundary;
    localIdx nInternal;

    KOKKOS_INLINE_FUNCTION scalar operator()(localIdx f) const
    {
        return f < nInternal ? internal[f] : boundary[f - nInternal];
    }
};

// pEqn.H's reconstruct argument (phig - p_rghEqn.flux())/rAUf on one face.
struct BuoyantFlux
{
    FieldFlux numerator;
    FieldFlux rAUf;

    KOKKOS_INLINE_FUNCTION scalar operator()(localIdx f) const { return numerator(f) / rAUf(f); }
};

struct StoreVector
{
    NeoN::View<Vec3> out;

    KOKKOS_INLINE_FUNCTION void operator()(localIdx c, const Vec3& value) const { out[c] = value; }
};

struct StoreCorrectedVelocity
{
    NeoN::View<const Vec3> hByA;
    NeoN::View<const scalar> rAU;
    NeoN::View<Vec3> U;

    KOKKOS_INLINE_FUNCTION void operator()(localIdx c, const Vec3& value) const
    {
        const scalar cellRAU = rAU[c];
        const Vec3 cellHbyA = hByA[c];
        U[c] = Vec3(
            cellHbyA[0] + cellRAU * value[0],
            cellHbyA[1] + cellRAU * value[1],
            cellHbyA[2] + cellRAU * value[2]
        );
    }
};

FieldFlux fieldFlux(const fvcc::SurfaceField<scalar>& ssf)
{
    return {
        ssf.internalVector().view(),
        ssf.boundaryData().value().view(),
        static_cast<localIdx>(ssf.mesh().nInternalFaces())
    };
}

// fvc::reconstruct of faceFlux, summed per cell in fvc::surfaceSum's face order, into store.
template<typename FaceFlux, typename Store>
void reconstructCells(const NeoN::UnstructuredMesh& mesh, FaceFlux faceFlux, Store store)
{
    const CellFaces& faceLists = cellFaces(mesh);
    const auto [offsets, faces, Sf, magSf, boundarySf, boundaryMagSf] = NeoN::views(
        faceLists.offsets,
        faceLists.faces,
        mesh.faceNormals(),
        mesh.faceAreas(),
        mesh.boundaryMesh().faceNormals(),
        mesh.boundaryMesh().faceAreas()
    );
    const localIdx nInternal = mesh.nInternalFaces();
    NeoN::parallelFor(
        mesh.exec(),
        {0, mesh.nCells()},
        NEON_LAMBDA(const localIdx c) {
            FullTensor sumSfHatSf {0, 0, 0, 0, 0, 0, 0, 0, 0};
            scalar sumSfHatFluxX = 0, sumSfHatFluxY = 0, sumSfHatFluxZ = 0;
            for (localIdx i = offsets[c]; i < offsets[c + 1]; ++i)
            {
                const localIdx f = faces[i];
                const bool internal = f < nInternal;
                const Vec3 faceSf = internal ? Sf[f] : boundarySf[f - nInternal];
                const scalar faceMagSf = internal ? magSf[f] : boundaryMagSf[f - nInternal];
                const scalar sfHatX = faceSf[0] / faceMagSf;
                const scalar sfHatY = faceSf[1] / faceMagSf;
                const scalar sfHatZ = faceSf[2] / faceMagSf;
                const scalar flux = faceFlux(f);
                sumSfHatSf.xx += sfHatX * faceSf[0];
                sumSfHatSf.xy += sfHatX * faceSf[1];
                sumSfHatSf.xz += sfHatX * faceSf[2];
                sumSfHatSf.yx += sfHatY * faceSf[0];
                sumSfHatSf.yy += sfHatY * faceSf[1];
                sumSfHatSf.yz += sfHatY * faceSf[2];
                sumSfHatSf.zx += sfHatZ * faceSf[0];
                sumSfHatSf.zy += sfHatZ * faceSf[1];
                sumSfHatSf.zz += sfHatZ * faceSf[2];
                sumSfHatFluxX += sfHatX * flux;
                sumSfHatFluxY += sfHatY * flux;
                sumSfHatFluxZ += sfHatZ * flux;
            }
            const FullTensor inverse = safeInv(sumSfHatSf);
            store(
                c,
                Vec3(
                    inverse.xx * sumSfHatFluxX + inverse.xy * sumSfHatFluxY
                        + inverse.xz * sumSfHatFluxZ,
                    inverse.yx * sumSfHatFluxX + inverse.yy * sumSfHatFluxY
                        + inverse.yz * sumSfHatFluxZ,
                    inverse.zx * sumSfHatFluxX + inverse.zy * sumSfHatFluxY
                        + inverse.zz * sumSfHatFluxZ
                )
            );
        },
        "buoyancy::reconstruct"
    );
}

} // namespace

void gravityFaceForce(
    RunTime& rt,
    const fvcc::SurfaceField<scalar>& ghf,
    const fvcc::VolumeField<scalar>& rho,
    fvcc::SurfaceField<scalar>& force
)
{
    requireSameMesh(rho.mesh(), ghf.mesh(), "gravity_face_force", "ghf");
    requireSameMesh(rho.mesh(), force.mesh(), "gravity_face_force", "out");
    requireNotAliased(&ghf, &force, "gravity_face_force");
    snGrad(rt, rho, force);
    const auto [ghfInternal, ghfBoundary] =
        NeoN::views(ghf.internalVector(), ghf.boundaryData().value());
    auto [forceInternal, forceBoundary] =
        NeoN::views(force.internalVector(), force.boundaryData().value());
    NeoN::parallelFor(
        rho.exec(),
        {0, forceInternal.size()},
        NEON_LAMBDA(const localIdx f) { forceInternal[f] = -(ghfInternal[f] * forceInternal[f]); },
        "buoyancy::gravityForceInternal"
    );
    NeoN::parallelFor(
        rho.exec(),
        {0, forceBoundary.size()},
        NEON_LAMBDA(const localIdx bf) {
            forceBoundary[bf] = -(ghfBoundary[bf] * forceBoundary[bf]);
        },
        "buoyancy::gravityForceBoundary"
    );
}

void surfaceTensionFaceForce(
    RunTime& rt,
    const fvcc::VolumeField<scalar>& sigmaK,
    const fvcc::VolumeField<scalar>& alpha1,
    fvcc::SurfaceField<scalar>& force
)
{
    const auto& mesh = alpha1.mesh();
    requireSameMesh(mesh, sigmaK.mesh(), "surface_tension_face_force", "sigma_k");
    requireSameMesh(mesh, force.mesh(), "surface_tension_face_force", "out");
    requireLinearInterpolation(rt, sigmaK.name);
    snGrad(rt, alpha1, force);
    const auto [own, nei, weights, sigmaKInternal, sigmaKBoundary] = NeoN::views(
        mesh.faceOwners(),
        mesh.faceNeighbors(),
        foamGeometry(rt, mesh).weights,
        sigmaK.internalVector(),
        sigmaK.boundaryData().value()
    );
    auto [forceInternal, forceBoundary] =
        NeoN::views(force.internalVector(), force.boundaryData().value());
    NeoN::parallelFor(
        alpha1.exec(),
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            forceInternal[f] = faceValue(weights[f], sigmaKInternal[own[f]], sigmaKInternal[nei[f]])
                             * forceInternal[f];
        },
        "buoyancy::surfaceTensionInternal"
    );
    // a processor face interpolates sigmaK like a coupled patch
    const auto [bOwn, bWeights] =
        NeoN::views(mesh.boundaryMesh().faceOwners(), mesh.boundaryMesh().weights());
    const localIdx nBoundaryFaces = mesh.nBoundaryFaces();
    NeoN::parallelFor(
        alpha1.exec(),
        {0, nBoundaryFaces + mesh.nProcBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            const scalar sigmaKFace =
                bf < nBoundaryFaces
                    ? sigmaKBoundary[bf]
                    : coupledFaceValue(bWeights[bf], sigmaKInternal[bOwn[bf]], sigmaKBoundary[bf]);
            forceBoundary[bf] = sigmaKFace * forceBoundary[bf];
        },
        "buoyancy::surfaceTensionBoundary"
    );
}

void buoyancyFlux(
    const fvcc::SurfaceField<scalar>& force,
    const fvcc::SurfaceField<scalar>& rAUf,
    fvcc::SurfaceField<scalar>& phig
)
{
    const auto& mesh = force.mesh();
    requireSameMesh(mesh, rAUf.mesh(), "buoyancy_flux", "rAUf");
    requireSameMesh(mesh, phig.mesh(), "buoyancy_flux", "out");
    const auto [forceInternal, rAUfInternal, magSf] =
        NeoN::views(force.internalVector(), rAUf.internalVector(), mesh.faceAreas());
    auto phigInternal = phig.internalVector().view();
    NeoN::parallelFor(
        force.exec(),
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            phigInternal[f] = forceInternal[f] * rAUfInternal[f] * magSf[f];
        },
        "buoyancy::fluxInternal"
    );
    const auto [forceBoundary, rAUfBoundary, boundaryMagSf] = NeoN::views(
        force.boundaryData().value(),
        rAUf.boundaryData().value(),
        mesh.boundaryMesh().faceAreas()
    );
    auto phigBoundary = phig.boundaryData().value().view();
    NeoN::parallelFor(
        force.exec(),
        {0, phigBoundary.size()},
        NEON_LAMBDA(const localIdx bf) {
            phigBoundary[bf] = forceBoundary[bf] * rAUfBoundary[bf] * boundaryMagSf[bf];
        },
        "buoyancy::fluxBoundary"
    );
}

void buoyantMomentumFlux(
    RunTime& rt,
    const fvcc::SurfaceField<scalar>& force,
    const fvcc::VolumeField<scalar>& p_rgh,
    fvcc::SurfaceField<scalar>& flux
)
{
    const auto& mesh = p_rgh.mesh();
    requireSameMesh(mesh, force.mesh(), "buoyant_momentum_flux", "force");
    requireSameMesh(mesh, flux.mesh(), "buoyant_momentum_flux", "out");
    requireNotAliased(&force, &flux, "buoyant_momentum_flux");
    snGrad(rt, p_rgh, flux);
    const auto [forceInternal, magSf] = NeoN::views(force.internalVector(), mesh.faceAreas());
    auto fluxInternal = flux.internalVector().view();
    NeoN::parallelFor(
        force.exec(),
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const localIdx f) {
            fluxInternal[f] = (forceInternal[f] - fluxInternal[f]) * magSf[f];
        },
        "buoyancy::momentumFluxInternal"
    );
    const auto [forceBoundary, boundaryMagSf] =
        NeoN::views(force.boundaryData().value(), mesh.boundaryMesh().faceAreas());
    auto fluxBoundary = flux.boundaryData().value().view();
    NeoN::parallelFor(
        force.exec(),
        {0, fluxBoundary.size()},
        NEON_LAMBDA(const localIdx bf) {
            fluxBoundary[bf] = (forceBoundary[bf] - fluxBoundary[bf]) * boundaryMagSf[bf];
        },
        "buoyancy::momentumFluxBoundary"
    );
}

void reconstruct(const fvcc::SurfaceField<scalar>& ssf, fvcc::VolumeField<Vec3>& out)
{
    const auto& mesh = ssf.mesh();
    requireSameMesh(mesh, out.mesh(), "reconstruct", "out");
    reconstructCells(mesh, fieldFlux(ssf), StoreVector {out.internalVector().view()});
    // extrapolatedCalculated: every patch face takes its owner-cell value; a processor face the
    // neighbour rank's cell value, as the processor patch's evaluate does.
    const NeoN::Vector<Vec3> neighbourValues = ghostCellValues(mesh, out.internalVector());
    const auto [boundaryOwner, outInternal, outNeighbour] =
        NeoN::views(mesh.boundaryMesh().faceOwners(), out.internalVector(), neighbourValues);
    const localIdx nBoundaryFaces = mesh.nBoundaryFaces();
    auto outBoundary = out.boundaryData().value().view();
    NeoN::parallelFor(
        out.exec(),
        {0, nBoundaryFaces + mesh.nProcBoundaryFaces()},
        NEON_LAMBDA(const localIdx bf) {
            outBoundary[bf] = bf < nBoundaryFaces ? outInternal[boundaryOwner[bf]]
                                                  : outNeighbour[bf - nBoundaryFaces];
        },
        "buoyancy::reconstructBoundary"
    );
}

void updateVelocityBuoyantSplit(
    const fvcc::VolumeField<Vec3>& hByA,
    const fvcc::VolumeField<scalar>& rAU,
    const fvcc::SurfaceField<scalar>& numeratorFlux,
    const fvcc::SurfaceField<scalar>& rAUf,
    fvcc::VolumeField<Vec3>& U
)
{
    const auto& mesh = U.mesh();
    requireSameMesh(mesh, hByA.mesh(), "update_velocity_buoyant_split", "hByA");
    requireSameMesh(mesh, rAU.mesh(), "update_velocity_buoyant_split", "rAU");
    requireSameMesh(mesh, numeratorFlux.mesh(), "update_velocity_buoyant_split", "numerator_flux");
    requireSameMesh(mesh, rAUf.mesh(), "update_velocity_buoyant_split", "rAUf");
    reconstructCells(
        mesh,
        BuoyantFlux {fieldFlux(numeratorFlux), fieldFlux(rAUf)},
        StoreCorrectedVelocity {
            hByA.internalVector().view(),
            rAU.internalVector().view(),
            U.internalVector().view()
        }
    );
}

void updateStaticPressure(
    const fvcc::VolumeField<scalar>& p_rgh,
    const fvcc::VolumeField<scalar>& rho,
    const fvcc::VolumeField<scalar>& gh,
    fvcc::VolumeField<scalar>& p
)
{
    requireSameMesh(p.mesh(), p_rgh.mesh(), "update_static_pressure", "p_rgh");
    requireSameMesh(p.mesh(), rho.mesh(), "update_static_pressure", "rho");
    requireSameMesh(p.mesh(), gh.mesh(), "update_static_pressure", "gh");
    const auto [pRghInternal, rhoInternal, ghInternal] =
        NeoN::views(p_rgh.internalVector(), rho.internalVector(), gh.internalVector());
    auto pInternal = p.internalVector().view();
    NeoN::parallelFor(
        p.exec(),
        {0, pInternal.size()},
        NEON_LAMBDA(const localIdx c) {
            pInternal[c] = pRghInternal[c] + rhoInternal[c] * ghInternal[c];
        },
        "buoyancy::staticPressureInternal"
    );
    const auto [pRghBoundary, rhoBoundary, ghBoundary] = NeoN::views(
        p_rgh.boundaryData().value(),
        rho.boundaryData().value(),
        gh.boundaryData().value()
    );
    auto pBoundary = p.boundaryData().value().view();
    NeoN::parallelFor(
        p.exec(),
        {0, pBoundary.size()},
        NEON_LAMBDA(const localIdx bf) {
            pBoundary[bf] = pRghBoundary[bf] + rhoBoundary[bf] * ghBoundary[bf];
        },
        "buoyancy::staticPressureBoundary"
    );
}

struct FrameGravity::Impl
{
    const NeoN::UnstructuredMesh* mesh;
    Foam::vector g;
    scalar hRef;
    Foam::autoPtr<Foam::Function1<Foam::vector>> acceleration;
    // NeoN's GeometryScheme frees the mesh's cell and face centres once it has used them, so
    // the internal ones are copied here; its boundary face centres stay.
    NeoN::Vector<Vec3> C, Cf;
};

namespace
{

// out[i] = (g & centres[i]) - ghRef.
void fillHead(
    const NeoN::Executor& exec,
    NeoN::View<scalar> out,
    NeoN::View<const Vec3> centres,
    Vec3 g,
    scalar ghRef
)
{
    if (out.size() != centres.size())
    {
        throw std::invalid_argument(
            "FrameGravity: the field has " + std::to_string(out.size()) + " values, the mesh "
            + std::to_string(centres.size()) + " centres"
        );
    }
    NeoN::parallelFor(
        exec,
        {0, out.size()},
        NEON_LAMBDA(const localIdx i) { out[i] = (g & centres[i]) - ghRef; },
        "buoyancy::frameGravityHead"
    );
}

} // namespace

FrameGravity::FrameGravity(RunTime& rt)
    : impl_(std::make_unique<Impl>(Impl {
        &rt.nfMesh,
        readGravity(rt).value(),
        readHRef(rt),
        nullptr,
        NeoN::Vector<Vec3>(rt.exec, 0),
        NeoN::Vector<Vec3>(rt.exec, 0)
    }))
{
    const Foam::IOobject io(
        "frameAcceleration",
        rt.mesh.time().constant(),
        rt.mesh.thisDb(),
        Foam::IOobject::MUST_READ,
        Foam::IOobject::NO_WRITE,
        Foam::IOobject::NO_REGISTER
    );
    // The file's presence alone switches the frame on: a file OpenFOAM cannot read as a
    // dictionary with `acceleration` stops the run instead of silently keeping g.
    // typeFilePath, not objectPath: a parallel run reads the global dictionary from the
    // undecomposed case, as IOdictionary does, not from processorN/constant
    if (io.typeFilePath<Foam::IOdictionary>().empty())
    {
        return;
    }
    const Foam::IOdictionary dict(io);
    impl_->acceleration =
        Foam::Function1<Foam::vector>::New("acceleration", dict, &rt.mesh.thisDb());
    impl_->C = fromFoamField(rt.exec, rt.mesh.C().primitiveField());
    impl_->Cf = fromFoamField(rt.exec, rt.mesh.Cf().primitiveField());
}

FrameGravity::~FrameGravity() = default;

bool FrameGravity::timeVarying() const { return impl_->acceleration.valid(); }

void FrameGravity::update(scalar t, fvcc::VolumeField<scalar>& gh, fvcc::SurfaceField<scalar>& ghf)
    const
{
    if (!timeVarying())
    {
        return;
    }
    requireSameMesh(*impl_->mesh, gh.mesh(), "FrameGravity::update", "gh");
    requireSameMesh(*impl_->mesh, ghf.mesh(), "FrameGravity::update", "ghf");
    const Foam::vector gEff = impl_->g - impl_->acceleration->value(t);
    const scalar ghRefValue = ghRef(gEff, impl_->hRef);
    const Vec3 g(gEff.x(), gEff.y(), gEff.z());
    // NeoN's boundary face centres are the patch Cf in patch order, an empty patch has none:
    // gh's boundary values, as gh.H's (g & C) gives them.
    const auto boundaryCentres = impl_->mesh->boundaryMesh().faceCenters().view();
    // gh: the owned cells; its ghost cells are refreshed by the next boundary-condition update
    const auto& exec = gh.exec();
    fillHead(exec, gh.ownedView(), impl_->C.view(), g, ghRefValue);
    fillHead(exec, gh.boundaryData().value().view(), boundaryCentres, g, ghRefValue);
    fillHead(exec, ghf.internalVector().view(), impl_->Cf.view(), g, ghRefValue);
    fillHead(exec, ghf.boundaryData().value().view(), boundaryCentres, g, ghRefValue);
}

} // namespace NeoFOAM
