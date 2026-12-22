// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// The p_rgh formulation's kernels: wall pressure, velocity update and face-normal gradient.

#include <stdexcept>
#include <string>

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/faceNormalGradient.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/algorithms/pressureVelocityCoupling.hpp"
#include "NeoFOAM/auxiliary/convert.hpp"
#include "exactReconstruct.hpp"
#include "meshChecks.hpp"

namespace NeoFOAM
{

void constrainPressure(
    nnfvcc::VolumeField<scalar>& pRgh,
    const nnfvcc::VolumeField<Vec3>& U,
    const nnfvcc::SurfaceField<scalar>& phiHbyA,
    const nnfvcc::SurfaceField<scalar>& rAUf
)
{
    const auto& mesh = pRgh.mesh();
    requireSameMesh(mesh, U.mesh(), "constrain_pressure", "U");
    requireSameMesh(mesh, phiHbyA.mesh(), "constrain_pressure", "phiHbyA");
    requireSameMesh(mesh, rAUf.mesh(), "constrain_pressure", "rAUf");
    auto refGrad = pRgh.boundaryData().refGrad().view();
    const auto [phiHbyABc, uBc, rAUfBc, sfBc, magSfBc] = views(
        phiHbyA.boundaryData().value(),
        U.boundaryData().value(),
        rAUf.boundaryData().value(),
        mesh.boundaryMesh().faceNormals(),
        mesh.boundaryMesh().faceAreas()
    );

    const auto& pBCs = pRgh.boundaryConditions();
    for (auto patchi = 0; patchi < pBCs.size(); ++patchi)
    {
        if (pBCs[patchi].name() != "fixedFluxPressure")
        {
            continue;
        }
        parallelFor(
            pRgh.exec(),
            pRgh.boundaryData().range(patchi),
            NEON_LAMBDA(const size_t bfacei) {
                // geometricOneField / NullMRF branch: rho == 1, MRF.relative == identity.
                refGrad[bfacei] = (phiHbyABc[bfacei] - (sfBc[bfacei] & uBc[bfacei]))
                                / (magSfBc[bfacei] * rAUfBc[bfacei]);
            },
            "constrainPressure"
        );
    }

    pRgh.correctBoundaryConditions();
}

void updateVelocityBuoyant(
    const nnfvcc::VolumeField<Vec3>& hByA,
    const nnfvcc::VolumeField<scalar>& rAU,
    const nnfvcc::SurfaceField<scalar>& numeratorFlux,
    const nnfvcc::SurfaceField<scalar>& rAUf,
    nnfvcc::VolumeField<Vec3>& u
)
{
    const auto exec = u.exec();
    const auto& mesh = u.mesh();
    requireSameMesh(mesh, hByA.mesh(), "update_velocity_buoyant", "hByA");
    requireSameMesh(mesh, rAU.mesh(), "update_velocity_buoyant", "rAU");
    requireSameMesh(mesh, numeratorFlux.mesh(), "update_velocity_buoyant", "numerator_flux");
    requireSameMesh(mesh, rAUf.mesh(), "update_velocity_buoyant", "rAUf");

    // scaledFlux = numeratorFlux / rAUf, the fvc::reconstruct argument. rAUf interpolates the
    // inverse momentum diagonal, which is positive, so the division needs no guard.
    auto sBCs = nnfvcc::createCalculatedBCs<nnfvcc::SurfaceBoundary<scalar>>(mesh);
    auto scaledFlux = nnfvcc::SurfaceField<scalar>(exec, "scaledFlux", mesh, sBCs);
    auto [sfIn, sfBc] = views(scaledFlux.internalVector(), scaledFlux.boundaryData().value());
    const auto [numIn, numBc, rAUfIn, rAUfBc] = views(
        numeratorFlux.internalVector(),
        numeratorFlux.boundaryData().value(),
        rAUf.internalVector(),
        rAUf.boundaryData().value()
    );
    NeoN::parallelFor(
        exec,
        {0, mesh.nInternalFaces()},
        NEON_LAMBDA(const NeoN::localIdx facei) { sfIn[facei] = numIn[facei] / rAUfIn[facei]; },
        "updateVelocityBuoyantInternal"
    );
    NeoN::parallelFor(
        exec,
        {0, scaledFlux.boundaryData().value().size()},
        NEON_LAMBDA(const NeoN::localIdx bfacei) { sfBc[bfacei] = numBc[bfacei] / rAUfBc[bfacei]; },
        "updateVelocityBuoyantBoundary"
    );

    const auto uCorr = exactReconstruct(scaledFlux);

    const auto [iHbyA, iRAU, iCorr] = views(hByA.internalVector(), rAU.internalVector(), uCorr);
    u.internalVector().apply(NEON_LAMBDA(const std::size_t celli) {
        return iHbyA[celli] + iRAU[celli] * iCorr[celli];
    });
}

namespace
{

bool isGaussLinear(const NeoN::TokenList& scheme)
{
    return scheme.size() == 2 && scheme.get<std::string>(0) == "Gauss"
        && scheme.isType<std::string>(1) && scheme.get<std::string>(1) == "linear";
}

// The scheme of snGrad(name) as OpenFOAM selects it: the runtime's NeoN dictionaries drop regex
// entries, and readSnGradScheme would take the default instead. NeoN's correction always uses a
// Gauss linear gradient.
NeoN::TokenList checkedSnGradScheme(const Foam::fvMesh& mesh, const std::string& name)
{
    const std::string snGradName = "snGrad(" + name + ")";
    const NeoN::TokenList scheme = convert(mesh.snGradScheme(snGradName));
    const std::string type = scheme.get<std::string>(0);
    if (type == "uncorrected") return scheme;
    if (type != "corrected" && type != "limited")
    {
        throw std::runtime_error(snGradName + ": the snGrad scheme " + type + " is not supported");
    }
    const std::string gradName = "grad(" + name + ")";
    if (!isGaussLinear(convert(mesh.gradScheme(gradName))))
    {
        throw std::runtime_error(
            snGradName + " " + type + ": the correction needs " + gradName + " under Gauss linear"
        );
    }
    return scheme;
}

} // namespace

void snGradInto(
    const RunTime& runTime,
    const nnfvcc::VolumeField<scalar>& field,
    nnfvcc::SurfaceField<scalar>& out
)
{
    requireSameMesh(runTime.nfMesh, field.mesh(), "sn_grad_into", "field");
    requireSameMesh(runTime.nfMesh, out.mesh(), "sn_grad_into", "out");
    requireNoProcessorFaces(runTime.nfMesh, "snGradInto");
    const NeoN::Input scheme = checkedSnGradScheme(runTime.mesh, field.name);
    nnfvcc::FaceNormalGradient<scalar>(field.exec(), field.mesh(), scheme)
        .faceNormalGrad(field, out);
}

} // namespace NeoFOAM
