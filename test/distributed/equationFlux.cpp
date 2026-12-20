// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "common.hpp"
#include "../../src/NeoN/test/distributed/partitioning.hpp"

namespace dsl = NeoN::dsl;
namespace nf = NeoFOAM;

using NeoN::localIdx;
using NeoN::scalar;

extern Foam::Time* timePtr; // A single time object

// flux(eqn) on a processor face is the owner coefficient times the owner value plus the coupling
// times the ghost value. Only for a symmetric (laplacian) term are the two coefficients equal: on
// an upwind outflow face the coupling is 0 and the owner coefficient is the face flux F. Assemble
// an upwind convection(-diffusion) equation on a 12-cell 1D mesh and on its 1D partition, and
// require every partitioned face flux to equal the serial one. The neighbour side of a processor
// face points the other way, so its flux is the negated serial one.
TEST_CASE("Distributed flux(eqn) of a convection term matches serial")
{
    auto [execName, exec] = GENERATE(distributedSolverExecutor());
    const scalar diffusivity = GENERATE(0.0, 2.0);
    NeoN::mpi::Environment mpiEnviron;
    const localIdx nCells = 12;
    REQUIRE(mpiEnviron.sizeRank() > 1);
    REQUIRE(nCells % mpiEnviron.sizeRank() == 0);

    auto rt = nf::createAdapterRunTime(*timePtr, exec);
    rt.fvSchemesDict = NeoN::Dictionary {
        {"divSchemes",
         NeoN::Dictionary {
             {"default", NeoN::TokenList({std::string("Gauss"), std::string("upwind")})}
         }},
        {"laplacianSchemes",
         NeoN::Dictionary {
             {"default",
              NeoN::TokenList(
                  {std::string("Gauss"), std::string("linear"), std::string("uncorrected")}
              )}
         }}
    };
    auto& solvers = rt.fvSolutionDict.subDict("solvers");
    solvers.insert("T", NeoN::Dictionary {});
    solvers.insert("TPart", NeoN::Dictionary {});

    auto mesh = NeoN::create1DUniformMesh(exec, nCells);
    // a nonlinear profile, so that the coupling and owner terms cannot cancel on any face
    std::vector<scalar> tValues(static_cast<std::size_t>(nCells));
    for (std::size_t celli = 0; celli < tValues.size(); celli++)
    {
        tValues[celli] = 1.0 + 0.5 * static_cast<scalar>(celli * celli);
    }
    auto t = nnfvcc::VolumeField<scalar>(
        exec,
        "T",
        mesh,
        NeoN::Vector<scalar>(exec, tValues),
        nnfvcc::createCalculatedBCs<nnfvcc::VolumeBoundary<scalar>>(mesh)
    );
    auto surfaceBCs = nnfvcc::createCalculatedBCs<nnfvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = nnfvcc::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = nnfvcc::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    NeoN::fill(phi.internalVector(), 20.0);
    NeoN::fill(gamma.internalVector(), diffusivity);

    nf::PDE<scalar> eqn(dsl::imp::div(phi, t) - dsl::imp::laplacian(gamma, t), t, rt);
    eqn.assemble();
    const auto serialFluxH = nf::flux(eqn).internalVector().copyToHost();

    const localIdx nCellsLocal = nCells / mpiEnviron.sizeRank();
    auto meshPart = NeoN::create1DUniformMeshPart(exec, nCellsLocal);
    auto tPart = NeoN::detail::oneDPartitionField(t, meshPart, mpiEnviron);
    auto phiPart = NeoN::detail::oneDPartitionField(phi, meshPart, mpiEnviron, true);
    auto gammaPart = NeoN::detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    nf::PDE<scalar> eqnPart(
        dsl::imp::div(phiPart, tPart) - dsl::imp::laplacian(gammaPart, tPart),
        tPart,
        rt
    );
    eqnPart.assemble();
    REQUIRE(eqnPart.linearSystem().offDiagonalMatrix().nNonZeros() > 0);
    const auto fluxPart = nf::flux(eqnPart);

    // internal face i of the 1D mesh lies between cells i and i + 1
    const localIdx firstCell = mpiEnviron.rank() * nCellsLocal;
    const auto serialFlux = serialFluxH.view();
    const auto partInternalH = fluxPart.internalVector().copyToHost();
    std::vector<scalar> expected;
    std::vector<scalar> actual;
    for (localIdx facei = 0; facei < nCellsLocal - 1; facei++)
    {
        expected.push_back(serialFlux[firstCell + facei]);
        actual.push_back(partInternalH.view()[facei]);
    }

    // the processor faces follow the internal faces and point out of the rank
    const auto nInternalFaces = static_cast<localIdx>(meshPart.nInternalFaces());
    const auto& procPatches = meshPart.procPatches();
    for (localIdx procFacei = 0; procFacei < procPatches.nPatches(); procFacei++)
    {
        const bool isOwnerSide = procPatches.neighbourRank[static_cast<std::size_t>(procFacei)]
                               > static_cast<localIdx>(mpiEnviron.rank());
        const localIdx globalFacei = isOwnerSide ? firstCell + nCellsLocal - 1 : firstCell - 1;
        expected.push_back(isOwnerSide ? serialFlux[globalFacei] : -serialFlux[globalFacei]);
        actual.push_back(partInternalH.view()[nInternalFaces + procFacei]);
    }

    INFO(execName << " rank " << mpiEnviron.rank() << " diffusivity " << diffusivity);
    // the fluxes are of order F * max(T) = 1e3; both sides add the same few products
    REQUIRE_THAT(actual, Catch::Matchers::Approx(expected).margin(1e-10));
}
