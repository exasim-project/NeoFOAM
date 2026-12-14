// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023-2025 NeoFOAM authors

#include <cstddef>
#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "common.hpp"

#include "gaussConvectionScheme.H"
#include "boundedConvectionScheme.H"


namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace dsl = NeoN::dsl;
namespace nf = NeoFOAM;

extern Foam::Time* timePtr;    // A single time object
extern Foam::argList* argsPtr; // Some forks want argList access at createMesh.H
extern Foam::fvMesh* meshPtr;  // A single mesh object

TEST_CASE("matrix multiplication")
{
    NeoN::mpi::Environment mpiEnviron;
    float epsilon = 1e-32;
    Foam::Time& runTime = *timePtr;
    Foam::argList& args = *argsPtr;

    auto [execName, exec] = GENERATE(allAvailableExecutor());
    auto rt = nf::createAdapterRunTime(runTime, exec);
    fvcc::VectorCollection& fieldCol = fvcc::VectorCollection::instance(rt.db, "VectorCollection");

    auto meshPtr = NeoFOAM::createMesh(exec, runTime);
    NeoFOAM::MeshAdapter& mesh = *meshPtr;

    runTime.setDeltaT(1);

    SECTION("ddt_" + execName)
    {
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        ofT.correctBoundaryConditions();

        auto& nfT = NeoFOAM::constructAndRegister(fieldCol, rt, ofT);
        auto& nfTOld = fvcc::oldTime(nfT);
        const auto nfTOldView = nfTOld.internalVector().view();

        NeoN::map(
            nfTOld.internalVector(),
            NEON_LAMBDA(const std::size_t celli) { return nfTOldView[celli] - 1.0; }
        );

        ofT.oldTime() -= Foam::dimensionedScalar("value", Foam::dimTemperature, 1);
        ofT.oldTime().correctBoundaryConditions();

        Foam::fvScalarMatrix matrix(Foam::fvm::ddt(ofT));
        Foam::volScalarField ddt("ddt", matrix & ofT);

        // we should get a uniform field with a value of 1
        fvcc::DdtOperator ddtOp(dsl::Operator::Type::Implicit, nfT);

        NeoN::Dictionary ddtSchemes;
        ddtSchemes.insert("ddt(T)", std::string("BDF1"));
        rt.fvSchemesDict.insert("ddtSchemes", ddtSchemes);
        ddtOp.read(rt.fvSchemesDict);

        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(rt.nfMesh);
        ddtOp.implicitOperation(ls, runTime.value(), runTime.deltaTValue());

        // check rhs
        REQUIRE_THAT(ls.rhs(), EqualsInternal(matrix.source(), ApproxScalar(epsilon)));

        // check diag
        auto diag = ls.matrix().diag();
        REQUIRE_THAT(diag, EqualsInternal(matrix.diag(), ApproxScalar(epsilon)));

        auto result = NeoFOAM::applyOperator(ls, nfT);
        auto ddtV = ddt * mesh.V();
        REQUIRE_THAT(result.internalVector(), EqualsInternal(ddtV(), ApproxScalar(epsilon)));
    }

    SECTION("sourceterm_" + execName)
    {
        NeoN::scalar coeff = 2.0;
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        auto nfT = NeoFOAM::constructFrom(exec, rt.nfMesh, ofT);

        NeoN::map(
            nfT.internalVector(),
            NEON_LAMBDA(const std::size_t celli) { return celli; }
        );
        auto coefficients = nfT;
        NeoN::fill(coefficients.internalVector(), coeff);
        fvcc::SourceTerm sourceTerm(dsl::Operator::Type::Implicit, coefficients, nfT);
        NeoN::Vector<NeoN::scalar> source(nfT.exec(), nfT.internalVector().size(), 0.0);
        sourceTerm.explicitOperation(source);

        auto sourceHost = source.copyToHost();

        auto nftHost = nfT.internalVector().copyToHost();
        for (NeoN::sizeType i = 0; i < sourceHost.size(); i++)
        {
            REQUIRE(
                sourceHost.view()[i]
                == Catch::Approx(coeff * nftHost.view()[i]).epsilon(1e-12).margin(1e-12)
            );
        }

        // the sourceterm operator implicit
        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(rt.nfMesh);
        auto cellVolumes = rt.nfMesh.cellVolumes().copyToHost();
        sourceTerm.implicitOperation(ls);

        // check diag
        auto diag = ls.matrix().diag();
        auto diagHost = diag.copyToHost();

        for (NeoN::sizeType celli = 0; celli < diagHost.size(); celli++)
        {
            REQUIRE(
                diagHost.view()[celli]
                == Catch::Approx(coeff * cellVolumes.view()[celli]).epsilon(1e-12)
            );
        }

        auto result = NeoFOAM::applyOperator(ls, nfT);
        auto resultHost = result.internalVector().copyToHost();
        for (NeoN::sizeType celli = 0; celli < resultHost.size(); celli++)
        {
            REQUIRE(
                resultHost.view()[celli]
                == nftHost.view()[celli] * coeff * cellVolumes.view()[celli]
            );
        }
    }

    SECTION("div_" + execName)
    {
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        auto ofPhi = NeoFOAM::randDimField<Foam::surfaceScalarField>(mesh, Foam::dimless, "phi");
        Foam::fvScalarMatrix matrix(Foam::fvm::div(ofPhi, ofT));
        Foam::volScalarField divT("divT", matrix & ofT);
        auto divV = divT * mesh.V();

        auto [nfT, nfPhi] = NeoFOAM::constFromMany(exec, rt.nfMesh, ofT, ofPhi);
        auto nfPDE = NeoFOAM::PDE<NeoN::scalar>(
            NeoN::dsl::Expression<NeoN::scalar>(NeoN::dsl::imp::div(nfPhi, nfT)),
            nfT,
            rt
        );
        nfPDE.assemble();

        // diag and rhs differ from the foam matrix as openfoam does not added the boundary values
        // to the matrix therefore we only check the operator results
        auto result = NeoFOAM::applyOperator(nfPDE.linearSystem(), nfT);
        REQUIRE_THAT(result.internalVector(), EqualsInternal(divV(), ApproxScalar(epsilon)));

        REQUIRE_THAT(
            NeoN::la::removeBoundaryContributions(nfPDE.linearSystem()).matrix().diag(),
            EqualsInternal(matrix.diag(), ApproxScalar(epsilon))
        );
        REQUIRE_THAT(
            NeoN::la::upper(nfPDE.linearSystem().matrix()),
            EqualsInternal(matrix.upper(), ApproxScalar(epsilon))
        );
    }

    SECTION("div linearUpwind_" + execName)
    {
        // OpenFOAM's fvmDiv with a corrected scheme builds the upwind matrix and adds the gradient
        // correction to matrix.source() (fvm += fvc::surfaceIntegrate(faceFlux*correction)). The
        // NeoN implicit div must reproduce the same operator action: applyOperator(ls,x) == (M &
        // x)*V.
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        auto ofPhi = NeoFOAM::randDimField<Foam::surfaceScalarField>(mesh, Foam::dimless, "phi");

        Foam::IStringStream isLinUpw("linearUpwind grad(T)");
        Foam::fv::gaussConvectionScheme<Foam::scalar> foamDiv(mesh, ofPhi, isLinUpw);
        Foam::fvScalarMatrix matrix(foamDiv.fvmDiv(ofPhi, ofT));
        Foam::volScalarField divT("divT", matrix & ofT);
        auto divV = divT * mesh.V();

        auto [nfT, nfPhi] = NeoFOAM::constFromMany(exec, rt.nfMesh, ofT, ofPhi);
        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(rt.nfMesh);
        NeoN::TokenList scheme =
            NeoN::TokenList({std::string("linearUpwind"), std::string("grad(T)")});
        fvcc::GaussGreenDiv<NeoN::scalar>(exec, rt.nfMesh, scheme)
            .div(ls, nfPhi, nfT, dsl::Coeff(1.0));

        // diag and rhs differ from the foam matrix as openfoam does not add the boundary values to
        // the matrix; the deferred correction lives in the rhs, so we check the operator action.
        auto result = NeoFOAM::applyOperator(ls, nfT);
        REQUIRE_THAT(result.internalVector(), EqualsInternal(divV(), ApproxScalar(epsilon)));
    }

    SECTION("div bounded_" + execName)
    {
        // Foam::fv::boundedConvectionScheme::fvmDiv adds -fvm::Sp(fvc::surfaceIntegrate(faceFlux),
        // T) to the inner scheme's matrix; ofPhi is a random, non-solenoidal flux so this
        // correction is actually nonzero and exercised here (unlike a divergence-free flux, where
        // it vanishes and the "div_" section above already covers the plain-Gauss path).
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        auto ofPhi = NeoFOAM::randDimField<Foam::surfaceScalarField>(mesh, Foam::dimless, "phi");

        Foam::IStringStream isInner("Gauss upwind");
        Foam::fv::boundedConvectionScheme<Foam::scalar> foamBoundedDiv(mesh, ofPhi, isInner);
        Foam::fvScalarMatrix matrix(foamBoundedDiv.fvmDiv(ofPhi, ofT));
        Foam::volScalarField divT("divT", matrix & ofT);
        auto divV = divT * mesh.V();

        auto [nfT, nfPhi] = NeoFOAM::constFromMany(exec, rt.nfMesh, ofT, ofPhi);
        auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar>(rt.nfMesh);
        NeoN::TokenList scheme =
            NeoN::TokenList({std::string("bounded"), std::string("Gauss"), std::string("upwind")});
        fvcc::DivOperatorFactory<NeoN::scalar>::create(exec, rt.nfMesh, scheme)
            ->div(ls, nfPhi, nfT, dsl::Coeff(1.0));

        // diag and rhs differ from the foam matrix as openfoam does not add the boundary values to
        // the matrix; check the operator action instead (same convention as "div linearUpwind_").
        auto result = NeoFOAM::applyOperator(ls, nfT);
        REQUIRE_THAT(result.internalVector(), EqualsInternal(divV(), ApproxScalar(epsilon)));
    }

    SECTION("laplacian_" + execName)
    {
        auto ofT = NeoFOAM::randomScalarField(runTime, mesh, "T");
        auto ofNuf = NeoFOAM::randDimField<Foam::surfaceScalarField>(mesh, Foam::dimless, "Gamma");
        Foam::fvScalarMatrix matrix(Foam::fvm::laplacian(ofNuf, ofT));
        Foam::volScalarField laplacian("laplacian", matrix & ofT);
        auto lapV = laplacian * mesh.V();

        auto [nfT, nfNuf] = NeoFOAM::constFromMany(exec, rt.nfMesh, ofT, ofNuf);
        auto nfPDE = NeoFOAM::PDE<NeoN::scalar>(
            NeoN::dsl::Expression<NeoN::scalar>(NeoN::dsl::imp::laplacian(nfNuf, nfT)),
            nfT,
            rt
        );
        nfPDE.assemble();

        // diag and rhs differ from the foam matrix as openfoam does not added the boundary values
        // to the matrix therefore we only check the operator results
        auto result = NeoFOAM::applyOperator(nfPDE.linearSystem(), nfT);
        REQUIRE_THAT(result.internalVector(), EqualsInternal(lapV(), ApproxScalar(epsilon)));
        REQUIRE_THAT(
            NeoN::la::removeBoundaryContributions(nfPDE.linearSystem()).matrix().diag(),
            EqualsInternal(matrix.diag(), ApproxScalar(epsilon))
        );
        REQUIRE_THAT(
            NeoN::la::upper(nfPDE.linearSystem().matrix()),
            EqualsInternal(matrix.upper(), ApproxScalar(epsilon))
        );
    }
}
