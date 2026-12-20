// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-FileCopyrightText: 2023 - 2026 NeoN authors

// The relaxation cases of NeoN's test/distributed/operator.cpp, ported when relaxation moved from
// NeoN to NeoFOAM. GENERATE_INPUT, Approx and equals are copied from NeoN's test helpers.

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "common.hpp"
#include "../../src/NeoN/test/distributed/partitioning.hpp"

#include "NeoFOAM/relaxation.hpp"

namespace NeoN
{

namespace fvcc = NeoN::finiteVolume::cellCentred;

auto GENERATE_INPUT = [](std::string scheme, std::string post)
{
    auto constructDiv = [](auto post) { return "div(phi" + post + ",U" + post + ")"; };
    auto constructGamma = [](auto post) { return "laplacian(gamma" + post + ",U" + post + ")"; };

    return NeoN::Dictionary {
        {
            "laplacianSchemes",
            NeoN::Dictionary {
                {constructGamma(post),
                 NeoN::TokenList(
                     {std::string("Gauss"), std::string("linear"), std::string("uncorrected")}
                 )}
            },
        },
        {"divSchemes",
         NeoN::Dictionary {{constructDiv(post), NeoN::TokenList({std::string("Gauss"), scheme})}}}
    };
};

// Componentwise approximate comparison within an absolute margin.
struct Approx
{
    NeoN::scalar margin;

    bool operator()(const NeoN::Vec3& rhs, const NeoN::Vec3& lhs) const
    {
        return Catch::Approx(rhs[0]).margin(margin) == lhs[0]
            && Catch::Approx(rhs[1]).margin(margin) == lhs[1]
            && Catch::Approx(rhs[2]).margin(margin) == lhs[2];
    }

    bool operator()(double rhs, double lhs) const
    {
        return Catch::Approx(rhs).margin(margin) == lhs;
    }
};

// Element-wise comparison of a (possibly device-resident) Vector against an expected Vector.
template<typename Expected, typename Predicate>
struct EqualsMatcher : Catch::Matchers::MatcherGenericBase
{
    EqualsMatcher(Expected expected, Predicate pred)
        : expected_(std::move(expected))
        , pred_(pred)
    {}

    template<typename Actual>
    bool match(const Actual& actual) const
    {
        auto actualHost = actual.copyToHost();
        auto expectedHost = expected_.copyToHost();
        return std::equal(
            actualHost.view().begin(),
            actualHost.view().end(),
            expectedHost.view().begin(),
            expectedHost.view().end(),
            pred_
        );
    }

    std::string describe() const override
    {
        return "equals " + Catch::StringMaker<Expected>::convert(expected_);
    }

private:

    Expected expected_;
    Predicate pred_;
};

template<typename Expected, typename Predicate>
auto equals(Expected expected, Predicate pred)
{
    return EqualsMatcher<Expected, Predicate> {std::move(expected), pred};
}

// The relaxation sign is taken from the diagonal summed over all ranks. The last rank's diagonal is
// positive while the system's is negative, so with a rank-local sum the last rank would keep its
// rows positive; with the global sum every row is relaxed with the negative sign, as in serial.
TEST_CASE("Distributed relaxation uses the global sign of the system")
{
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    NeoN::mpi::Environment mpiEnviron;
    REQUIRE(mpiEnviron.sizeRank() > 1);

    const localIdx nCellsLocal = 4;
    auto meshPart = create1DUniformMeshPart(exec, nCellsLocal);
    auto ls = la::createEmptyLinearSystem<scalar>(meshPart);
    const localIdx n = ls.rhs().size();

    const bool lastRank = mpiEnviron.rank() == mpiEnviron.sizeRank() - 1;
    const scalar d = lastRank ? 1.0 : -4.0;
    {
        auto values = ls.matrix().values().view();
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
        parallelFor(
            exec,
            {0, n},
            NEON_LAMBDA(const localIdx c) { values[ma.diagIdx(c)] = d; },
            "setDiag"
        );
    }

    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(meshPart);
    fvcc::VolumeField<scalar> psi(exec, "psi", meshPart, Vector<scalar>(exec, n, 1.0), volBCs);

    NeoFOAM::relax(ls, psi, 0.5);

    // The off-diagonals are zero, so the non-zero values are exactly the n diagonals.
    auto valuesH = ls.matrix().values().copyToHost();
    localIdx nDiag = 0;
    for (localIdx i = 0; i < valuesH.size(); ++i)
    {
        const scalar v = valuesH.view()[i];
        if (v == 0.0) continue;
        INFO("rank " << mpiEnviron.rank() << " value " << i);
        REQUIRE(v == Catch::Approx(-2.0 * std::abs(d)));
        ++nDiag;
    }
    REQUIRE(nDiag == n);
}

// A free function, not a generic lambda: nvcc rejects a device lambda inside a generic lambda.
template<typename ValueType, typename LinearSystemType>
Vector<ValueType> diagonalOf(const LinearSystemType& sys)
{
    const localIdx n = sys.rhs().size();
    Vector<ValueType> diag(sys.exec(), n);
    const auto diagV = diag.view();
    const auto values = sys.matrix().values().view();
    const auto ma = sys.faceToMatrixAddress()->view(sys.matrix().rowOffs().view());
    parallelFor(
        sys.exec(),
        {0, n},
        NEON_LAMBDA(const localIdx c) { diagV[c] = values[ma.diagIdx(c)]; },
        "diagonal"
    );
    return diag;
}

// fvMatrix::relax() clamps each diagonal against the magnitudes of all of its row's neighbours,
// processor-face neighbours included. A strong flux makes the upstream (upwind) coefficient large,
// and a negative implicit source makes every row non-dominant, so the clamp is active in each row.
// The rows next to a processor face then get the dominant part of their neighbour sum from the
// offDiagonalMatrix. The partitioned relaxed diagonals must equal the serial ones.
TEMPLATE_TEST_CASE(
    "Distributed relaxation clamps against off-process coefficients",
    "",
    scalar,
    Vec3
)
{
    using ValueType = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const scalar alpha = GENERATE(1.0, 0.5);
    NeoN::mpi::Environment mpiEnviron;
    REQUIRE(mpiEnviron.sizeRank() > 1);

    auto input = GENERATE_INPUT("upwind", "");
    auto inputPart = GENERATE_INPUT("upwind", "Part");

    const localIdx nCells = 12;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto volBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(mesh);
    auto u = fvcc::VolumeField<ValueType>(
        exec,
        "U",
        mesh,
        Vector<ValueType>(exec, nCells, one<ValueType>()),
        volBCs
    );
    auto scalarBCs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<scalar>>(mesh);
    auto sp = fvcc::VolumeField<scalar>(
        exec,
        "sp",
        mesh,
        Vector<scalar>(exec, nCells, -500.0),
        scalarBCs
    );
    auto surfaceBCs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<scalar>>(mesh);
    auto phi = fvcc::SurfaceField<scalar>(exec, "phi", mesh, surfaceBCs);
    auto gamma = fvcc::SurfaceField<scalar>(exec, "gamma", mesh, surfaceBCs);
    fill(phi.internalVector(), 20.0);
    fill(gamma.internalVector(), 2.0);

    auto expr = dsl::imp::div(phi, u) - dsl::imp::laplacian(gamma, u) + dsl::imp::source(sp, u);
    expr.read(input);
    auto ls = expr.assemble(mesh, 1.0, 1.0, {});

    const localIdx nCellsLocal = nCells / mpiEnviron.sizeRank();
    auto meshPart = create1DUniformMeshPart(exec, nCellsLocal);
    auto uPart = detail::oneDPartitionField(u, meshPart, mpiEnviron);
    auto spPart = detail::oneDPartitionField(sp, meshPart, mpiEnviron);
    auto phiPart = detail::oneDPartitionField(phi, meshPart, mpiEnviron, true);
    auto gammaPart = detail::oneDPartitionField(gamma, meshPart, mpiEnviron);

    auto exprPart = dsl::imp::div(phiPart, uPart) - dsl::imp::laplacian(gammaPart, uPart)
                  + dsl::imp::source(spPart, uPart);
    exprPart.read(inputPart);
    auto lsPart = exprPart.assemble(meshPart, 1.0, 1.0, {});
    REQUIRE(lsPart.offDiagonalMatrix().nNonZeros() > 0);

    NeoFOAM::relax(ls, u, alpha);
    NeoFOAM::relax(lsPart, uPart, alpha);

    const localIdx first = mpiEnviron.rank() * nCellsLocal;
    INFO("rank " << mpiEnviron.rank() << " alpha " << alpha);
    REQUIRE_THAT(
        diagonalOf<ValueType>(lsPart),
        equals(take(diagonalOf<ValueType>(ls), {first, first + nCellsLocal}), Approx {1e-9})
    );
}

// GeometricField::relax() blends the boundary values with the cells, and a processor face holds
// the neighbour rank's cell. The blend must give that face the neighbour's relaxed cell value
// without a halo exchange, so the partitioned relax must equal the serial relax, partitioned.
TEMPLATE_TEST_CASE(
    "Distributed field relaxation gives processor faces the neighbour's relaxed cell",
    "",
    scalar,
    Vec3
)
{
    using ValueType = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());
    const scalar alpha = GENERATE(0.0, 0.3);
    NeoN::mpi::Environment mpiEnviron;
    REQUIRE(mpiEnviron.sizeRank() > 1);

    const localIdx nCells = 12;
    auto mesh = create1DUniformMesh(exec, nCells);
    auto ramp = [&](scalar offset, scalar slope)
    {
        Vector<ValueType> host(SerialExecutor {}, nCells);
        for (localIdx i = 0; i < nCells; ++i)
        {
            host.view()[i] = (offset + slope * static_cast<scalar>(i)) * one<ValueType>();
        }
        return host.copyToExecutor(exec);
    };
    auto bcs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<ValueType>>(mesh);
    fvcc::VolumeField<ValueType> prev(exec, "prev", mesh, ramp(0.0, 1.0), bcs);
    fvcc::VolumeField<ValueType> psi(exec, "psi", mesh, ramp(100.0, 3.0), bcs);
    fill(prev.boundaryData().value(), -1.0 * one<ValueType>());
    fill(psi.boundaryData().value(), 5.0 * one<ValueType>());

    auto meshPart = create1DUniformMeshPart(exec, nCells / mpiEnviron.sizeRank());
    REQUIRE(meshPart.nProcFaces() > 0);
    auto prevPart = detail::oneDPartitionField(prev, meshPart, mpiEnviron);
    auto psiPart = detail::oneDPartitionField(psi, meshPart, mpiEnviron);

    NeoFOAM::relax(psiPart, NeoFOAM::fieldRelaxationSnapshot(prevPart), alpha);
    NeoFOAM::relax(psi, NeoFOAM::fieldRelaxationSnapshot(prev), alpha);
    auto expected = detail::oneDPartitionField(psi, meshPart, mpiEnviron);

    INFO("rank " << mpiEnviron.rank() << " alpha " << alpha);
    REQUIRE_THAT(psiPart.internalVector(), equals(expected.internalVector(), Approx {1e-12}));
    REQUIRE_THAT(
        psiPart.boundaryData().value(),
        equals(expected.boundaryData().value(), Approx {1e-12})
    );
}

} // namespace NeoN
