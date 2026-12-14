// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-FileCopyrightText: 2026 NeoN authors

// Ported from NeoN's test/dsl/relaxation.cpp when relaxation moved from NeoN to NeoFOAM.

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main
#include "common.hpp"

#include "NeoFOAM/relaxation.hpp"

using NeoN::scalar;
using NeoN::sizeType;
using NeoN::localIdx;
using NeoN::toLocalIdx;
using NeoN::Vector;
using NeoN::Vec3;
namespace fvcc = NeoN::finiteVolume::cellCentred;

// ---------------------------------------------------------------------------
// Host-side componentwise helpers (mirror the device helpers in src/relaxation.cpp)
// so the expected values can be hand-computed on the host for every component.
// ---------------------------------------------------------------------------
namespace
{

scalar hostCompMag(scalar v) { return std::abs(v); }
Vec3 hostCompMag(const Vec3& v) { return Vec3(std::abs(v[0]), std::abs(v[1]), std::abs(v[2])); }

scalar hostCompMax(scalar a, scalar b) { return std::max(a, b); }
Vec3 hostCompMax(const Vec3& a, const Vec3& b)
{
    return Vec3(std::max(a[0], b[0]), std::max(a[1], b[1]), std::max(a[2], b[2]));
}

scalar hostCopySign(scalar mag, scalar s) { return (s >= 0) ? mag : -mag; }
Vec3 hostCopySign(const Vec3& mag, const Vec3& s)
{
    return Vec3(hostCopySign(mag[0], s[0]), hostCopySign(mag[1], s[1]), hostCopySign(mag[2], s[2]));
}

// componentwise sign sentinel: +1 / -1 per component, used for the [sign] section.
int sgn(scalar v) { return (v > 0) - (v < 0); }

// Find the flat CSR index of cell c's diagonal entry (col == row) on a host-copied
// matrix view by scanning the row. This is the executor-independent definition and
// avoids depending on FaceToMatrixAddress::copyToHost (whose diagOffset round-trips
// inconsistently for CPU/GPU-sourced systems -- a NeoN infra quirk, out of scope here).
template<typename HostMatrixView>
localIdx hostDiagIdx(const HostMatrixView& m, localIdx c)
{
    for (localIdx idx = m.sparsity.rowOffs[c]; idx < m.sparsity.rowOffs[c + 1]; ++idx)
    {
        if (m.sparsity.colIdxs[idx] == c)
        {
            return idx;
        }
    }
    return -1;
}

// Equal to round-off. The epsilon is explicit because Catch2's default is about 1.2e-5.
void requireEqualToRoundOff(scalar actual, scalar expected)
{
    REQUIRE(actual == Catch::Approx(expected).epsilon(1e-12).margin(1e-12));
}

void requireEqualToRoundOff(const Vec3& actual, const Vec3& expected)
{
    requireEqualToRoundOff(actual[0], expected[0]);
    requireEqualToRoundOff(actual[1], expected[1]);
    requireEqualToRoundOff(actual[2], expected[2]);
}

// A non-trivial constant value with all three Vec3 components distinct, so the
// Vec3 path is exercised per-component.
template<typename T>
T sampleValue(scalar base);
template<>
scalar sampleValue<scalar>(scalar base)
{
    return base;
}
template<>
Vec3 sampleValue<Vec3>(scalar base)
{
    return Vec3(base, 2.0 * base, -3.0 * base);
}

} // namespace

// ---------------------------------------------------------------------------
// Helper: build a synthetic LinearSystem + matching VolumeField on a real
// (tiny) mesh so the kernel has BOTH a FaceToMatrixAddress (createEmptyLinearSystem
// builds one) AND a faceOwners() topology. A raw CSRMatrix(values,...) ctor leaves
// faceToMatrixAddress() null, so a real mesh is mandatory for the kernel under test.
//
// The boundaryMatrix from createEmptyLinearSystem is zero-initialised, so the
// per-cell boundaryDiag is zero for every cell — the sign/noop/clamp sections are
// therefore independent of the boundary path, which keeps the hand-computed
// expected values simple. The diagonal is built NEGATIVE (NeoN convention) with an
// asymmetric, known off-diagonal pattern so componentCopySign and the clamp are
// genuinely exercised (defeats the 1D-uniform blind spot).
// ---------------------------------------------------------------------------
TEMPLATE_TEST_CASE(
    "applyMatrixRelaxation",
    "[relaxation][sign][noop][clamp][fixedpoint][boundary]",
    NeoN::scalar,
    NeoN::Vec3
)
{
    using ValueType = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx nCells = 3;
    auto mesh = NeoN::create1DUniformMesh(exec, nCells);

    // Boundary conditions for the companion VolumeField (one per patch; values
    // are irrelevant — only the mesh topology / internalVector are read).
    std::vector<fvcc::VolumeBoundary<ValueType>> bcs {};
    for (localIdx patchi = 0; patchi < toLocalIdx(mesh.nBoundaries()); ++patchi)
    {
        NeoN::Dictionary dict;
        dict.insert("type", std::string("fixedValue"));
        dict.insert("fixedValue", NeoN::zero<ValueType>());
        bcs.push_back(fvcc::VolumeBoundary<ValueType>(mesh, dict, patchi));
    }

    // Build the synthetic CSR by writing through the view: a NEGATIVE diagonal and
    // an asymmetric off-diagonal pattern. Off-diagonal magnitude per cell is chosen
    // so cell 0 is strongly diagonally dominant (clamp keeps |D_internal|) and cell 2
    // is off-diagonal dominant (clamp uses sumMagOffDiag -- the
    // "sumOff wins" sub-case). Returns the populated LinearSystem + solution field.
    auto buildSystem =
        [&](std::vector<scalar> diagBase, std::vector<scalar> offBase, std::vector<scalar> psiBase)
    {
        auto ls = NeoN::la::createEmptyLinearSystem<ValueType>(mesh);

        auto lsView = ls.view();
        auto matrix = lsView.matrix;
        const auto ma = ls.faceToMatrixAddress()->view(ls.matrix().sparsity()->rowOffs().view());
        const auto [rowOffs, colIdxs] = NeoN::views(ls.matrix().rowOffs(), ls.matrix().colIdxs());

        Vector<ValueType> diagV(exec, nCells);
        Vector<ValueType> offV(exec, nCells);
        {
            auto dh = diagV.copyToHost();
            auto oh = offV.copyToHost();
            for (localIdx c = 0; c < nCells; ++c)
            {
                dh.view()[c] = sampleValue<ValueType>(diagBase[static_cast<sizeType>(c)]);
                oh.view()[c] = sampleValue<ValueType>(offBase[static_cast<sizeType>(c)]);
            }
            diagV = dh.copyToExecutor(exec);
            offV = oh.copyToExecutor(exec);
        }
        const auto diagVals = diagV.view();
        const auto offVals = offV.view();

        NeoN::parallelFor(
            exec,
            {0, nCells},
            NEON_LAMBDA(const localIdx celli) {
                const auto diagIdx = ma.diagIdx(celli);
                for (localIdx idx = rowOffs[celli]; idx < rowOffs[celli + 1]; ++idx)
                {
                    if (idx == diagIdx)
                    {
                        matrix.values[idx] = diagVals[celli];
                    }
                    else
                    {
                        matrix.values[idx] = offVals[celli];
                    }
                }
            },
            "buildSyntheticCSR"
        );
        // Fence so the (possibly async) build kernel finishes reading diagVals/offVals
        // before those local Vectors are destroyed when this lambda returns. Without
        // this, the CPU-threads / GPU backends read freed memory (Serial is synchronous,
        // so it accidentally passes).
        NeoN::fence(exec);

        Vector<ValueType> psi(exec, nCells);
        {
            auto ph = psi.copyToHost();
            for (localIdx c = 0; c < nCells; ++c)
            {
                ph.view()[c] = sampleValue<ValueType>(psiBase[static_cast<sizeType>(c)]);
            }
            psi = ph.copyToExecutor(exec);
        }
        fvcc::VolumeField<ValueType> solution(exec, "psi", mesh, psi, bcs);

        return std::make_pair(std::move(ls), std::move(solution));
    };

    SECTION("sign preservation on " + execName)
    {
        // Negative diagonal, asymmetric off-diagonals. alpha = 0.5.
        auto [ls, solution] = buildSystem({-4.0, -5.0, -1.0}, {1.0, -2.0, 3.0}, {0.7, -0.3, 0.5});

        auto before = ls.copyToHost();
        auto beforeView = before.view();
        std::vector<ValueType> diagBefore(nCells);
        for (localIdx c = 0; c < nCells; ++c)
        {
            diagBefore[static_cast<sizeType>(c)] =
                beforeView.matrix.values[hostDiagIdx(beforeView.matrix, c)];
        }

        NeoFOAM::relax(ls, solution, 0.5);

        auto after = ls.copyToHost();
        auto afterView = after.view();
        for (localIdx c = 0; c < nCells; ++c)
        {
            const ValueType d0 = diagBefore[static_cast<sizeType>(c)];
            const ValueType d1 = afterView.matrix.values[hostDiagIdx(afterView.matrix, c)];
            INFO("cell " << c << " diag before/after");
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(sgn(d1) == sgn(d0));
            }
            else
            {
                REQUIRE(sgn(d1[0]) == sgn(d0[0]));
                REQUIRE(sgn(d1[1]) == sgn(d0[1]));
                REQUIRE(sgn(d1[2]) == sgn(d0[2]));
            }
        }
    }

    SECTION("a row of the opposite sign is relaxed with the system's sign on " + execName)
    {
        // Cell 2's diagonal has the opposite sign of the summed diagonal. As fvMatrix::relax()
        // does, every relaxed row gets the system's sign, so cell 2 flips.
        auto [ls, solution] = buildSystem({-4.0, -5.0, 1.0}, {1.0, -2.0, 3.0}, {0.7, -0.3, 0.5});

        auto before = ls.copyToHost();
        auto beforeView = before.view();
        ValueType sumDiag = NeoN::zero<ValueType>();
        for (localIdx c = 0; c < nCells; ++c)
        {
            sumDiag = sumDiag + beforeView.matrix.values[hostDiagIdx(beforeView.matrix, c)];
        }

        NeoFOAM::relax(ls, solution, 0.5);

        auto after = ls.copyToHost();
        auto afterView = after.view();
        for (localIdx c = 0; c < nCells; ++c)
        {
            const ValueType d1 = afterView.matrix.values[hostDiagIdx(afterView.matrix, c)];
            INFO("cell " << c);
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(sgn(d1) == sgn(sumDiag));
            }
            else
            {
                REQUIRE(sgn(d1[0]) == sgn(sumDiag[0]));
                REQUIRE(sgn(d1[1]) == sgn(sumDiag[1]));
                REQUIRE(sgn(d1[2]) == sgn(sumDiag[2]));
            }
        }
    }

    SECTION("alpha==1 only applies the dominance clamp on " + execName)
    {
        // fvMatrix::relax(1) still makes the matrix diagonally dominant: cells 0 and 1 are
        // dominant and stay unchanged, cell 2 (|D| = 1 < sumOff = 3) is clamped.
        auto [ls, solution] = buildSystem({-4.0, -5.0, -1.0}, {1.0, -2.0, 3.0}, {0.7, -0.3, 0.5});

        // Give rhs a non-trivial value so a regressed guard touching rhs is caught.
        {
            auto rhsH = ls.rhs().copyToHost();
            for (localIdx c = 0; c < nCells; ++c)
            {
                rhsH.view()[c] = sampleValue<ValueType>(static_cast<scalar>(c) + 1.5);
            }
            ls.rhs() = rhsH.copyToExecutor(exec);
        }

        auto before = ls.copyToHost();
        auto beforeView = before.view();
        std::vector<ValueType> valuesBefore(static_cast<sizeType>(beforeView.matrix.values.size()));
        for (localIdx i = 0; i < beforeView.matrix.values.size(); ++i)
        {
            valuesBefore[static_cast<sizeType>(i)] = beforeView.matrix.values[i];
        }
        std::vector<ValueType> rhsBefore(static_cast<sizeType>(nCells));
        for (localIdx c = 0; c < nCells; ++c)
        {
            rhsBefore[static_cast<sizeType>(c)] = beforeView.rhs[c];
        }
        const localIdx clampedDiag = hostDiagIdx(beforeView.matrix, 2);
        ValueType sumOff = NeoN::zero<ValueType>();
        for (localIdx idx = beforeView.matrix.sparsity.rowOffs[2];
             idx < beforeView.matrix.sparsity.rowOffs[3];
             ++idx)
        {
            if (idx != clampedDiag) sumOff = sumOff + hostCompMag(beforeView.matrix.values[idx]);
        }
        ValueType sumDiag = NeoN::zero<ValueType>();
        for (localIdx c = 0; c < nCells; ++c)
        {
            sumDiag = sumDiag + beforeView.matrix.values[hostDiagIdx(beforeView.matrix, c)];
        }
        const ValueType d0 = valuesBefore[static_cast<sizeType>(clampedDiag)];
        const ValueType clamped = hostCopySign(hostCompMax(hostCompMag(d0), sumOff), sumDiag);

        NeoFOAM::relax(ls, solution, 1.0);

        auto after = ls.copyToHost();
        auto afterView = after.view();
        // Every untouched entry is unchanged, to round-off.
        for (localIdx i = 0; i < afterView.matrix.values.size(); ++i)
        {
            if (i == clampedDiag) continue;
            requireEqualToRoundOff(
                afterView.matrix.values[i],
                valuesBefore[static_cast<sizeType>(i)]
            );
        }
        for (localIdx c = 0; c < 2; ++c)
        {
            requireEqualToRoundOff(afterView.rhs[c], rhsBefore[static_cast<sizeType>(c)]);
        }
        const ValueType got = afterView.matrix.values[clampedDiag];
        if constexpr (std::is_same_v<ValueType, scalar>)
        {
            // the source correction keeps the fixed point: rhs += (D_clamped - D) * psi
            const scalar expectedRhs = rhsBefore[2] + (clamped - d0) * 0.5;
            REQUIRE(got == Catch::Approx(clamped).margin(1e-12));
            REQUIRE(afterView.rhs[2] == Catch::Approx(expectedRhs).margin(1e-12));
        }
        else
        {
            for (int cmpt = 0; cmpt < 3; ++cmpt)
            {
                REQUIRE(got[cmpt] == Catch::Approx(clamped[cmpt]).margin(1e-12));
            }
        }

        // alpha == 0 must leave the matrix unchanged (Discretion alpha<=0 guard).
        auto before0 = ls.copyToHost();
        auto before0View = before0.view();
        std::vector<ValueType> valuesBefore0(static_cast<sizeType>(before0View.matrix.values.size())
        );
        for (localIdx i = 0; i < before0View.matrix.values.size(); ++i)
        {
            valuesBefore0[static_cast<sizeType>(i)] = before0View.matrix.values[i];
        }
        NeoFOAM::relax(ls, solution, 0.0);
        auto after0 = ls.copyToHost();
        auto after0View = after0.view();
        for (localIdx i = 0; i < after0View.matrix.values.size(); ++i)
        {
            requireEqualToRoundOff(
                after0View.matrix.values[i],
                valuesBefore0[static_cast<sizeType>(i)]
            );
        }
    }

    SECTION("nonzero boundaryDiag does not perturb the augmented-diag scaling on " + execName)
    {
        // The other sections build on createEmptyLinearSystem whose boundaryMatrix is
        // zero-initialised (boundaryDiag == 0), so the boundary path is untested there. Here we
        // populate the boundaryMatrix COO with NONZERO values through the view so each owner cell
        // has boundaryDiag != 0.
        //
        // The kernel relaxes the WHOLE augmented diagonal (boundary already baked into D_aug at
        // assembly) by 1/alpha and does NOT reconstruct/re-add the boundary diagonal, so the
        // relaxed augmented diagonal must satisfy
        //   matrix.diag(cell) == copySign(max(|D_aug|, sumOff)/alpha, D_aug)
        // INDEPENDENT of boundaryDiag.
        const scalar alpha = 0.7;
        const scalar invAlpha = 1.0 / alpha;

        std::vector<scalar> diagBase {-4.0, -5.0, -6.0};
        std::vector<scalar> offBase {1.0, 1.0, 1.0};
        std::vector<scalar> psiBase {0.0, 0.0, 0.0}; // psi=0: isolate the diagonal algebra
        auto [ls, solution] = buildSystem(diagBase, offBase, psiBase);

        // Populate the boundaryMatrix COO with nonzero values (one per boundary face). The
        // owner cell of each face is stored in the COO sparsity rowOffs (same convention
        // removeBoundaryContributions reads). create1DUniformMesh has real boundary faces
        // (the two end cells), so nBoundaryFaces > 0 here.
        const localIdx nbf = ls.boundaryMatrix().values().size();
        REQUIRE(nbf > 0); // create1DUniformMesh must expose physical boundary faces
        {
            auto bvH = ls.boundaryMatrix().values().copyToHost();
            for (localIdx f = 0; f < nbf; ++f)
            {
                // Distinct, sign-mixed boundary contributions so the per-component Vec3
                // path and the +/- reconstruct are genuinely exercised.
                bvH.view()[f] = sampleValue<ValueType>(0.25 * (static_cast<scalar>(f) + 1.0));
            }
            ls.boundaryMatrix().values() = bvH.copyToExecutor(exec);
        }

        // Capture D_aug (boundary-baked) and sumOff from the assembled CSR before relaxation.
        auto before = ls.copyToHost();
        auto beforeView = before.view();
        std::vector<ValueType> dAug(nCells), sumOff(nCells, NeoN::zero<ValueType>());
        for (localIdx c = 0; c < nCells; ++c)
        {
            const auto diagIdx = hostDiagIdx(beforeView.matrix, c);
            dAug[static_cast<sizeType>(c)] = beforeView.matrix.values[diagIdx];
            for (localIdx idx = beforeView.matrix.sparsity.rowOffs[c];
                 idx < beforeView.matrix.sparsity.rowOffs[c + 1];
                 ++idx)
            {
                if (idx != diagIdx)
                {
                    sumOff[static_cast<sizeType>(c)] = sumOff[static_cast<sizeType>(c)]
                                                     + hostCompMag(beforeView.matrix.values[idx]);
                }
            }
        }

        NeoFOAM::relax(ls, solution, alpha);

        // The kernel scales the augmented diagonal (boundary contributions baked into D_aug at
        // assembly) by 1/alpha under the dominance clamp. The relaxed augmented diagonal equals
        //   copySign(max(|D_aug|, sumOff)/alpha, D_aug)
        // independent of the nonzero boundaryMatrix populated above.
        auto relaxedH = ls.copyToHost();
        auto relaxedView = relaxedH.view();
        for (localIdx c = 0; c < nCells; ++c)
        {
            const ValueType dDom = hostCompMax(
                hostCompMag(dAug[static_cast<sizeType>(c)]),
                sumOff[static_cast<sizeType>(c)]
            );
            const ValueType expected =
                hostCopySign(invAlpha * dDom, dAug[static_cast<sizeType>(c)]);
            const ValueType got = relaxedView.matrix.values[hostDiagIdx(relaxedView.matrix, c)];
            INFO("nonzero-boundary cell " << c);
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(got == Catch::Approx(expected).margin(1e-12));
            }
            else
            {
                REQUIRE(got[0] == Catch::Approx(expected[0]).margin(1e-12));
                REQUIRE(got[1] == Catch::Approx(expected[1]).margin(1e-12));
                REQUIRE(got[2] == Catch::Approx(expected[2]).margin(1e-12));
            }
        }
    }

    SECTION("a negative boundary coefficient enters the clamp by magnitude on " + execName)
    {
        // fvMatrix::relax() adds a non-coupled boundary face's internal coefficient iC to the
        // diagonal as |iC| before the dominance clamp and subtracts it signed afterwards, so
        // an iC < 0 (inflow through a zeroGradient outlet) raises the clamped diagonal by 2|iC|.
        const scalar alpha = 0.5;
        auto [ls, solution] = buildSystem({-4.0, -5.0, -6.0}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        {
            // boundaryMatrix stores the negated diagonal contribution, so a value with the sign
            // of the diagonal is a negative iC, in every component.
            auto bvH = ls.boundaryMatrix().values().copyToHost();
            auto ownersH = mesh.boundaryMesh().faceOwners().copyToHost();
            REQUIRE(ownersH.view()[0] == 0);
            bvH.view()[0] = sampleValue<ValueType>(-0.5);
            ls.boundaryMatrix().values() = bvH.copyToExecutor(exec);
        }

        NeoFOAM::relax(ls, solution, alpha);

        auto relaxedH = ls.copyToHost();
        auto relaxedView = relaxedH.view();
        // cell 0: fvMatrix::relax clamps |4 + 2*0.5| = 5 against sumOff = 1; the other cells
        // keep max(|D|, sumOff).
        const std::vector<scalar> expected {-5.0 / alpha, -5.0 / alpha, -6.0 / alpha};
        for (localIdx c = 0; c < nCells; ++c)
        {
            INFO("cell " << c);
            requireEqualToRoundOff(
                relaxedView.matrix.values[hostDiagIdx(relaxedView.matrix, c)],
                sampleValue<ValueType>(expected[static_cast<sizeType>(c)])
            );
        }
    }

    SECTION("an off-process coefficient enters the clamp by magnitude on " + execName)
    {
        // fvMatrix::relax() adds |coupled coefficient| to sumOff, so a processor-face neighbour
        // counts in the dominance clamp like a local one. Cell 0 gets one off-process
        // coefficient (row 0) that makes its row off-diagonal dominant.
        const scalar alpha = 0.5;
        auto [ls, solution] = buildSystem({-4.0, -5.0, -6.0}, {1.0, 1.0, 1.0}, {0.0, 0.0, 0.0});
        const ValueType remote = sampleValue<ValueType>(7.0);
        {
            using OffDiagonal = std::remove_cvref_t<decltype(ls.offDiagonalMatrix())>;
            using Sparsity = typename OffDiagonal::MatrixSparsityType;
            using Index = typename Sparsity::SparsityIndexType;
            auto sparsity = std::make_shared<const Sparsity>(
                Vector<Index>(exec, std::vector<Index> {0}),
                Vector<Index>(exec, std::vector<Index> {0}),
                NeoN::la::Dimensions {nCells, nCells}
            );
            ls.offDiagonalMatrix() =
                OffDiagonal(Vector<ValueType>(exec, std::vector<ValueType> {remote}), sparsity);
        }

        auto before = ls.copyToHost();
        auto beforeView = before.view();
        ValueType sumDiag = NeoN::zero<ValueType>();
        for (localIdx c = 0; c < nCells; ++c)
        {
            sumDiag = sumDiag + beforeView.matrix.values[hostDiagIdx(beforeView.matrix, c)];
        }

        NeoFOAM::relax(ls, solution, alpha);

        auto after = ls.copyToHost();
        auto afterView = after.view();
        for (localIdx c = 0; c < nCells; ++c)
        {
            const localIdx diagIdx = hostDiagIdx(beforeView.matrix, c);
            ValueType sumOff = c == 0 ? hostCompMag(remote) : NeoN::zero<ValueType>();
            for (localIdx idx = beforeView.matrix.sparsity.rowOffs[c];
                 idx < beforeView.matrix.sparsity.rowOffs[c + 1];
                 ++idx)
            {
                if (idx != diagIdx) sumOff = sumOff + hostCompMag(beforeView.matrix.values[idx]);
            }
            const ValueType expected = hostCopySign(
                hostCompMax(hostCompMag(beforeView.matrix.values[diagIdx]), sumOff) * (1.0 / alpha),
                sumDiag
            );
            const ValueType got = afterView.matrix.values[diagIdx];
            INFO("cell " << c);
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(got == Catch::Approx(expected).margin(1e-12));
            }
            else
            {
                for (int cmpt = 0; cmpt < 3; ++cmpt)
                {
                    REQUIRE(got[cmpt] == Catch::Approx(expected[cmpt]).margin(1e-12));
                }
            }
        }
        // cell 0 is clamped by the off-process coefficient: |D| = 4 < 1 + 7
        requireEqualToRoundOff(
            hostCompMag(afterView.matrix.values[hostDiagIdx(afterView.matrix, 0)]),
            hostCompMag(sampleValue<ValueType>(8.0 / alpha))
        );
    }

    SECTION("clamp formula (dominant + sumOff-wins) on " + execName)
    {
        const scalar alpha = 0.5;
        const scalar invAlpha = 1.0 / alpha;

        // cell 0: |D_internal| = 4 > sumOff (2*|1| = 2)        -> diagonal dominant branch
        // cell 1: |D_internal| = 5 > sumOff (3*|2| = 6)? 5 < 6 -> sumOff-wins branch
        // cell 2: |D_internal| = 1 < sumOff (2*|3| = 6)        -> sumOff-wins branch
        // (off-diagonal count per cell depends on the CSR; computed from the matrix below.)
        std::vector<scalar> diagBase {-4.0, -5.0, -1.0};
        std::vector<scalar> offBase {1.0, 2.0, 3.0};
        std::vector<scalar> psiBase {0.0, 0.0, 0.0}; // psi=0 -> no source correction noise here
        auto [ls, solution] = buildSystem(diagBase, offBase, psiBase);

        // Capture the assembled CSR to hand-compute expected per cell.
        auto before = ls.copyToHost();
        auto beforeView = before.view();

        std::vector<ValueType> dAug(nCells), sumOff(nCells, NeoN::zero<ValueType>());
        for (localIdx c = 0; c < nCells; ++c)
        {
            const auto diagIdx = hostDiagIdx(beforeView.matrix, c);
            dAug[static_cast<sizeType>(c)] = beforeView.matrix.values[diagIdx];
            for (localIdx idx = beforeView.matrix.sparsity.rowOffs[c];
                 idx < beforeView.matrix.sparsity.rowOffs[c + 1];
                 ++idx)
            {
                if (idx != diagIdx)
                {
                    sumOff[static_cast<sizeType>(c)] = sumOff[static_cast<sizeType>(c)]
                                                     + hostCompMag(beforeView.matrix.values[idx]);
                }
            }
        }

        NeoFOAM::relax(ls, solution, alpha);

        auto after = ls.copyToHost();
        auto afterView = after.view();
        for (localIdx c = 0; c < nCells; ++c)
        {
            // boundaryDiag == 0 here, so D_internal == D_aug.
            const ValueType dInternal = dAug[static_cast<sizeType>(c)];
            const ValueType dDom =
                hostCompMax(hostCompMag(dInternal), sumOff[static_cast<sizeType>(c)]);
            const ValueType expected = hostCopySign(invAlpha * dDom, dInternal);
            const ValueType got = afterView.matrix.values[hostDiagIdx(afterView.matrix, c)];
            INFO("clamp cell " << c);
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(got == Catch::Approx(expected).margin(1e-12));
            }
            else
            {
                REQUIRE(got[0] == Catch::Approx(expected[0]).margin(1e-12));
                REQUIRE(got[1] == Catch::Approx(expected[1]).margin(1e-12));
                REQUIRE(got[2] == Catch::Approx(expected[2]).margin(1e-12));
            }
        }
    }

#if NF_WITH_GINKGO
    SECTION("fixedpoint invariance on " + execName)
    {
        // Build a diagonally dominant, negative-diagonal system. Choose a known x*,
        // set rhs = A_aug * x* so the UNRELAXED system has x* as its exact solution.
        // After relaxation the source correction (D_relaxed - D_aug) * x* is added, so
        // the relaxed system A' x = b' also has x* as fixed point. Solve and assert x*.
        std::vector<scalar> xStarBase {1.0, -2.0, 3.0};
        auto [ls, solution] =
            buildSystem({-4.0, -5.0, -6.0}, {1.0, 1.0, 1.0}, xStarBase); // dominant rows

        // psi_prev (solution.internalVector()) is x* -> the fixed point we test.
        // Compute rhs = A_aug * x* on host from the assembled CSR.
        auto sysH = ls.copyToHost();
        auto sysView = sysH.view();
        Vector<ValueType> xStar(exec, nCells);
        {
            auto xh = xStar.copyToHost();
            for (localIdx c = 0; c < nCells; ++c)
            {
                xh.view()[c] = sampleValue<ValueType>(xStarBase[static_cast<sizeType>(c)]);
            }
            xStar = xh.copyToExecutor(exec);
        }
        auto xStarH = xStar.copyToHost();

        {
            auto rhsH = ls.rhs().copyToHost();
            for (localIdx c = 0; c < nCells; ++c)
            {
                ValueType acc = NeoN::zero<ValueType>();
                for (localIdx idx = sysView.matrix.sparsity.rowOffs[c];
                     idx < sysView.matrix.sparsity.rowOffs[c + 1];
                     ++idx)
                {
                    const localIdx col = sysView.matrix.sparsity.colIdxs[idx];
                    // componentwise product (matches the kernel's * semantics for Vec3).
                    acc = acc + sysView.matrix.values[idx] * xStarH.view()[col];
                }
                rhsH.view()[c] = acc;
            }
            ls.rhs() = rhsH.copyToExecutor(exec);
        }

        // Relax (alpha = 0.5). The source correction must keep x* stationary.
        NeoFOAM::relax(ls, solution, 0.5);

        NeoN::Dictionary solverDict {
            {{"solver", std::string {"Ginkgo"}},
             {"type", "solver::Bicgstab"},
             {"criteria", NeoN::Dictionary {{{"iteration", 200}, {"relative_residual_norm", 1e-12}}}
             }}
        };
        auto solver = NeoN::la::Solver(exec, solverDict);

        Vector<ValueType> x(exec, nCells, NeoN::zero<ValueType>());
        solver.solve(ls, x);

        auto xH = x.copyToHost();
        for (localIdx c = 0; c < nCells; ++c)
        {
            INFO("fixedpoint cell " << c);
            if constexpr (std::is_same_v<ValueType, scalar>)
            {
                REQUIRE(xH.view()[c] == Catch::Approx(xStarH.view()[c]).margin(1e-9));
            }
            else
            {
                REQUIRE(xH.view()[c][0] == Catch::Approx(xStarH.view()[c][0]).margin(1e-9));
                REQUIRE(xH.view()[c][1] == Catch::Approx(xStarH.view()[c][1]).margin(1e-9));
                REQUIRE(xH.view()[c][2] == Catch::Approx(xStarH.view()[c][2]).margin(1e-9));
            }
        }
    }
#endif // NF_WITH_GINKGO
}

// ---------------------------------------------------------------------------
// Field (explicit) under-relaxation: NeoFOAM::relax(psi, prev, alpha) with the previous iterate
// from NeoFOAM::fieldRelaxationSnapshot(psi).
//
// As GeometricField::relax(alpha): internal AND boundary values blend toward the previous
// iterate, psi = prev + alpha*(psi - prev), without re-evaluating the boundary. alpha == 0
// restores prev, alpha == 1 leaves psi unchanged, alpha < 0 throws. The patches are fixedGradient,
// so their values follow the internal field when correctBoundaryConditions() runs between
// snapshot and relax, as after a pressure solve. TEMPLATE on scalar+Vec3, GENERATE over all
// executors, NeoN::fence before every host read, the host recompute as the oracle.
// ---------------------------------------------------------------------------
namespace
{

template<typename ValueType>
std::vector<ValueType> hostValues(const Vector<ValueType>& vector)
{
    auto host = vector.copyToHost();
    auto view = host.view();
    return std::vector<ValueType>(view.begin(), view.end());
}

template<typename ValueType>
void requireEqualToRoundOff(
    const std::vector<ValueType>& actual,
    const std::vector<ValueType>& expected
)
{
    REQUIRE(actual.size() == expected.size());
    for (sizeType i = 0; i < actual.size(); ++i)
    {
        INFO("entry " << i);
        requireEqualToRoundOff(actual[i], expected[i]);
    }
}

// expected = prev + alpha*(cur - prev), recomputed on the host.
template<typename ValueType>
void requireBlend(
    const std::vector<ValueType>& actual,
    const std::vector<ValueType>& prev,
    const std::vector<ValueType>& cur,
    scalar alpha
)
{
    REQUIRE(actual.size() == prev.size());
    for (sizeType i = 0; i < actual.size(); ++i)
    {
        const ValueType expected = prev[i] + alpha * (cur[i] - prev[i]);
        INFO("entry " << i << " alpha " << alpha);
        if constexpr (std::is_same_v<ValueType, scalar>)
        {
            REQUIRE(actual[i] == Catch::Approx(expected).margin(1e-12));
        }
        else
        {
            REQUIRE(actual[i][0] == Catch::Approx(expected[0]).margin(1e-12));
            REQUIRE(actual[i][1] == Catch::Approx(expected[1]).margin(1e-12));
            REQUIRE(actual[i][2] == Catch::Approx(expected[2]).margin(1e-12));
        }
    }
}

} // namespace

TEMPLATE_TEST_CASE(
    "field relaxation",
    "[relaxation][fieldrelax][snapshot][noop]",
    NeoN::scalar,
    NeoN::Vec3
)
{
    using ValueType = TestType;
    auto [execName, exec] = GENERATE(allAvailableExecutor());

    const localIdx nCells = 3;
    auto mesh = NeoN::create1DUniformMesh(exec, nCells);

    std::vector<fvcc::VolumeBoundary<ValueType>> bcs {};
    for (localIdx patchi = 0; patchi < toLocalIdx(mesh.nBoundaries()); ++patchi)
    {
        NeoN::Dictionary dict;
        dict.insert("type", std::string("fixedGradient"));
        dict.insert("fixedGradient", sampleValue<ValueType>(2.0));
        bcs.push_back(fvcc::VolumeBoundary<ValueType>(mesh, dict, patchi));
    }

    auto setInternal = [&](fvcc::VolumeField<ValueType>& field, std::vector<scalar> base)
    {
        auto host = field.internalVector().copyToHost();
        for (localIdx c = 0; c < nCells; ++c)
        {
            host.view()[c] = sampleValue<ValueType>(base[static_cast<sizeType>(c)]);
        }
        field.internalVector() = host.copyToExecutor(exec);
        field.correctBoundaryConditions();
        NeoN::fence(exec);
    };

    fvcc::VolumeField<ValueType> solution(exec, "psi", mesh, bcs);
    setInternal(solution, {0.7, -0.3, 0.5});

    SECTION("blends internal and boundary values toward the previous iterate on " + execName)
    {
        const scalar alpha = 0.5;
        auto prev = NeoFOAM::fieldRelaxationSnapshot(solution);
        const auto prevInternal = hostValues(solution.internalVector());
        const auto prevBoundary = hostValues(solution.boundaryData().value());

        setInternal(solution, {1.7, 1.7, -1.0}); // the "solved" state, its patches re-evaluated
        const auto curInternal = hostValues(solution.internalVector());
        const auto curBoundary = hostValues(solution.boundaryData().value());

        NeoFOAM::relax(solution, prev, alpha);
        NeoN::fence(exec);

        requireBlend(hostValues(solution.internalVector()), prevInternal, curInternal, alpha);
        requireBlend(hostValues(solution.boundaryData().value()), prevBoundary, curBoundary, alpha);
    }

    SECTION("alpha == 0 restores the previous iterate on " + execName)
    {
        auto prev = NeoFOAM::fieldRelaxationSnapshot(solution);
        const auto prevInternal = hostValues(solution.internalVector());
        const auto prevBoundary = hostValues(solution.boundaryData().value());
        setInternal(solution, {1.7, 1.7, -1.0});

        NeoFOAM::relax(solution, prev, 0.0);
        NeoN::fence(exec);

        requireEqualToRoundOff(hostValues(solution.internalVector()), prevInternal);
        requireEqualToRoundOff(hostValues(solution.boundaryData().value()), prevBoundary);
    }

    SECTION("the snapshot is an independent deep copy on " + execName)
    {
        auto prev = NeoFOAM::fieldRelaxationSnapshot(solution);
        const auto internal = hostValues(solution.internalVector());
        const auto boundary = hostValues(solution.boundaryData().value());

        setInternal(solution, {-9.0, -18.0, -27.0});

        requireEqualToRoundOff(hostValues(prev.internal), internal);
        requireEqualToRoundOff(hostValues(prev.boundary), boundary);
    }

    SECTION("alpha == 1 leaves the field unchanged and alpha < 0 throws on " + execName)
    {
        // prev != current, so a blend toward prev would show.
        auto prev = NeoFOAM::fieldRelaxationSnapshot(solution);
        setInternal(solution, {0.123456789, -0.3, 0.987654321});
        const auto internal = hostValues(solution.internalVector());
        const auto boundary = hostValues(solution.boundaryData().value());

        const scalar alpha = GENERATE(1.0, -0.5);
        if (alpha < 0.0)
        {
            REQUIRE_THROWS_AS(NeoFOAM::relax(solution, prev, alpha), NeoN::NeoNException);
        }
        else
        {
            NeoFOAM::relax(solution, prev, alpha);
        }
        NeoN::fence(exec);

        requireEqualToRoundOff(hostValues(solution.internalVector()), internal);
        requireEqualToRoundOff(hostValues(solution.boundaryData().value()), boundary);
    }
}
