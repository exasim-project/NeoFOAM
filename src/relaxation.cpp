// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Defined here rather than inline in the header: nvcc's extended-lambda wrappers of NEON_LAMBDA
// kernels are not ODR-safe across translation units (see auxiliary/bound.hpp).

#include "NeoFOAM/relaxation.hpp"

#include <type_traits>

#include "NeoN/core/error.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/dsl/solver.hpp" // componentMag, componentMax, componentCopySign
#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/operators.hpp"
#endif

namespace NeoFOAM
{

namespace dsl = NeoN::dsl;
namespace fvcc = NeoN::finiteVolume::cellCentred;
using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Vec3;
using NeoN::Vector;

namespace
{

KOKKOS_INLINE_FUNCTION scalar componentOf(const scalar value, int) { return value; }

KOKKOS_INLINE_FUNCTION scalar componentOf(const Vec3& value, const int cmpt) { return value[cmpt]; }

/* The sign of the diagonal summed over all ranks, per component.
 *
 * fvMatrix::relax() makes every relaxed diagonal positive, so a row that came out negative
 * (convection dominated, not diagonally dominant) is relaxed as a positive one. NeoN also
 * assembles systems with the opposite overall sign, so the sign is taken from the summed
 * diagonal rather than assumed; summing over all ranks keeps it independent of the
 * decomposition.
 */
template<typename MatrixValueType, typename RHSValueType>
MatrixValueType systemSign(
    const NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& ls,
    [[maybe_unused]] const fvcc::VolumeField<RHSValueType>& psi
)
{
    constexpr int nComponents = std::is_same_v<MatrixValueType, Vec3> ? 3 : 1;
    const auto values = ls.matrix().values().view();
    const auto address = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());

    scalar sums[nComponents] = {};
    for (int cmpt = 0; cmpt < nComponents; ++cmpt)
    {
        NeoN::parallelReduce(
            ls.exec(),
            {0, ls.rhs().size()},
            NEON_LAMBDA(const localIdx row, scalar& sum) {
                sum += componentOf(values[address.diagIdx(row)], cmpt);
            },
            sums[cmpt]
        );
#ifdef NF_WITH_MPI_SUPPORT
        if (psi.mesh().boundaryMesh().isDistributed())
        {
            NeoN::mpi::allReduce(sums[cmpt], NeoN::mpi::ReduceOp::Sum, ls.commPattern().env.comm());
        }
#endif
    }

    const auto one = NeoN::one<MatrixValueType>();
    if constexpr (nComponents == 1) return dsl::componentCopySign(one, sums[0]);
    else
        return dsl::componentCopySign(one, Vec3(sums[0], sums[1], sums[2]));
}

/* Per row, the sum of |coefficient| over its processor faces. fvMatrix::relax() adds |coupled
 * coefficient| to sumOff, so the off-process neighbours count in the clamp like local ones.
 */
template<typename MatrixValueType, typename RHSValueType>
Vector<MatrixValueType>
sumOffProcessMagnitudes(const NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& ls)
{
    const auto& offDiagonal = ls.offDiagonalMatrix();
    Vector<MatrixValueType> sumOff(ls.exec(), ls.rhs().size(), NeoN::zero<MatrixValueType>());
    const auto [sumOffV, rows, values] =
        NeoN::views(sumOff, offDiagonal.sparsity()->rowIdxs(), offDiagonal.values());
    NeoN::parallelFor(
        ls.exec(),
        {0, offDiagonal.nNonZeros()},
        NEON_LAMBDA(const localIdx i) {
            Kokkos::atomic_add(&sumOffV[rows[i]], dsl::componentMag(values[i]));
        },
        "NeoFOAM::relax::sumOffProcess"
    );
    return sumOff;
}

/* Per row, what the assembled diagonal lacks of the one the dominance clamp sees.
 *
 * fvMatrix::relax() adds each physical boundary face's internal coefficient iC to the diagonal
 * by magnitude before the clamp and removes it signed afterwards, so a negative iC (inflow
 * through a zeroGradient outlet) raises the clamped diagonal by |iC| - iC. The assembled diagonal
 * already holds iC signed. Processor faces enter signed, as in OpenFOAM.
 */
template<typename MatrixValueType, typename RHSValueType>
Vector<MatrixValueType> boundaryExcess(
    const NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& ls,
    const NeoN::UnstructuredMesh& mesh,
    const MatrixValueType& sign
)
{
    Vector<MatrixValueType> excess(ls.exec(), ls.rhs().size(), NeoN::zero<MatrixValueType>());
    const auto [excessV, cells, values] =
        NeoN::views(excess, mesh.boundaryMesh().faceOwners(), ls.boundaryMatrix().values());
    NeoN::parallelFor(
        ls.exec(),
        {0, mesh.nBoundaryFaces()}, // the physical faces; processor faces follow them
        NEON_LAMBDA(const localIdx facei) {
            // NeoN stores the negated diagonal contribution
            const MatrixValueType iC = -1.0 * (sign * values[facei]);
            Kokkos::atomic_add(&excessV[cells[facei]], dsl::componentMag(iC) - iC);
        },
        "NeoFOAM::relax::boundaryExcess"
    );
    return excess;
}

} // namespace

template<typename MatrixValueType, typename RHSValueType>
void relax(
    NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& ls,
    const fvcc::VolumeField<RHSValueType>& psi,
    const scalar alpha
)
{
    if (alpha <= 0.0) return;

    const scalar invAlpha = 1.0 / alpha;
    const auto sign = systemSign(ls, psi);
    const auto sumOffProcess = sumOffProcessMagnitudes(ls);
    const auto excess = boundaryExcess(ls, psi.mesh(), sign);

    const auto address = ls.faceToMatrixAddress()->view(ls.matrix().rowOffs().view());
    const auto [rowOffs, colIdxs] = NeoN::views(ls.matrix().rowOffs(), ls.matrix().colIdxs());
    const auto [values, rhs] = NeoN::views(ls.matrix().values(), ls.rhs());
    const auto [field, sumOffProcessV, excessV] =
        NeoN::views(psi.internalVector(), sumOffProcess, excess);

    NeoN::parallelFor(
        ls.exec(),
        {0, ls.rhs().size()},
        NEON_LAMBDA(const localIdx row) {
            auto sumOff = NeoN::zero<MatrixValueType>();
            for (localIdx i = rowOffs[row]; i < rowOffs[row + 1]; ++i)
            {
                if (colIdxs[i] != row) sumOff = sumOff + dsl::componentMag(values[i]);
            }
            sumOff = sumOff + sumOffProcessV[row];

            auto& diag = values[address.diagIdx(row)];
            const auto dominant =
                dsl::componentMax(dsl::componentMag(sign * diag + excessV[row]), sumOff);
            const auto relaxed = dsl::componentCopySign(dominant * invAlpha, sign);
            rhs[row] = rhs[row] + (relaxed - diag) * field[row];
            diag = relaxed;
        },
        "NeoFOAM::relax(LinearSystem)"
    );
}

template<typename ValueType>
FieldRelaxationSnapshot<ValueType> fieldRelaxationSnapshot(const fvcc::VolumeField<ValueType>& psi)
{
    return {Vector<ValueType>(psi.internalVector()), Vector<ValueType>(psi.boundaryData().value())};
}

namespace
{

template<typename ValueType>
void blend(Vector<ValueType>& current, const Vector<ValueType>& previous, scalar alpha)
{
    NF_ASSERT(
        current.size() == previous.size(),
        "relax: field and previous iterate differ in size"
    );
    auto [cur, prev] = NeoN::views(current, previous);
    NeoN::parallelFor(
        current.exec(),
        {0, current.size()},
        NEON_LAMBDA(const localIdx i) { cur[i] = prev[i] + alpha * (cur[i] - prev[i]); },
        "NeoFOAM::relax(VolumeField)"
    );
}

} // namespace

template<typename ValueType>
void relax(
    fvcc::VolumeField<ValueType>& psi,
    const FieldRelaxationSnapshot<ValueType>& prev,
    const scalar alpha
)
{
    NF_ASSERT_THROW(alpha >= 0.0, "relax: negative field relaxation factor " << alpha);
    if (alpha == 1.0) return;

    blend(psi.internalVector(), prev.internal, alpha);
    blend(psi.boundaryData().value(), prev.boundary, alpha);
}

template void relax<scalar, scalar>(
    NeoN::la::LinearSystem<scalar, scalar>&,
    const fvcc::VolumeField<scalar>&,
    scalar
);
template void
relax<scalar, Vec3>(NeoN::la::LinearSystem<scalar, Vec3>&, const fvcc::VolumeField<Vec3>&, scalar);
template void
relax<Vec3, Vec3>(NeoN::la::LinearSystem<Vec3, Vec3>&, const fvcc::VolumeField<Vec3>&, scalar);

template FieldRelaxationSnapshot<scalar> fieldRelaxationSnapshot(const fvcc::VolumeField<scalar>&);
template FieldRelaxationSnapshot<Vec3> fieldRelaxationSnapshot(const fvcc::VolumeField<Vec3>&);

template void
relax<scalar>(fvcc::VolumeField<scalar>&, const FieldRelaxationSnapshot<scalar>&, scalar);
template void relax<Vec3>(fvcc::VolumeField<Vec3>&, const FieldRelaxationSnapshot<Vec3>&, scalar);

} // namespace NeoFOAM
