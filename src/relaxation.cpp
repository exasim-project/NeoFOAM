// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// Defined here rather than inline in the header: nvcc's extended-lambda wrappers of NEON_LAMBDA
// kernels are not ODR-safe across translation units (see auxiliary/bound.hpp).

#include "NeoFOAM/relaxation.hpp"

#include <type_traits>

#include "NeoN/core/error.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/linearAlgebra/rowAccess.hpp"
#ifdef NF_WITH_MPI_SUPPORT
#include "NeoN/core/mpi/operators.hpp"
#endif

namespace NeoFOAM
{

namespace fvcc = NeoN::finiteVolume::cellCentred;
using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Vec3;

namespace
{

KOKKOS_INLINE_FUNCTION scalar componentMag(const scalar value) { return Kokkos::abs(value); }

// Componentwise, not the L2 norm mag(Vec3) returns.
KOKKOS_INLINE_FUNCTION Vec3 componentMag(const Vec3& value)
{
    return Vec3(Kokkos::abs(value[0]), Kokkos::abs(value[1]), Kokkos::abs(value[2]));
}

KOKKOS_INLINE_FUNCTION scalar componentMax(const scalar lhs, const scalar rhs)
{
    return Kokkos::max(lhs, rhs);
}

KOKKOS_INLINE_FUNCTION Vec3 componentMax(const Vec3& lhs, const Vec3& rhs)
{
    return Vec3(
        Kokkos::max(lhs[0], rhs[0]),
        Kokkos::max(lhs[1], rhs[1]),
        Kokkos::max(lhs[2], rhs[2])
    );
}

KOKKOS_INLINE_FUNCTION scalar copySign(const scalar magnitude, const scalar sign)
{
    return (sign >= 0) ? magnitude : -magnitude;
}

KOKKOS_INLINE_FUNCTION Vec3 copySign(const Vec3& magnitude, const Vec3& sign)
{
    return Vec3(
        copySign(magnitude[0], sign[0]),
        copySign(magnitude[1], sign[1]),
        copySign(magnitude[2], sign[2])
    );
}

KOKKOS_INLINE_FUNCTION scalar componentOf(const scalar value, int) { return value; }

KOKKOS_INLINE_FUNCTION scalar componentOf(const Vec3& value, const int cmpt) { return value[cmpt]; }

template<typename ValueType>
constexpr int nComponents = std::is_same_v<ValueType, Vec3> ? 3 : 1;

template<typename RHSValueType>
void sumOverRanks(
    [[maybe_unused]] scalar& sum,
    [[maybe_unused]] const NeoN::CommunicationPattern& commPattern,
    [[maybe_unused]] const fvcc::VolumeField<RHSValueType>& psi
)
{
#ifdef NF_WITH_MPI_SUPPORT
    if (psi.mesh().boundaryMesh().isDistributed())
    {
        NeoN::mpi::allReduce(sum, NeoN::mpi::ReduceOp::Sum, commPattern.env.comm());
    }
#endif
}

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
    const NeoN::la::RowAccess<MatrixValueType>& rows,
    const fvcc::VolumeField<RHSValueType>& psi
)
{
    auto sign = NeoN::one<MatrixValueType>();
    for (int cmpt = 0; cmpt < nComponents<MatrixValueType>; ++cmpt)
    {
        scalar sumDiag = 0;
        NeoN::parallelReduce(
            ls.exec(),
            {0, rows.nRows()},
            NEON_LAMBDA(const localIdx row, scalar& sum) {
                sum += componentOf(rows.diagonal(row), cmpt);
            },
            sumDiag
        );
        sumOverRanks(sumDiag, ls.commPattern(), psi);
        const scalar cmptSign = sumDiag >= 0 ? scalar(1) : scalar(-1);
        if constexpr (std::is_same_v<MatrixValueType, scalar>) sign = cmptSign;
        else
            sign[cmpt] = cmptSign;
    }
    return sign;
}

// fvMatrix::relax() adds |coupled coefficient| to sumOff, so the off-process neighbours count in
// the clamp like local ones. Remote first, then local: the summation order of the original NeoN
// kernel, so results stay bitwise identical.
template<typename MatrixValueType>
KOKKOS_INLINE_FUNCTION MatrixValueType
sumOffDiagonalMagnitudes(const NeoN::la::RowAccess<MatrixValueType>& rows, const localIdx row)
{
    auto sumOff = NeoN::zero<MatrixValueType>();
    rows.forEachRemote(row, [&](const MatrixValueType& a) { sumOff = sumOff + componentMag(a); });
    rows.forEachOffDiagonal(
        row,
        [&](const MatrixValueType& a) { sumOff = sumOff + componentMag(a); }
    );
    return sumOff;
}

/* The diagonal the dominance clamp sees.
 *
 * fvMatrix::relax() adds each physical boundary face's internal coefficient iC to the diagonal
 * by magnitude before the clamp and removes it signed afterwards, so a negative iC (inflow
 * through a zeroGradient outlet) raises the clamped diagonal by 2|iC|. The assembled diagonal
 * already holds iC signed, so only that excess is missing. Processor faces enter signed, as in
 * OpenFOAM. Vec3 matrices carry no excess.
 */
template<typename MatrixValueType>
KOKKOS_INLINE_FUNCTION MatrixValueType withBoundaryExcess(
    const NeoN::la::RowAccess<MatrixValueType>& rows,
    const localIdx row,
    const MatrixValueType& diag,
    const MatrixValueType& sign
)
{
    if constexpr (!std::is_same_v<MatrixValueType, scalar>)
    {
        return diag;
    }
    else
    {
        scalar excess = 0;
        rows.forEachBoundary(
            row,
            [&](const scalar iC, const bool coupled)
            {
                const scalar internalCoeff = sign * iC; // OpenFOAM's sign
                if (!coupled && internalCoeff < scalar(0)) excess += -scalar(2) * internalCoeff;
            }
        );
        return excess > scalar(0) ? sign * (sign * diag + excess) : diag;
    }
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
    const auto rows = NeoN::la::rowAccess(ls);
    const auto sign = systemSign(ls, rows, psi);
    auto [rhs, field] = NeoN::views(ls.rhs(), psi.internalVector());

    NeoN::parallelFor(
        ls.exec(),
        {0, rows.nRows()},
        NEON_LAMBDA(const localIdx row) {
            const auto sumOff = sumOffDiagonalMagnitudes(rows, row);
            const auto diag = rows.diagonal(row);
            const auto clamped =
                componentMax(componentMag(withBoundaryExcess(rows, row, diag, sign)), sumOff);
            const auto relaxed = copySign(clamped * invAlpha, sign);
            rows.diagonal(row) = relaxed;
            rhs[row] = rhs[row] + (relaxed - diag) * field[row];
        },
        "NeoFOAM::relax(LinearSystem)"
    );
}

template<typename ValueType>
FieldRelaxationSnapshot<ValueType> fieldRelaxationSnapshot(const fvcc::VolumeField<ValueType>& psi)
{
    return {
        NeoN::Vector<ValueType>(psi.internalVector()),
        NeoN::Vector<ValueType>(psi.boundaryData().value())
    };
}

namespace
{

template<typename ValueType>
void blend(NeoN::Vector<ValueType>& current, const NeoN::Vector<ValueType>& previous, scalar alpha)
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
