// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/auxiliary/fieldAlgebra.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

using NeoN::scalar;
using ScalarVector = NeoN::Vector<scalar>;

void linearCombination(
    scalar a,
    const ScalarVector& x,
    scalar b,
    const ScalarVector& y,
    ScalarVector& out
)
{
    const auto [xv, yv] = NeoN::views(x, y);
    auto ov = out.view();
    NeoN::parallelFor(
        out.exec(),
        {0, out.size()},
        NEON_LAMBDA(const NeoN::localIdx i) { ov[i] = a * xv[i] + b * yv[i]; },
        "linearCombination"
    );
}

namespace
{

void multiplyValues(const ScalarVector& x, const ScalarVector& y, ScalarVector& out)
{
    const auto [xv, yv] = NeoN::views(x, y);
    auto ov = out.view();
    NeoN::parallelFor(
        out.exec(),
        {0, out.size()},
        NEON_LAMBDA(const NeoN::localIdx i) { ov[i] = xv[i] * yv[i]; },
        "multiply"
    );
}

} // namespace

template<typename Field>
void linearCombination(scalar a, const Field& x, scalar b, const Field& y, Field& out)
{
    linearCombination(a, x.internalVector(), b, y.internalVector(), out.internalVector());
    linearCombination(
        a,
        x.boundaryData().value(),
        b,
        y.boundaryData().value(),
        out.boundaryData().value()
    );
}

template<typename Field>
void multiply(const Field& x, const Field& y, Field& out)
{
    multiplyValues(x.internalVector(), y.internalVector(), out.internalVector());
    multiplyValues(x.boundaryData().value(), y.boundaryData().value(), out.boundaryData().value());
}

#define NF_INSTANTIATE_FIELD_ALGEBRA(FIELD)                                                        \
    template void linearCombination<FIELD>(scalar, const FIELD&, scalar, const FIELD&, FIELD&);    \
    template void multiply<FIELD>(const FIELD&, const FIELD&, FIELD&)

NF_INSTANTIATE_FIELD_ALGEBRA(fvcc::VolumeField<scalar>);
NF_INSTANTIATE_FIELD_ALGEBRA(fvcc::SurfaceField<scalar>);

} // namespace NeoFOAM
