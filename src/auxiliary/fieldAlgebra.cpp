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
    out.boundaryData().markGhostsExchanged(
        x.boundaryData().ghostsExchanged() && y.boundaryData().ghostsExchanged()
    );
}

template void
linearCombination(scalar, const fvcc::VolumeField<scalar>&, scalar, const fvcc::VolumeField<scalar>&, fvcc::VolumeField<scalar>&);
template void
linearCombination(scalar, const fvcc::SurfaceField<scalar>&, scalar, const fvcc::SurfaceField<scalar>&, fvcc::SurfaceField<scalar>&);

} // namespace NeoFOAM
