// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoFOAM/fvcc/boundary/volume/mixed.hpp"

#include "NeoN/core/containerFreeFunctions.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"

namespace NeoFOAM
{

template<typename ValueType>
void assign(
    NeoN::Vector<ValueType>& target,
    std::pair<NeoN::localIdx, NeoN::localIdx> range,
    const PatchValues<ValueType>& values
)
{
    if (range.first == range.second) return; // NeoN::fill takes an empty range as all entries
    if (const auto* uniform = std::get_if<ValueType>(&values))
    {
        NeoN::fill(target, *uniform, range);
        return;
    }
    const auto start = range.first;
    auto [out, in] = NeoN::views(target, *std::get<1>(values));
    NeoN::parallelFor(
        target.exec(),
        range,
        NEON_LAMBDA(const NeoN::localIdx i) { out[i] = in[i - start]; },
        "assignMixedCoefficient"
    );
}

template<typename ValueType>
void setMixed(
    NeoN::BoundaryData<ValueType>& data,
    NeoN::localIdx patch,
    const PatchValues<ValueType>& value,
    const PatchValues<ValueType>& gradient,
    const PatchValues<NeoN::scalar>& fraction
)
{
    const auto* offset = data.offset().data();
    const std::pair range {offset[patch], offset[patch + 1]};
    assign(data.refValue(), range, value);
    assign(data.refGrad(), range, gradient);
    assign(data.valueFraction(), range, fraction);
}

template<typename ValueType>
void Mixed<ValueType>::correctBoundaryCondition(NeoN::Field<ValueType>& field)
{
    auto& data = field.boundaryData();
    const auto& mesh = mesh_.boundaryMesh();
    auto [value, r, g, w, owner, delta, cells] = NeoN::views(
        data.value(),
        data.refValue(),
        data.refGrad(),
        data.valueFraction(),
        mesh.faceOwners(),
        mesh.deltaCoeffs(),
        field.internalVector()
    );
    NeoN::parallelFor(
        field.exec(),
        this->range(),
        NEON_LAMBDA(const NeoN::localIdx i) {
            value[i] = w[i] * r[i] + (1 - w[i]) * (cells[owner[i]] + (1 / delta[i]) * g[i]);
        },
        "evaluateMixed"
    );
}

template class Mixed<NeoN::scalar>;
template class Mixed<NeoN::Vec3>;
template void
setMixed(NeoN::BoundaryData<NeoN::scalar>&, NeoN::localIdx, const PatchValues<NeoN::scalar>&, const PatchValues<NeoN::scalar>&, const PatchValues<NeoN::scalar>&);
template void
setMixed(NeoN::BoundaryData<NeoN::Vec3>&, NeoN::localIdx, const PatchValues<NeoN::Vec3>&, const PatchValues<NeoN::Vec3>&, const PatchValues<NeoN::scalar>&);
}
