// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#pragma once

#include <memory>
#include <variant>
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoFOAM
{

/* @brief one value for the whole patch, or one per face on the executor of the field */
template<typename ValueType>
using PatchValues = std::variant<ValueType, std::shared_ptr<const NeoN::Vector<ValueType>>>;

/* @brief store the coefficients of a mixed patch, like refValue(), refGrad() and valueFraction()
 *
 * They act on the matrix, and on the face values at the next correctBoundaryConditions().
 */
template<typename ValueType>
void setMixed(
    NeoN::BoundaryData<ValueType>& data,
    NeoN::localIdx patch,
    const PatchValues<ValueType>& value,
    const PatchValues<ValueType>& gradient,
    const PatchValues<NeoN::scalar>& fraction
);

/* @brief patch blending the fixed value and the fixed gradient stored by setMixed
 *
 * Defined in one source file: a kernel compiled into two shared libraries fails on the GPU.
 */
template<typename ValueType>
class Mixed :
    public NeoN::finiteVolume::cellCentred::VolumeBoundaryFactory<ValueType>::template Register<
        Mixed<ValueType>>
{
    using Factory = NeoN::finiteVolume::cellCentred::VolumeBoundaryFactory<ValueType>;
    using Base = typename Factory::template Register<Mixed<ValueType>>;

public:

    using Base::correctBoundaryCondition;
    Mixed(const NeoN::UnstructuredMesh& mesh, const NeoN::Dictionary& dict, NeoN::localIdx id)
        : Base(mesh, dict, id, {.assignable = false, .fixesValue = true})
        , mesh_(mesh)
    {}

    void correctBoundaryCondition(NeoN::Field<ValueType>& field) override;

    static std::string name() { return "mixed"; }
    std::string getName() const override { return name(); }
    static std::string doc() { return "Mixed value and normal gradient"; }
    static std::string schema() { return "none"; }
    std::unique_ptr<Factory> clone() const override { return std::make_unique<Mixed>(*this); }

private:

    const NeoN::UnstructuredMesh& mesh_;
};

extern template class Mixed<NeoN::scalar>;
extern template class Mixed<NeoN::Vec3>;
}
