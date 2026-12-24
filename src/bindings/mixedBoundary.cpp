// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "bindings.hpp"
#include <nanobind/stl/array.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/vector.h>
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoFOAM/fvcc/boundary/volume/mixed.hpp"
#include "fvCFD.H"
#include "mixedFvPatchFields.H"

namespace NeoFOAM::bindings
{
namespace
{
namespace nb = nanobind;

/* @brief a coefficient given as one value, a NeoN vector or a list */
template<typename Type>
PatchValues<Type> patchValues(nb::handle value, const NeoN::Executor& exec, NeoN::localIdx count)
{
    using Vector = NeoN::Vector<Type>;
    if (NeoN::scalar uniform; nb::try_cast(value, uniform)) return Type(uniform);
    if (Type uniform; nb::try_cast(value, uniform)) return uniform;
    const auto values =
        nb::isinstance<Vector>(value)
            ? nb::cast<std::shared_ptr<const Vector>>(value)
            : std::make_shared<const Vector>(exec, nb::cast<std::vector<Type>>(value));
    if (values->size() != count || values->exec() != exec)
        throw std::invalid_argument(
            "Expected one mixed coefficient per patch face, on the executor of the field"
        );
    return values;
}

/* @brief the coefficients of a NeoN patch */
template<typename Type>
void setNeoNPatch(
    NeoN::finiteVolume::cellCentred::VolumeField<Type>& field,
    int patch,
    nb::handle value,
    nb::handle gradient,
    nb::handle fraction
)
{
    auto& data = field.boundaryData();
    const auto count = static_cast<NeoN::localIdx>(data.nBoundaryFaces(patch));
    setMixed<Type>(
        data,
        patch,
        patchValues<Type>(value, field.exec(), count),
        patchValues<Type>(gradient, field.exec(), count),
        patchValues<NeoN::scalar>(fraction, field.exec(), count)
    );
}

/* @brief set an OpenFOAM field, with the memory layout of Type, to values on the host */
template<typename Type, typename FoamType>
void assign(Foam::Field<FoamType>& target, nb::handle value)
{
    auto* begin = reinterpret_cast<Type*>(target.data());
    const auto values = patchValues<Type>(value, NeoN::SerialExecutor(), target.size());
    if (const auto* uniform = std::get_if<Type>(&values))
        std::fill_n(begin, target.size(), *uniform);
    else
        std::copy_n(std::get<1>(values)->data(), target.size(), begin);
}

/* @brief the coefficients of an OpenFOAM patch */
template<typename Type, typename FoamType>
void setFoamPatch(
    Foam::GeometricField<FoamType, Foam::fvPatchField, Foam::volMesh>& field,
    int patch,
    nb::handle value,
    nb::handle gradient,
    nb::handle fraction
)
{
    auto& mixed = Foam::refCast<Foam::mixedFvPatchField<FoamType>>(field.boundaryFieldRef()[patch]);
    assign<Type>(mixed.refValue(), value);
    assign<Type>(mixed.refGrad(), gradient);
    assign<NeoN::scalar>(mixed.valueFraction(), fraction);
}

/* @brief the face values of an OpenFOAM patch; other patches may not be ready to be evaluated */
template<typename FoamType>
void correctPatch(
    Foam::GeometricField<FoamType, Foam::fvPatchField, Foam::volMesh>& field,
    int patch
)
{
    field.boundaryFieldRef()[patch].evaluate();
}
}

void registerMixedBoundary(nanobind::module_& m)
{
    // set_patch(field, patch, value, gradient, fraction)
    m.def("set_patch", &setNeoNPatch<NeoN::scalar>);
    m.def("set_patch", &setNeoNPatch<NeoN::Vec3>);
    m.def("set_patch", &setFoamPatch<NeoN::scalar, Foam::scalar>);
    m.def("set_patch", &setFoamPatch<NeoN::Vec3, Foam::vector>);
    m.def("correct_patch", &correctPatch<Foam::scalar>);
    m.def("correct_patch", &correctPatch<Foam::vector>);
    // pybFoam's dimensionSet can neither be compared nor read
    m.def(
        "dimension_exponents",
        [](const Foam::dimensionSet& dimensions)
        {
            std::array<Foam::scalar, 7> exponents;
            std::copy_n(dimensions.values().cdata(), exponents.size(), exponents.begin());
            return exponents;
        }
    );
}
}
