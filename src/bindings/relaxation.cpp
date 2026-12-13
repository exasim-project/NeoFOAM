// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// Under-relaxation used by the Python PIMPLE/SIMPLE loop: relax an assembled system or blend a
// field toward its previous iterate, and look up the per-field relaxation factor from fvSolution.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

// NeoN headers
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

// NeoFOAM headers
#include "NeoFOAM/compatibility/fvSolution.hpp"
#include "NeoFOAM/relaxation.hpp"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

namespace
{

template<typename MatrixValueType, typename RHSValueType>
void defRelaxSystem(nb::module_& m)
{
    m.def(
        "relax",
        [](NeoN::la::LinearSystem<MatrixValueType, RHSValueType>& system,
           const fvcc::VolumeField<RHSValueType>& psi,
           double alpha) { nf::relax(system, psi, alpha); },
        "system"_a,
        "psi"_a,
        "alpha"_a,
        "Equation under-relaxation of an assembled system in place, as fvMatrix::relax(alpha); "
        "psi's internal field is the previous iterate. alpha <= 0 is a no-op, alpha == 1 only "
        "applies the diagonal-dominance clamp"
    );
}

template<typename ValueType>
void defFieldRelaxation(nb::module_& m, const char* snapshotName)
{
    nb::class_<nf::FieldRelaxationSnapshot<ValueType>>(
        m,
        snapshotName,
        "The previous iterate of a field: its internal and boundary values"
    );
    m.def(
        "field_relaxation_snapshot",
        [](const fvcc::VolumeField<ValueType>& field)
        { return nf::fieldRelaxationSnapshot(field); },
        "field"_a,
        "Copy a field's internal and boundary values, on its executor, as the previous iterate "
        "for relax()"
    );
    m.def(
        "relax",
        [](fvcc::VolumeField<ValueType>& psi,
           const nf::FieldRelaxationSnapshot<ValueType>& prev,
           double alpha) { nf::relax(psi, prev, alpha); },
        "psi"_a,
        "prev"_a,
        "alpha"_a,
        "Blend psi = prev + alpha*(psi - prev) in place, internal and boundary values, as "
        "GeometricField::relax(alpha); the boundary is not re-evaluated. alpha == 0 restores prev, "
        "alpha == 1 is a no-op, alpha < 0 raises"
    );
}

} // namespace

void registerRelaxation(nb::module_& m)
{
    // The systems PDESolverScalar/PDESolverVec3.linear_system() return.
    defRelaxSystem<NeoN::scalar, NeoN::scalar>(m);
    defRelaxSystem<NeoN::scalar, NeoN::Vec3>(m);

    defFieldRelaxation<NeoN::scalar>(m, "ScalarFieldRelaxationSnapshot");
    defFieldRelaxation<NeoN::Vec3>(m, "Vec3FieldRelaxationSnapshot");

    m.def(
        "lookup_field_relaxation",
        [](const NeoN::Dictionary& fvSolution, const std::string& field, bool finalIter) -> double
        { return nf::lookupFieldRelaxation(fvSolution, field, finalIter).value_or(1.0); },
        "fv_solution"_a,
        "field"_a,
        "final_iter"_a,
        "Field under-relaxation factor from relaxationFactors.fields (1.0 if unset)"
    );
}

} // namespace NeoFOAM::bindings
