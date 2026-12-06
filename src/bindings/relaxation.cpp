// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// Under-relaxation used by the Python PIMPLE/SIMPLE loop: relax an assembled system or blend a
// field toward its previous iterate.

#include <nanobind/nanobind.h>

// NeoN headers
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"

// NeoFOAM headers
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

constexpr const char* relaxSystemDoc =
    "Equation under-relaxation of an assembled system in place, as fvMatrix::relax(alpha); "
    "psi's internal field is the previous iterate. alpha <= 0 is a no-op, alpha == 1 only "
    "applies the diagonal-dominance clamp";

constexpr const char* relaxFieldDoc =
    "Blend psi = prev + alpha*(psi - prev) in place, internal and boundary values, as "
    "GeometricField::relax(alpha); the boundary is not re-evaluated. alpha == 0 restores prev, "
    "alpha == 1 is a no-op, alpha < 0 raises";

constexpr const char* snapshotDoc =
    "Copy a field's internal and boundary values, on its executor, as the previous iterate "
    "for relax()";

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
        relaxSystemDoc
    );
}

template<typename ValueType>
void defRelaxField(nb::module_& m)
{
    m.def(
        "relax",
        [](fvcc::VolumeField<ValueType>& psi,
           const nf::FieldRelaxationSnapshot<ValueType>& prev,
           double alpha) { nf::relax(psi, prev, alpha); },
        "psi"_a,
        "prev"_a,
        "alpha"_a,
        relaxFieldDoc
    );
}

template<typename ValueType>
void defSnapshot(nb::module_& m, const char* className)
{
    nb::class_<nf::FieldRelaxationSnapshot<ValueType>>(
        m,
        className,
        "The previous iterate of a field: its internal and boundary values"
    );
    m.def(
        "field_relaxation_snapshot",
        [](const fvcc::VolumeField<ValueType>& field)
        { return nf::fieldRelaxationSnapshot(field); },
        "field"_a,
        snapshotDoc
    );
}

} // namespace

void registerRelaxation(nb::module_& m)
{
    // The systems PDESolverScalar/PDESolverVec3.linear_system() return.
    defRelaxSystem<NeoN::scalar, NeoN::scalar>(m);
    defRelaxSystem<NeoN::scalar, NeoN::Vec3>(m);
    defRelaxField<NeoN::scalar>(m);
    defRelaxField<NeoN::Vec3>(m);

    defSnapshot<NeoN::scalar>(m, "ScalarFieldRelaxationSnapshot");
    defSnapshot<NeoN::Vec3>(m, "Vec3FieldRelaxationSnapshot");
}

} // namespace NeoFOAM::bindings
