// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// Under-relaxation used by the Python PIMPLE/SIMPLE loop: relax an assembled system, snapshot
// a field, blend solution = previous + alpha*(solution - previous) in place, and
// look up the per-field relaxation factor from fvSolution.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

// NeoN headers
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/dsl/solver.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/dsl/solver.hpp" // fieldRelaxationSnapshot / applyFieldRelaxation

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

} // namespace

void registerRelaxation(nb::module_& m)
{
    // The systems PDESolverScalar/PDESolverVec3.linear_system() return.
    defRelaxSystem<NeoN::scalar, NeoN::scalar>(m);
    defRelaxSystem<NeoN::scalar, NeoN::Vec3>(m);

    m.def(
        "field_relaxation_snapshot",
        [](const fvcc::VolumeField<NeoN::scalar>& field)
        { return NeoN::dsl::fieldRelaxationSnapshot(field); },
        "field"_a,
        "Deep-copy a field's internal vector for use as the relaxation reference"
    );

    m.def(
        "apply_field_relaxation",
        [](fvcc::VolumeField<NeoN::scalar>& solution,
           const NeoN::Vector<NeoN::scalar>& previous,
           double alpha) { NeoN::dsl::applyFieldRelaxation(solution, previous, alpha); },
        "solution"_a,
        "previous"_a,
        "alpha"_a,
        "Blend solution = previous + alpha*(solution - previous) in place"
    );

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
