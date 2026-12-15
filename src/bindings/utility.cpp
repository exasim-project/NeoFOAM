// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

// NeoN headers
#include "NeoN/core/dictionary.hpp"

// NeoFOAM headers
#include "NeoFOAM/datastructures/runTime.hpp"
#include "NeoFOAM/compatibility/fvSolution.hpp"
#include "NeoFOAM/compatibility/fvSchemes.hpp"

// OpenFOAM headers
#include "fvCFD.H"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

void registerUtility(nb::module_& m)
{
    // -------------------------------------------------------------------
    // Utility: read a dimensioned scalar from OpenFOAM constant/ dict
    // -------------------------------------------------------------------
    m.def(
        "read_transport_viscosity",
        [](nf::RunTime& rt) -> double
        {
            Foam::IOdictionary transportProperties(Foam::IOobject(
                "transportProperties",
                rt.mesh.time().constant(),
                rt.mesh,
                Foam::IOobject::MUST_READ_IF_MODIFIED,
                Foam::IOobject::NO_WRITE
            ));
            Foam::dimensionedScalar nu("nu", Foam::dimViscosity, transportProperties);
            return nu.value();
        },
        "runtime"_a,
        "Read kinematic viscosity nu from constant/transportProperties"
    );

    m.def(
        "map_fv_solution",
        [](const NeoN::Dictionary& dict) { return nf::mapFvSolution(dict); },
        "dict"_a,
        "Map OpenFOAM solver names to Ginkgo equivalents"
    );

    m.def(
        "map_solver_settings",
        &nf::mapSolverSettings,
        "solvers"_a,
        "field"_a,
        "Map the fvSolution solvers entry selected by field (OpenFOAM regex keys "
        "honoured) to its Ginkgo equivalent, in place"
    );

    // Surfaces as neofoam_bindings.FvSolutionKeyNotFound instead of the NeoN
    // dictionary's bare IndexError("unordered_map::at").
    nb::exception<nf::FvSolutionKeyNotFound>(m, "FvSolutionKeyNotFound", PyExc_RuntimeError);

    m.def(
        "map_fv_schemes",
        [](const NeoN::Dictionary& dict) { return nf::mapFvSchemes(dict); },
        "dict"_a,
        "Map OpenFOAM scheme names to NeoN equivalents"
    );

    // A rank that raised must take the whole job down: left to itself it reaches
    // MPI_Finalize in ~argList while the other ranks wait in their next collective.
    m.def(
        "abort_parallel_run",
        &Foam::UPstream::abort,
        "End every rank of the MPI run with MPI_Abort (exit code 1); only valid under -parallel"
    );
}

} // namespace NeoFOAM::bindings
