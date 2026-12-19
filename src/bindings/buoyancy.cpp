// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// The fvc quantities of a Boussinesq p_rgh formulation (buoyantBoussinesqPimpleFoam) that NeoN
// has no Python handle for: the geopotential gh/ghf of gh.H, the face areas |Sf| as a surface
// field, and snGrad with the case's snGrad scheme.

#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

// NeoN headers
#include "NeoN/NeoN.hpp"

// NeoFOAM headers
#include "NeoFOAM/algorithms/pressureVelocityCoupling.hpp"
#include "NeoFOAM/auxiliary/gravity.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"

// OpenFOAM headers
#include "fvCFD.H"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

void registerBuoyancy(nb::module_& m)
{
    m.def(
        "create_gh",
        &nf::createGh,
        "runtime"_a,
        "The geopotential gh = (g & C) - ghRef of OpenFOAM's gh.H, from constant/g and the "
        "optional constant/hRef; boundary values on the face centres"
    );

    m.def(
        "create_ghf",
        &nf::createGhf,
        "runtime"_a,
        "The face geopotential ghf = (g & Cf) - ghRef of OpenFOAM's gh.H"
    );

    // No keep_alive on the runtime: by convention it outlives every object built on it.
    nb::class_<nf::FrameGravity>(
        m,
        "FrameGravity",
        "gh/ghf for g - a(t), a(t) the Function1 'acceleration' of constant/frameAcceleration; "
        "built at the start time"
    )
        .def(nb::init<const nf::RunTime&>(), "runtime"_a)
        .def("update", &nf::FrameGravity::update, "t"_a, "Move gh and ghf to the time t, in place")
        .def_prop_ro("gh", &nf::FrameGravity::gh, nb::rv_policy::reference_internal)
        .def_prop_ro("ghf", &nf::FrameGravity::ghf, nb::rv_policy::reference_internal);

    m.def(
        "mag_sf",
        [](nf::RunTime& rt)
        {
            const Foam::surfaceScalarField magSf("magSf", rt.mesh.magSf());
            return nf::constructFrom(rt.exec, rt.nfMesh, magSf);
        },
        "runtime"_a,
        "Face-area magnitudes |Sf| as a scalar surface field, for face-flux arithmetic"
    );

    m.def(
        "sn_grad",
        [](nf::RunTime& rt, const fvcc::VolumeField<NeoN::scalar>& field)
        {
            if (&field.mesh() != &rt.nfMesh)
            {
                throw std::invalid_argument(
                    "sn_grad: field '" + field.name + "' lives on another mesh than the runtime"
                );
            }
            return nf::snGrad(field, rt.fvSchemesDict);
        },
        "runtime"_a,
        "field"_a,
        "Face-normal gradient fvc::snGrad(field) with the runtime's snGradSchemes entry "
        "(snGrad(<name>), else default): corrected/limitedCorrected include the "
        "non-orthogonal correction"
    );
    m.def(
        "sn_grad",
        [](const fvcc::VolumeField<NeoN::scalar>& field, const NeoN::Dictionary& schemes)
        { return nf::snGrad(field, schemes); },
        "field"_a,
        "schemes"_a,
        "Face-normal gradient fvc::snGrad(field) with snGradSchemes snGrad(<name>), else default"
    );
    m.def(
        "sn_grad_into",
        &nf::snGradInto,
        "runtime"_a,
        "field"_a,
        "out"_a,
        "sn_grad(runtime, field) into out, with the scheme OpenFOAM selects, pattern keys "
        "included; refuses all but corrected (with a Gauss linear grad(<name>)) and uncorrected"
    );
}

} // namespace NeoFOAM::bindings
