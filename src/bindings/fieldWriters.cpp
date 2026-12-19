// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

// NeoN headers
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

// NeoFOAM headers
#include "NeoFOAM/datastructures/runTime.hpp"
#include "NeoFOAM/auxiliary/writers.hpp"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

void registerFieldWriters(nb::module_& m)
{
    // -------------------------------------------------------------------
    // Field writers — write NeoN fields back through OpenFOAM IO
    // -------------------------------------------------------------------
    m.def(
        "write_scalar_field",
        [](const fvcc::VolumeField<NeoN::scalar>& field,
           nf::RunTime& rt,
           const Foam::dimensionSet& dimensions) { nf::write(field, rt.mesh, dimensions); },
        "field"_a,
        "runtime"_a,
        "dimensions"_a = Foam::dimless,
        "Write a NeoN scalar VolumeField via OpenFOAM IO; dimensions apply when the case has "
        "no field of that name at the start time"
    );

    m.def(
        "write_vector_field",
        [](const fvcc::VolumeField<NeoN::Vec3>& field, nf::RunTime& rt)
        { nf::write(field, rt.mesh); },
        "field"_a,
        "runtime"_a,
        "Write a NeoN vector VolumeField via OpenFOAM IO"
    );

    m.def(
        "write_flux",
        [](const fvcc::SurfaceField<NeoN::scalar>& flux, nf::RunTime& rt)
        { nf::write(flux, rt.mesh, Foam::dimVolume / Foam::dimTime); },
        "flux"_a,
        "runtime"_a,
        "Write a NeoN volumetric face flux (m^3/s, e.g. phi) via OpenFOAM IO, so a restart "
        "reads it back"
    );
}

} // namespace NeoFOAM::bindings
