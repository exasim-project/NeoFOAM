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

namespace
{

// gh.H's ghRef as the dimensioned scalar its gh/ghf expressions subtract.
Foam::dimensionedScalar
readGhRef(const nf::RunTime& rt, const Foam::uniformDimensionedVectorField& g)
{
    return Foam::dimensionedScalar(
        "ghRef",
        g.dimensions() * Foam::dimLength,
        nf::ghRef(g.value(), nf::readHRef(rt))
    );
}

} // namespace

void registerBuoyancy(nb::module_& m)
{
    m.def(
        "create_gh",
        [](nf::RunTime& rt)
        {
            const auto g = nf::readGravity(rt);
            const Foam::volScalarField gh("gh", (g & rt.mesh.C()) - readGhRef(rt, g));
            return nf::constructFrom(rt.exec, rt.nfMesh, gh);
        },
        "runtime"_a,
        "The geopotential gh = (g & C) - ghRef of OpenFOAM's gh.H, from constant/g and the "
        "optional constant/hRef; boundary values on the face centres"
    );

    m.def(
        "create_ghf",
        [](nf::RunTime& rt)
        {
            const auto g = nf::readGravity(rt);
            const Foam::surfaceScalarField ghf("ghf", (g & rt.mesh.Cf()) - readGhRef(rt, g));
            return nf::constructFrom(rt.exec, rt.nfMesh, ghf);
        },
        "runtime"_a,
        "The face geopotential ghf = (g & Cf) - ghRef of OpenFOAM's gh.H"
    );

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
}

} // namespace NeoFOAM::bindings
