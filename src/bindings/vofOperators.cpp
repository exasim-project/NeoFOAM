// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include "bindings.hpp"

#include "cutCellIso.H"
#include "cutFaceIso.H"
#include "fvMesh.H"
#include "volFields.H"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::bindings
{

namespace
{

using HostScalars = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using NumpyScalars = nb::ndarray<nb::numpy, double, nb::c_contig>;

NumpyScalars ownedArray(const Foam::UList<Foam::scalar>& values)
{
    auto* buffer = new double[values.size()];
    std::copy(values.begin(), values.end(), buffer);
    nb::capsule owner(buffer, [](void* data) noexcept { delete[] static_cast<double*>(data); });
    const size_t shape[1] = {static_cast<size_t>(values.size())};
    return NumpyScalars(buffer, 1, shape, owner);
}

// Sets IOstream::defaultPrecision for its lifetime, so a throwing write() restores it too.
class PrecisionGuard
{
public:

    explicit PrecisionGuard(unsigned precision)
        : previous_(Foam::IOstream::defaultPrecision(precision))
    {}

    ~PrecisionGuard() { Foam::IOstream::defaultPrecision(previous_); }

    PrecisionGuard(const PrecisionGuard&) = delete;
    PrecisionGuard& operator=(const PrecisionGuard&) = delete;

private:

    unsigned previous_;
};

void requireSize(const HostScalars& values, Foam::label expected, const std::string& what)
{
    if (values.size() != static_cast<size_t>(expected))
    {
        throw nb::value_error((what + ": expected " + std::to_string(expected) + " values, got "
                               + std::to_string(values.size()))
                                  .c_str());
    }
}

// The cell and boundary loops of setAlpha in OpenFOAM's setAlphaField.C.
nb::tuple isoVolumeFractions(const Foam::fvMesh& mesh, HostScalars pointValues, double isoValue)
{
    requireSize(pointValues, mesh.nPoints(), "iso_volume_fractions: point_values");
    Foam::scalarField f(mesh.nPoints());
    std::copy_n(pointValues.data(), mesh.nPoints(), f.begin());
    Foam::cutCellIso cutCell(mesh, f);
    Foam::cutFaceIso cutFace(mesh, f);

    Foam::scalarField cells(mesh.nCells());
    forAll(cells, celli)
    {
        cutCell.calcSubCell(celli, isoValue);
        cells[celli] = Foam::clamp(cutCell.VolumeOfFluid(), Foam::zero_one {});
    }

    nb::dict patches;
    forAll(mesh.boundary(), patchi)
    {
        const Foam::fvPatch& patch = mesh.boundary()[patchi];
        const Foam::scalarField& magSf = mesh.magSf().boundaryField()[patchi];
        Foam::scalarField wetted(patch.size());
        forAll(wetted, patchFacei)
        {
            cutFace.calcSubFace(patch.start() + patchFacei, isoValue);
            wetted[patchFacei] = Foam::mag(cutFace.subFaceArea()) / magSf[patchFacei];
        }
        patches[patch.name().c_str()] = ownedArray(wetted);
    }
    return nb::make_tuple(ownedArray(cells), patches);
}

// Assigns the patch values directly, as setAlpha does: evaluating the boundary conditions would
// replace the wetted area fractions. Written with setAlphaField's 18 digits.
void writeVolumeFractions(Foam::volScalarField& field, HostScalars cells, const nb::dict& patches)
{
    requireSize(cells, field.size(), "write_volume_fractions: cells");
    std::copy_n(cells.data(), field.size(), field.primitiveFieldRef().begin());
    for (const auto& [name, values] : patches)
    {
        const auto patchName = nb::cast<std::string>(name);
        const Foam::label patchi = field.mesh().boundary().findPatchID(patchName);
        if (patchi < 0)
        {
            throw nb::value_error(("write_volume_fractions: no patch " + patchName).c_str());
        }
        const auto patchValues = nb::cast<HostScalars>(values);
        Foam::scalarField& target = field.boundaryFieldRef()[patchi];
        requireSize(patchValues, target.size(), "write_volume_fractions: patch " + patchName);
        std::copy_n(patchValues.data(), target.size(), target.begin());
    }
    const PrecisionGuard precision(18);
    field.write();
}

void registerIsoVolumeFractions(nb::module_& m)
{
    m.def(
        "iso_volume_fractions",
        &isoVolumeFractions,
        "mesh"_a,
        "point_values"_a,
        "iso_value"_a = 0.0,
        "(cell volume fractions, {patch: wetted area fractions}) of the region where "
        "point_values > iso_value, from OpenFOAM's cutCellIso and cutFaceIso"
    );
    m.def(
        "write_volume_fractions",
        &writeVolumeFractions,
        "field"_a,
        "cells"_a,
        "patches"_a,
        "Assign cell and patch values to a volScalarField and write it"
    );
}

} // namespace

void registerVofOperators(nb::module_& m) { registerIsoVolumeFractions(m); }

} // namespace NeoFOAM::bindings
