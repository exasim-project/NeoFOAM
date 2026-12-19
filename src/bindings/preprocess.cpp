// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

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

// The cell and boundary loops of setAlpha in OpenFOAM's setAlphaField.C.
nb::tuple isoVolumeFractions(const Foam::fvMesh& mesh, HostScalars pointValues, double isoValue)
{
    if (pointValues.size() != static_cast<size_t>(mesh.nPoints()))
    {
        throw nb::value_error(("iso_volume_fractions: point_values: expected "
                               + std::to_string(mesh.nPoints()) + " values, got "
                               + std::to_string(pointValues.size()))
                                  .c_str());
    }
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

} // namespace

void registerPreprocess(nb::module_& m)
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
}

} // namespace NeoFOAM::bindings
