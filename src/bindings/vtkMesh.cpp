// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// An OpenFOAM mesh and its patches as VTK unstructured-grid arrays, for the VTKHDF output
// (neon.vtkhdf). The cells come from OpenFOAM's own vtk::vtuCells, not decomposed: a cell
// no primitive shape matches stays a VTK_POLYHEDRON with its faces.

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

// OpenFOAM headers
#include "emptyPolyPatch.H"
#include "foamVtuCells.H"
#include "fvMesh.H"
#include "processorPolyPatch.H"
#include "volFields.H"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::bindings
{

namespace
{

constexpr std::uint8_t vtkTriangle = 5;
constexpr std::uint8_t vtkPolygon = 7;
constexpr std::uint8_t vtkQuad = 9;

// `values` as a numpy array that owns them; `width` > 1 makes it (n, width).
template<class Scalar>
nb::object numpyArray(std::vector<Scalar>&& values, std::size_t width = 1)
{
    auto* owned = new std::vector<Scalar>(std::move(values));
    nb::capsule owner(
        owned,
        [](void* data) noexcept { delete static_cast<std::vector<Scalar>*>(data); }
    );
    const std::array<std::size_t, 2> shape {owned->size() / width, width};
    return nb::cast(nb::ndarray<nb::numpy, Scalar, nb::c_contig>(
        owned->data(),
        width > 1 ? 2 : 1,
        shape.data(),
        owner
    ));
}

template<class List>
std::vector<std::int64_t> ids(const List& labels)
{
    return std::vector<std::int64_t>(labels.begin(), labels.end());
}

std::vector<double> coordinates(const Foam::UList<Foam::point>& points)
{
    std::vector<double> flat;
    flat.reserve(3 * points.size());
    for (const Foam::point& p : points)
    {
        flat.insert(flat.end(), {p.x(), p.y(), p.z()});
    }
    return flat;
}

// vtuCells' XML end offsets as VTKHDF's offsets, which start at 0.
std::vector<std::int64_t> startingAtZero(const Foam::labelList& endOffsets)
{
    std::vector<std::int64_t> offsets {0};
    offsets.insert(offsets.end(), endOffsets.begin(), endOffsets.end());
    return offsets;
}

// vtuCells' face stream ([nFaces, nPoints, ids..., nPoints, ids...] per polyhedron, cell end
// offsets -1 for a primitive cell) as VTKHDF's faces and the faces of each cell.
nb::dict polyhedronFaces(const Foam::vtk::vtuCells& cells)
{
    const Foam::labelList& stream = cells.faceLabels();
    const Foam::labelList& ends = cells.faceOffsets();
    std::vector<std::int64_t> faceIds, faceOffsets {0}, cellFaces, cellOffsets {0};
    std::size_t at = 0;
    for (Foam::label cell = 0; cell < cells.size(); ++cell)
    {
        if (ends[cell] >= 0)
        {
            const Foam::label nFaces = stream[at++];
            for (Foam::label face = 0; face < nFaces; ++face)
            {
                const Foam::label nPoints = stream[at++];
                faceIds.insert(faceIds.end(), &stream[at], &stream[at] + nPoints);
                at += static_cast<std::size_t>(nPoints);
                cellFaces.push_back(static_cast<std::int64_t>(faceOffsets.size() - 1));
                faceOffsets.push_back(static_cast<std::int64_t>(faceIds.size()));
            }
            if (at != static_cast<std::size_t>(ends[cell]))
            {
                throw std::runtime_error(
                    "vtk_cells: the face stream of a polyhedron is inconsistent"
                );
            }
        }
        cellOffsets.push_back(static_cast<std::int64_t>(cellFaces.size()));
    }
    nb::dict faces;
    faces["connectivity"] = numpyArray(std::move(faceIds));
    faces["offsets"] = numpyArray(std::move(faceOffsets));
    faces["cell_faces"] = numpyArray(std::move(cellFaces));
    faces["cell_offsets"] = numpyArray(std::move(cellOffsets));
    return faces;
}

nb::dict vtkCells(const Foam::fvMesh& mesh)
{
    const Foam::vtk::vtuCells cells(mesh, Foam::vtk::vtuCells::contentType::XML, false);
    nb::dict grid;
    grid["points"] = numpyArray(coordinates(mesh.points()), 3);
    grid["connectivity"] = numpyArray(ids(cells.vertLabels()));
    grid["offsets"] = numpyArray(startingAtZero(cells.vertOffsets()));
    grid["cell_types"] =
        numpyArray(std::vector<std::uint8_t>(cells.cellTypes().begin(), cells.cellTypes().end()));
    grid["faces"] = cells.faceLabels().empty() ? nb::none() : nb::object(polyhedronFaces(cells));
    return grid;
}

std::uint8_t faceType(Foam::label nPoints)
{
    if (nPoints == 3) return vtkTriangle;
    if (nPoints == 4) return vtkQuad;
    return vtkPolygon;
}

nb::dict patchGrid(const Foam::polyPatch& patch, Foam::label index)
{
    std::vector<std::int64_t> connectivity, offsets {0};
    std::vector<std::uint8_t> types;
    for (const Foam::face& f : patch.localFaces())
    {
        connectivity.insert(connectivity.end(), f.begin(), f.end());
        offsets.push_back(static_cast<std::int64_t>(connectivity.size()));
        types.push_back(faceType(f.size()));
    }
    nb::dict grid;
    grid["name"] = std::string(patch.name());
    grid["index"] = index;
    grid["points"] = numpyArray(coordinates(patch.localPoints()), 3);
    grid["connectivity"] = numpyArray(std::move(connectivity));
    grid["offsets"] = numpyArray(std::move(offsets));
    grid["cell_types"] = numpyArray(std::move(types));
    return grid;
}

// Every patch but the processor and empty ones: those every rank has, which carry values.
nb::list vtkPatches(const Foam::fvMesh& mesh)
{
    nb::list patches;
    const Foam::polyBoundaryMesh& boundary = mesh.boundaryMesh();
    for (Foam::label index = 0; index < boundary.size(); ++index)
    {
        const Foam::polyPatch& patch = boundary[index];
        if (!Foam::isA<Foam::processorPolyPatch>(patch) && !Foam::isA<Foam::emptyPolyPatch>(patch))
        {
            patches.append(patchGrid(patch, index));
        }
    }
    return patches;
}

template<class Type>
nb::list patchValues(const Foam::GeometricField<Type, Foam::fvPatchField, Foam::volMesh>& field)
{
    nb::list patches;
    for (const Foam::fvPatchField<Type>& values : field.boundaryField())
    {
        std::vector<double> flat;
        flat.reserve(values.size() * Foam::pTraits<Type>::nComponents);
        for (const Type& value : values)
        {
            for (Foam::direction i = 0; i < Foam::pTraits<Type>::nComponents; ++i)
            {
                flat.push_back(Foam::component(value, i));
            }
        }
        patches.append(numpyArray(std::move(flat), Foam::pTraits<Type>::nComponents));
    }
    return patches;
}

} // namespace

void registerVtkMesh(nb::module_& m)
{
    m.def(
        "vtk_cells",
        &vtkCells,
        "mesh"_a,
        "The mesh's cells as VTK unstructured-grid arrays (points, connectivity, offsets, "
        "cell_types; faces: the polyhedra's, None without any)."
    );
    m.def(
        "vtk_patches",
        &vtkPatches,
        "mesh"_a,
        "Each patch but the processor and empty ones as VTK arrays of its faces (name, index "
        "in the boundary, points, connectivity, offsets, cell_types)."
    );
    m.def(
        "patch_values",
        &patchValues<Foam::scalar>,
        "field"_a,
        "The values of an OpenFOAM volScalarField on each patch, in boundary order."
    );
    m.def(
        "patch_values",
        &patchValues<Foam::vector>,
        "field"_a,
        "The values of an OpenFOAM volVectorField on each patch, in boundary order."
    );
}

} // namespace NeoFOAM::bindings
