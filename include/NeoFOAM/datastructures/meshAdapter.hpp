// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2023 NeoFOAM authors

#pragma once

#include <functional>
#include <memory>
#include <string>

#include "NeoN/core/executor/executor.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include "fvMesh.H"

namespace NeoFOAM
{

/** @brief the names of the physical patches, in the order of computeOffset */
std::vector<std::string> computePatchNames(const Foam::fvMesh& mesh);

/** @brief the patch offsets of the physical patches; the processor patches are no boundary */
std::vector<NeoN::localIdx> computeOffset(const Foam::fvMesh& mesh);

/** @brief the number of faces of the physical patches */
int32_t computeNBoundaryFaces(const Foam::fvMesh& mesh);

/** @brief the processor patches in OpenFOAM's patch order, their faces follow the internal faces */
NeoN::ProcessorPatches computeProcessorPatches(const Foam::fvMesh& mesh);

/** @brief the OpenFOAM face of each NeoN face: NeoN orders the faces
 * [internal | processor | physical], OpenFOAM [internal | physical | processor]. The only place
 * that maps between the two orders, besides the field conversion in readers.hpp and writers.
 */
std::vector<Foam::label> computeFacePermutation(const Foam::fvMesh& mesh);

template<typename FieldT>
FieldT flatBCField(const Foam::fvMesh& mesh, std::function<FieldT(const Foam::fvPatch&)> f);

/** @brief read OpenFOAM mesh and construct NeoN mesh
 * @param exec the executor where to store mesh data
 * @param mesh the OpenFOAM mesh
 * @param fullMeshOnGPU - if false only owner,neighbour,faceAreas and cellVolumes are placed on GPU
 */
NeoN::UnstructuredMesh
readOpenFOAMMesh(const NeoN::Executor exec, const Foam::fvMesh& mesh, bool fullMeshOnGPU = false);

/** @class MeshAdapter
 */
class MeshAdapter : public Foam::fvMesh
{
    using word = Foam::word;

    NeoN::UnstructuredMesh nfMesh_;

    // Private Member Functions

    //- No copy construct
    MeshAdapter(const MeshAdapter&) = delete;

    //- No copy assignment
    void operator=(const MeshAdapter&) = delete;

public:

    //- Runtime type information
    TypeName("MeshAdapter");

    // Constructors

    //- Construct from IOobject
    explicit MeshAdapter(
        const NeoN::Executor exec,
        const Foam::IOobject& io,
        const bool doInit = true
    );

    //- Construct from IOobject or as zero-sized mesh
    //  Boundary is added using addFvPatches() member function
    MeshAdapter(
        const NeoN::Executor exec,
        const Foam::IOobject& io,
        const Foam::zero,
        bool syncPar = true
    );

    //- Construct from components without boundary.
    //  Boundary is added using addFvPatches() member function
    MeshAdapter(
        const NeoN::Executor exec,
        const Foam::IOobject& io,
        Foam::pointField&& points,
        Foam::faceList&& faces,
        Foam::labelList&& allOwner,
        Foam::labelList&& allNeighbour,
        const bool syncPar = true
    );

    //- Construct without boundary from cells rather than owner/neighbour.
    //  Boundary is added using addPatches() member function
    MeshAdapter(
        const NeoN::Executor exec,
        const Foam::IOobject& io,
        Foam::pointField&& points,
        Foam::faceList&& faces,
        Foam::cellList&& cells,
        const bool syncPar = true
    );

    //- Destructor
    virtual ~MeshAdapter() = default;

    NeoN::UnstructuredMesh& nfMesh() { return nfMesh_; }

    const NeoN::UnstructuredMesh& nfMesh() const { return nfMesh_; }

    const NeoN::Executor exec() const { return nfMesh().exec(); }
};

std::unique_ptr<MeshAdapter> createMesh(const NeoN::Executor& exec, const Foam::Time& runTime);

std::unique_ptr<Foam::fvMesh> createMesh(const Foam::Time& runTime);

} // End namespace Foam
