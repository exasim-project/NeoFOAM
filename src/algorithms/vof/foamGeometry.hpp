// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

#include "processorFvPatch.H"
#include "surfaceFields.H"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief OpenFOAM's interpolation and snGrad geometry of the internal and processor faces, on the
 * device, in NeoN's face order: the internal faces, then the processor faces (OpenFOAM's
 * processorFvPatch values).
 *
 * @detail NeoN's mesh cannot provide these bit for bit: its GeometryScheme frees the cell and
 * face centres after first use and computes its own weights and delta coefficients, which round
 * differently. Copied from the OpenFOAM mesh once and cached in the NeoN mesh's stencil database
 * (see foamGeometry). The boundary delta coefficients need no copy: the NeoN boundary mesh already
 * holds OpenFOAM's fvPatch::deltaCoeffs.
 */
struct FoamGeometry
{
    /// surfaceInterpolation::weights
    NeoN::Vector<NeoN::scalar> weights;
    /// C[neighbour] - C[owner]; processorFvPatch::delta on the processor faces
    NeoN::Vector<NeoN::Vec3> delta;
    /// surfaceInterpolation::nonOrthDeltaCoeffs
    NeoN::Vector<NeoN::scalar> nonOrthDeltaCoeffs;
    /// surfaceInterpolation::nonOrthCorrectionVectors
    NeoN::Vector<NeoN::Vec3> nonOrthCorrectionVectors;
    /// interfaceProperties' deltaN = 1e-8/cbrt(average(V)), averaged over all ranks
    NeoN::scalar deltaN;
};

/* @brief The internal values of an OpenFOAM surface field followed by its values on the processor
 * patches in patch order: NeoN's order of the internal and processor faces.
 */
template<typename Type>
Foam::Field<Type>
withProcessorFaces(const Foam::GeometricField<Type, Foam::fvsPatchField, Foam::surfaceMesh>& field)
{
    Foam::Field<Type> values(field.primitiveField());
    for (const auto& patchField : field.boundaryField())
    {
        if (Foam::isA<Foam::processorFvPatch>(patchField.patch()))
        {
            values.append(patchField);
        }
    }
    return values;
}

/* @brief The FoamGeometry of the mesh in @p rt, copied to the device on first use.
 *
 * @detail @p mesh is the mesh of the fields the caller works on; it must be the runtime's NeoN
 * mesh (std::invalid_argument otherwise), since the geometry is OpenFOAM's for that mesh. The
 * device copies live on the runtime's executor, so the fields must live there too.
 */
const FoamGeometry& foamGeometry(RunTime& rt, const NeoN::UnstructuredMesh& mesh);

/* @brief Faces of every cell in fvc::surfaceSum's order.
 *
 * @detail Internal faces by index (as owner or neighbour), then the physical boundary faces, stored
 * as nInternalFaces + nProcFaces + boundary index, then the processor faces by index (as owner),
 * as OpenFOAM's processor patches follow the others. A face f < nInternalFaces + nProcFaces indexes
 * the mesh face arrays and a surface field's internal vector. A per-cell gather in this order adds
 * up exactly as OpenFOAM does, which atomics on threads cannot. Built once per mesh and cached in
 * its stencil database.
 */
struct CellFaces
{
    NeoN::Vector<NeoN::localIdx> offsets;
    NeoN::Vector<NeoN::localIdx> faces;
};

/* @brief The CellFaces of @p mesh, built on first use. */
const CellFaces& cellFaces(const NeoN::UnstructuredMesh& mesh);

/* @brief fvc::grad(psi) under "Gauss linear" (gaussGrad::gradf) with OpenFOAM's @p weights.
 *
 * Cell values only, summed in OpenFOAM's order (internal faces, then boundary faces, then / V)
 * on Serial; the parallel backends add the face contributions atomically, in an order that
 * changes from run to run, so CPU (threads) and GPU results are not reproducible bit for bit.
 * A processor face takes lerp(N, P, w) with the neighbour value from the field's ghost cell, so
 * the field's boundary conditions must be corrected. @p weights covers the internal and processor
 * faces.
 * Returns the owned cells' gradient followed by the ghost cells', exchanged with the neighbour
 * ranks.
 */
NeoN::Vector<NeoN::Vec3> gaussLinearGrad(
    const nnfvcc::VolumeField<NeoN::scalar>& psi,
    NeoN::View<const NeoN::scalar> weights
);

} // namespace NeoFOAM
