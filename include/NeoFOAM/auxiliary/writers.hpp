// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors
#pragma once

#include "NeoN/core/error.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/core/vector/vectorTypeDefs.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "fvMesh.H"
#include "volFields.H"
#include "surfaceFields.H"

#include "NeoFOAM/auxiliary/convert.hpp"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace detail
{

/*@brief copy from neon src field on device to dest OF field*/
template<class SrcField, class DestField>
void copyImpl(const SrcField& src, DestField& dest)
{
    NF_ASSERT_EQUAL(dest.size(), src.size());
    auto srcHost = src.copyToHost();
    auto srcView = srcHost.view();
    for (int i = 0; i < dest.size(); i++)
    {
        dest[i] = convert(srcView[i]);
    }
}
}

/*@brief writes a NeoN field back to disk using OF field file format*/
void write(const NeoN::scalarVector& sf, const Foam::fvMesh& mesh, const std::string fieldName);

/*@brief writes a NeoN field back to disk using OF field file format*/
void write(
    const NeoN::Vector<NeoN::Vec3>& sf,
    const Foam::fvMesh& mesh,
    const std::string fieldName
);

/*@brief writes a NeoN field back to disk using OF field file format.
 * The file carries the dimensions of the registered or start-time field of that name,
 * `dimensions` if there is neither. */
void write(
    const fvcc::VolumeField<NeoN::scalar>& volField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions = Foam::dimless
);

/*@brief writes a NeoN field back to disk using OF field file format*/
void write(const fvcc::VolumeField<NeoN::Vec3>& volField, const Foam::fvMesh& mesh);

/*@brief writes a NeoN surface field back to disk using OF field file format.
 * internalVector() holds the internal faces, then the processor faces, which go to the processor
 * patches; boundaryData().value() the physical patches. The file carries
 * `dimensions`, so OpenFOAM can read it back as the field it stands for (a flux). */
void write(
    const fvcc::SurfaceField<NeoN::scalar>& surfField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions = Foam::dimless
);

/*@brief writes a NeoN surface field back to disk using OF field file format*/
void write(const fvcc::SurfaceField<NeoN::Vec3>& surfField, const Foam::fvMesh& mesh);

} // namespace Foam
