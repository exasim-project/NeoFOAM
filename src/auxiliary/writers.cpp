// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors
//
#include "NeoFOAM/auxiliary/writers.hpp"

#include "processorFvPatch.H"

namespace NeoFOAM
{

namespace
{

/* @brief copies a NeoN field into an OpenFOAM field, boundary values included
 *
 * The internal vector holds the cells or internal faces, then the values on the processor patches
 * (the ghost cells or the processor faces), the boundary data the physical patches, each in patch
 * order.
 */
template<typename NeoNField, typename FoamField>
void copyField(const NeoNField& field, FoamField& foamField)
{
    const auto internalHost = field.internalVector().copyToHost();
    const auto boundaryHost = field.boundaryData().value().copyToHost();
    const auto copyNext = [](auto& target, const auto source, NeoN::localIdx& next)
    {
        for (auto& value : target)
        {
            value = convert(source[next++]);
        }
    };
    NeoN::localIdx nextInternal = 0;
    NeoN::localIdx nextBoundary = 0;
    copyNext(foamField.primitiveFieldRef(), internalHost.view(), nextInternal);
    for (auto& patchField : foamField.boundaryFieldRef())
    {
        if (Foam::isA<Foam::processorFvPatch>(patchField.patch()))
        {
            copyNext(patchField, internalHost.view(), nextInternal);
        }
        else
        {
            copyNext(patchField, boundaryHost.view(), nextBoundary);
        }
    }
    NF_ASSERT_EQUAL(nextInternal, internalHost.size());
    NF_ASSERT_EQUAL(nextBoundary, boundaryHost.size());
}

template<typename FoamField, typename NeoNField>
void writeVolumeField(
    const NeoNField& volField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions
)
{
    // Prefer an already-registered OF field (preserves original BC types such as fixedValue/
    // zeroGradient). If the caller registered ofP/ofU in the mesh object registry (without
    // NO_REGISTER), the getObjectPtr path is taken and the BC structure is correct.
    // Fall back: read from the start-time directory (READ_IF_PRESENT) to recover the original
    // BC types written by decomposePar / case setup. Without this the IOobject defaults all
    // boundary patches to 'calculated', erasing the pressure-reference fixedValue BC and making
    // the pressure equation singular on restart.
    if (FoamField* regField = mesh.getObjectPtr<FoamField>(volField.name))
    {
        copyField(volField, *regField);
        regField->write();
        return;
    }

    // Not registered — read from start-time directory to obtain the original BC types.
    // READ_IF_PRESENT: if the file exists in startTime (e.g. "0/p"), the BC types are
    // preserved; if not (e.g. non-zero startTime and no file), defaults are used.
    FoamField foamField(
        Foam::IOobject(
            volField.name,
            mesh.time().timeName(mesh.time().startTime().value()),
            mesh,
            Foam::IOobject::READ_IF_PRESENT,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensioned<typename FoamField::value_type>(dimensions, Foam::Zero)
    );
    foamField.writeOpt(Foam::IOobject::AUTO_WRITE);
    foamField.rename(volField.name);
    copyField(volField, foamField);
    foamField.write();
}

template<typename FoamField, typename NeoNField>
void writeSurfaceField(
    const NeoNField& surfField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions
)
{
    FoamField foamField(
        Foam::IOobject(
            surfField.name,
            mesh.time().timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::AUTO_WRITE
        ),
        mesh,
        Foam::dimensioned<typename FoamField::value_type>(dimensions, Foam::Zero)
    );
    copyField(surfField, foamField);
    foamField.write();
}

}

void write(const NeoN::scalarVector& sf, const Foam::fvMesh& mesh, const std::string fieldName)
{
    Foam::volScalarField* field = mesh.getObjectPtr<Foam::volScalarField>(fieldName);
    if (field)
    {
        detail::copyImpl(sf, field->ref());
        field->write();
    }
    else
    {
        Foam::volScalarField foamField(
            Foam::IOobject(
                fieldName,
                mesh.time().timeName(),
                mesh,
                Foam::IOobject::NO_READ,
                Foam::IOobject::AUTO_WRITE
            ),
            mesh,
            Foam::dimensionedScalar(Foam::dimless, 0)
        );
        detail::copyImpl(sf, foamField.ref());
        foamField.write();
    }
}

void write(
    const NeoN::Vector<NeoN::Vec3>& sf,
    const Foam::fvMesh& mesh,
    const std::string fieldName
)
{
    Foam::volVectorField* field = mesh.getObjectPtr<Foam::volVectorField>(fieldName);
    if (field)
    {
        // field is already present and needs to be updated
        detail::copyImpl(sf, field->ref());
        field->write();
    }
    else
    {
        Foam::volVectorField foamField(
            Foam::IOobject(
                fieldName,
                mesh.time().timeName(),
                mesh,
                Foam::IOobject::NO_READ,
                Foam::IOobject::AUTO_WRITE
            ),
            mesh,
            Foam::dimensionedVector(Foam::dimless, Foam::Zero)
        );
        detail::copyImpl(sf, foamField.ref());

        foamField.write();
    }
}

void write(
    const fvcc::VolumeField<NeoN::scalar>& volField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions
)
{
    writeVolumeField<Foam::volScalarField>(volField, mesh, dimensions);
}

void write(const fvcc::VolumeField<NeoN::Vec3>& volField, const Foam::fvMesh& mesh)
{
    writeVolumeField<Foam::volVectorField>(volField, mesh, Foam::dimless);
}

void write(
    const fvcc::SurfaceField<NeoN::scalar>& surfField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions
)
{
    writeSurfaceField<Foam::surfaceScalarField>(surfField, mesh, dimensions);
}

void write(const fvcc::SurfaceField<NeoN::Vec3>& surfField, const Foam::fvMesh& mesh)
{
    writeSurfaceField<Foam::surfaceVectorField>(surfField, mesh, Foam::dimless);
}

}
