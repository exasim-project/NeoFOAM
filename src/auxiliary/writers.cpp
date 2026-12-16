// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors
//
#include "NeoFOAM/auxiliary/writers.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"

#include "processorFvPatch.H"

namespace NeoFOAM
{

namespace
{

/* @brief copies the patch values of a NeoN field into the boundary of an OpenFOAM field.
 *
 * The physical patches come from the boundary data, in order; a processor patch's values are the
 * entries of @p values behind @p tailStart, one per processor face: the ghost cells of a volume
 * field or the processor faces of a surface field.
 */
template<typename FoamBoundary, typename ValueType>
void copyBoundary(
    FoamBoundary& foamBoundary,
    const NeoN::BoundaryData<ValueType>& boundaryData,
    const NeoN::Vector<ValueType>& values,
    NeoN::localIdx tailStart
)
{
    boundaryData.waitAll();
    const auto boundaryHost = boundaryData.value().copyToHost();
    const auto valuesHost = values.copyToHost();
    NeoN::localIdx physicalPatch = 0;
    NeoN::localIdx tail = tailStart;
    forAll(foamBoundary, patchi)
    {
        auto& foamFieldPatch = foamBoundary[patchi];
        if (Foam::isA<Foam::processorFvPatch>(foamFieldPatch.patch()))
        {
            forAll(foamFieldPatch, bfacei)
            {
                foamFieldPatch[bfacei] = convert(valuesHost.view()[tail++]);
            }
            continue;
        }
        const auto [start, end] = boundaryData.range(physicalPatch++);
        forAll(foamFieldPatch, bfacei)
        {
            foamFieldPatch[bfacei] = convert(boundaryHost.view()[start + bfacei]);
        }
    }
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

void write(const fvcc::VolumeField<NeoN::scalar>& volField, const Foam::fvMesh& mesh)
{
    // Prefer an already-registered OF field (preserves original BC types such as fixedValue/
    // zeroGradient). If the caller registered ofP/ofU in the mesh object registry (without
    // NO_REGISTER), the getObjectPtr path is taken and the BC structure is correct.
    // Fall back: read from the start-time directory (READ_IF_PRESENT) to recover the original
    // BC types written by decomposePar / case setup. Without this the IOobject defaults all
    // boundary patches to 'calculated', erasing the pressure-reference fixedValue BC and making
    // the pressure equation singular on restart.
    Foam::volScalarField* regField = mesh.getObjectPtr<Foam::volScalarField>(volField.name);
    if (regField)
    {
        detail::copyImpl(
            NeoN::take(volField.internalVector(), {0, volField.nOwned()}),
            regField->ref()
        );
        copyBoundary(
            regField->boundaryFieldRef(),
            volField.boundaryData(),
            volField.internalVector(),
            volField.nOwned()
        );
        regField->write();
        return;
    }

    // Not registered — read from start-time directory to obtain the original BC types.
    // READ_IF_PRESENT: if the file exists in startTime (e.g. "0/p"), the BC types are
    // preserved; if not (e.g. non-zero startTime and no file), defaults are used.
    Foam::volScalarField foamField(
        Foam::IOobject(
            volField.name,
            mesh.time().timeName(mesh.time().startTime().value()),
            mesh,
            Foam::IOobject::READ_IF_PRESENT,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensionedScalar(Foam::dimless, Foam::Zero)
    );
    foamField.writeOpt(Foam::IOobject::AUTO_WRITE);
    foamField.rename(volField.name);

    detail::copyImpl(
        NeoN::take(volField.internalVector(), {0, volField.nOwned()}),
        foamField.ref()
    );

    copyBoundary(
        foamField.boundaryFieldRef(),
        volField.boundaryData(),
        volField.internalVector(),
        volField.nOwned()
    );
    foamField.write();
}

void write(const fvcc::VolumeField<NeoN::Vec3>& volField, const Foam::fvMesh& mesh)
{
    // Same BC-preservation strategy as write(VolumeField<scalar>, mesh) above.
    Foam::volVectorField* regField = mesh.getObjectPtr<Foam::volVectorField>(volField.name);
    if (regField)
    {
        detail::copyImpl(
            NeoN::take(volField.internalVector(), {0, volField.nOwned()}),
            regField->ref()
        );
        copyBoundary(
            regField->boundaryFieldRef(),
            volField.boundaryData(),
            volField.internalVector(),
            volField.nOwned()
        );
        regField->write();
        return;
    }

    Foam::volVectorField foamField(
        Foam::IOobject(
            volField.name,
            mesh.time().timeName(mesh.time().startTime().value()),
            mesh,
            Foam::IOobject::READ_IF_PRESENT,
            Foam::IOobject::NO_WRITE
        ),
        mesh,
        Foam::dimensionedVector(Foam::dimless, Foam::Zero)
    );
    foamField.writeOpt(Foam::IOobject::AUTO_WRITE);
    foamField.rename(volField.name);

    detail::copyImpl(
        NeoN::take(volField.internalVector(), {0, volField.nOwned()}),
        foamField.ref()
    );

    copyBoundary(
        foamField.boundaryFieldRef(),
        volField.boundaryData(),
        volField.internalVector(),
        volField.nOwned()
    );
    foamField.write();
}

void write(
    const fvcc::SurfaceField<NeoN::scalar>& surfField,
    const Foam::fvMesh& mesh,
    const Foam::dimensionSet& dimensions
)
{
    Foam::surfaceScalarField foamField(
        Foam::IOobject(
            surfField.name,
            mesh.time().timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::AUTO_WRITE
        ),
        mesh,
        Foam::dimensionedScalar(dimensions, Foam::Zero)
    );
    // the internal faces; the processor faces follow them in internalVector()
    detail::copyImpl(
        NeoN::take(
            surfField.internalVector(),
            {0, static_cast<NeoN::localIdx>(mesh.nInternalFaces())}
        ),
        foamField.primitiveFieldRef()
    );

    copyBoundary(
        foamField.boundaryFieldRef(),
        surfField.boundaryData(),
        surfField.internalVector(),
        static_cast<NeoN::localIdx>(mesh.nInternalFaces())
    );
    foamField.write();
}

void write(const fvcc::SurfaceField<NeoN::Vec3>& surfField, const Foam::fvMesh& mesh)
{
    Foam::surfaceVectorField foamField(
        Foam::IOobject(
            surfField.name,
            mesh.time().timeName(),
            mesh,
            Foam::IOobject::NO_READ,
            Foam::IOobject::AUTO_WRITE
        ),
        mesh,
        Foam::dimensionedVector(Foam::dimless, Foam::Zero)
    );
    // the internal faces; the processor faces follow them in internalVector()
    detail::copyImpl(
        NeoN::take(
            surfField.internalVector(),
            {0, static_cast<NeoN::localIdx>(mesh.nInternalFaces())}
        ),
        foamField.primitiveFieldRef()
    );

    copyBoundary(
        foamField.boundaryFieldRef(),
        surfField.boundaryData(),
        surfField.internalVector(),
        static_cast<NeoN::localIdx>(mesh.nInternalFaces())
    );
    foamField.write();
}

}
