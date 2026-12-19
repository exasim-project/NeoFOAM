// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "NeoN/core/parallelAlgorithms.hpp"

#include "NeoFOAM/auxiliary/convert.hpp"
#include "NeoFOAM/auxiliary/gravity.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"

#include "IOdictionary.H"
#include "surfaceFields.H"
#include "uniformDimensionedFields.H"
#include "volFields.H"

namespace NeoFOAM
{

namespace
{

Foam::IOobject
constantFile(const RunTime& rt, const Foam::word& name, Foam::IOobject::readOption read)
{
    return Foam::IOobject(
        name,
        rt.mesh.time().constant(),
        rt.mesh.thisDb(),
        read,
        Foam::IOobject::NO_WRITE,
        Foam::IOobject::NO_REGISTER
    );
}

// constant/g, as readGravitationalAcceleration.H reads it: a missing file is a FatalError there
// too, so a case with buoyancy must carry one.
Foam::vector readGravity(const RunTime& rt)
{
    return Foam::uniformDimensionedVectorField(constantFile(rt, "g", Foam::IOobject::MUST_READ))
        .value();
}

// constant/hRef of readhRef.H: optional, default 0.
Foam::scalar readHRef(const RunTime& rt)
{
    return Foam::uniformDimensionedScalarField(
               constantFile(rt, "hRef", Foam::IOobject::READ_IF_PRESENT),
               Foam::dimensionedScalar(Foam::word::null, Foam::dimLength, Foam::Zero)
    )
        .value();
}

Foam::autoPtr<Foam::Function1<Foam::vector>> readFrameAcceleration(const RunTime& rt)
{
    const Foam::IOdictionary dict(constantFile(rt, "frameAcceleration", Foam::IOobject::MUST_READ));
    return Foam::Function1<Foam::vector>::New("acceleration", dict, &rt.mesh.thisDb());
}

// The centres come from OpenFOAM because NeoN's GeometryScheme frees the mesh's own once it has
// used them. The factor turns their sliced patches into calculated ones, which constructFrom reads.
nnfvcc::VolumeField<NeoN::Vec3> cellCentres(const RunTime& rt)
{
    return constructFrom(rt.exec, rt.nfMesh, Foam::volVectorField(1.0 * rt.mesh.C()));
}

nnfvcc::SurfaceField<NeoN::Vec3> faceCentres(const RunTime& rt)
{
    return constructFrom(rt.exec, rt.nfMesh, Foam::surfaceVectorField(1.0 * rt.mesh.Cf()));
}

nnfvcc::VolumeField<NeoN::scalar> emptyGh(const RunTime& rt)
{
    using Boundary = nnfvcc::VolumeBoundary<NeoN::scalar>;
    return {rt.exec, "gh", rt.nfMesh, nnfvcc::createCalculatedBCs<Boundary>(rt.nfMesh)};
}

nnfvcc::SurfaceField<NeoN::scalar> emptyGhf(const RunTime& rt)
{
    using Boundary = nnfvcc::SurfaceBoundary<NeoN::scalar>;
    return {rt.exec, "ghf", rt.nfMesh, nnfvcc::createCalculatedBCs<Boundary>(rt.nfMesh)};
}

// gh.H's (g & centres) - ghRef on the internal values and the boundary faces of head.
template<typename Head, typename Centres>
void fillHead(Head& head, const Centres& centres, const Foam::vector& gravity, NeoN::scalar hRef)
{
    const NeoN::scalar magG = Foam::mag(gravity);
    const NeoN::scalar ghRef =
        magG > Foam::SMALL ? gravity & (Foam::cmptMag(gravity) / magG * hRef) : 0.0;
    const NeoN::Vec3 g = convert(gravity);
    auto [internal, boundary] = NeoN::views(head.internalVector(), head.boundaryData().value());
    const auto [centresIn, centresBc] =
        NeoN::views(centres.internalVector(), centres.boundaryData().value());
    NeoN::parallelFor(
        head.exec(),
        {0, internal.size()},
        NEON_LAMBDA(const NeoN::localIdx i) { internal[i] = (g & centresIn[i]) - ghRef; },
        "gravity::internalHead"
    );
    NeoN::parallelFor(
        head.exec(),
        {0, boundary.size()},
        NEON_LAMBDA(const NeoN::localIdx i) { boundary[i] = (g & centresBc[i]) - ghRef; },
        "gravity::boundaryHead"
    );
}

} // namespace

nnfvcc::VolumeField<NeoN::scalar> createGh(const RunTime& rt)
{
    auto gh = emptyGh(rt);
    fillHead(gh, cellCentres(rt), readGravity(rt), readHRef(rt));
    gh.exchangeGhostCells();
    return gh;
}

nnfvcc::SurfaceField<NeoN::scalar> createGhf(const RunTime& rt)
{
    auto ghf = emptyGhf(rt);
    fillHead(ghf, faceCentres(rt), readGravity(rt), readHRef(rt));
    return ghf;
}

FrameGravity::FrameGravity(const RunTime& rt)
    : g_(readGravity(rt))
    , hRef_(readHRef(rt))
    , acceleration_(readFrameAcceleration(rt))
    , cellCentres_(cellCentres(rt))
    , faceCentres_(faceCentres(rt))
    , gh_(emptyGh(rt))
    , ghf_(emptyGhf(rt))
{
    update(rt.mesh.time().value());
}

void FrameGravity::update(NeoN::scalar t)
{
    const Foam::vector g = g_ - acceleration_->value(t);
    fillHead(gh_, cellCentres_, g, hRef_);
    gh_.exchangeGhostCells();
    fillHead(ghf_, faceCentres_, g, hRef_);
}

} // namespace NeoFOAM
