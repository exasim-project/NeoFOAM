// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include "NeoFOAM/auxiliary/gravity.hpp"

namespace NeoFOAM
{

Foam::uniformDimensionedVectorField readGravity(const RunTime& rt)
{
    return Foam::uniformDimensionedVectorField(Foam::IOobject(
        "g",
        rt.mesh.time().constant(),
        rt.mesh,
        Foam::IOobject::MUST_READ,
        Foam::IOobject::NO_WRITE,
        Foam::IOobject::NO_REGISTER
    ));
}

Foam::scalar readHRef(const RunTime& rt)
{
    const Foam::uniformDimensionedScalarField hRef(
        Foam::IOobject(
            "hRef",
            rt.mesh.time().constant(),
            rt.mesh,
            Foam::IOobject::READ_IF_PRESENT,
            Foam::IOobject::NO_WRITE,
            Foam::IOobject::NO_REGISTER
        ),
        Foam::dimensionedScalar(Foam::word::null, Foam::dimLength, Foam::Zero)
    );
    return hRef.value();
}

Foam::scalar ghRef(const Foam::vector& g, Foam::scalar hRef)
{
    if (Foam::mag(g) > Foam::SMALL)
    {
        return g & ((Foam::cmptMag(g) / Foam::mag(g)) * hRef);
    }
    return 0.0;
}

} // namespace NeoFOAM
