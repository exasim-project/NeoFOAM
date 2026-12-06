// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#include "NeoFOAM/compatibility/setRefCell.hpp"

#include "findRefCell.H"
#include "labelIOList.H"

namespace NeoFOAM
{

bool setRefCell(
    const Foam::volScalarField& field,
    const Foam::dictionary& dict,
    Foam::label& refCelli,
    Foam::scalar& refValue
)
{
    const Foam::word refCellName = field.name() + "RefCell";
    if (!Foam::UPstream::parRun() || !dict.found(refCellName))
    {
        return Foam::setRefCell(field, dict, refCelli, refValue);
    }
    if (!field.needReference())
    {
        refCelli = -1;
        return false;
    }

    const Foam::fvMesh& mesh = field.mesh();
    const Foam::label globalRefCell = dict.get<Foam::label>(refCellName);
    Foam::IOobject addressingIO(
        "cellProcAddressing",
        mesh.facesInstance(),
        Foam::polyMesh::meshSubDir,
        mesh,
        Foam::IOobject::MUST_READ,
        Foam::IOobject::NO_WRITE,
        Foam::IOobject::NO_REGISTER
    );
    if (!Foam::returnReduceAnd(addressingIO.typeHeaderOk<Foam::labelIOList>(true)))
    {
        FatalIOErrorInFunction(dict)
            << "No cellProcAddressing to map the global " << refCellName << " " << globalRefCell
            << " to a processor; decompose with decomposePar or use " << field.name() << "RefPoint"
            << exit(Foam::FatalIOError);
    }
    const Foam::labelIOList cellProcAddressing(addressingIO);

    refCelli = cellProcAddressing.find(globalRefCell);
    const Foam::label nOwners =
        Foam::returnReduce<Foam::label>(refCelli >= 0 ? 1 : 0, Foam::sumOp<Foam::label>());
    if (nOwners != 1)
    {
        FatalIOErrorInFunction(dict)
            << "Illegal global cellID " << globalRefCell << " for " << refCellName
            << ". Should be 0.." << Foam::returnReduce(mesh.nCells(), Foam::sumOp<Foam::label>())
            << exit(Foam::FatalIOError);
    }

    dict.readEntry(field.name() + "RefValue", refValue);
    return true;
}

} // namespace NeoFOAM
