// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

#define CATCH_CONFIG_RUNNER // Define this before including catch.hpp to create
                            // a custom main

#include "common.hpp"

#include "labelIOList.H"

#include "NeoFOAM/compatibility/setRefCell.hpp"

extern Foam::Time* timePtr; // A single time object (parallel runtime set up by the MPI catch main)

// setup_snGrad is decomposed by scotch when the test case is set up, so the owner of each global
// cell is read from cellProcAddressing instead of being hard-coded. The per-rank checks use CHECK
// because setRefCell reduces over all ranks and a rank leaving the loop early would hang the
// others.
TEST_CASE("Distributed setRefCell")
{
    Foam::Time& runTime = *timePtr;
    Foam::fvMesh mesh(Foam::IOobject(
        Foam::polyMesh::defaultRegion,
        runTime.timeName(),
        runTime,
        Foam::IOobject::MUST_READ
    ));
    Foam::volScalarField T(
        Foam::IOobject("T", runTime.timeName(), mesh, Foam::IOobject::MUST_READ),
        mesh
    );
    REQUIRE(T.needReference());

    const Foam::labelIOList cellProcAddressing(Foam::IOobject(
        "cellProcAddressing",
        mesh.facesInstance(),
        Foam::polyMesh::meshSubDir,
        mesh,
        Foam::IOobject::MUST_READ
    ));

    const Foam::label nGlobalCells = Foam::returnReduce(mesh.nCells(), Foam::sumOp<Foam::label>());
    // only cells off the master at a shifted index tell the mapping apart from Foam::setRefCell's
    Foam::label nRemoteCells = 0;
    for (Foam::label globalCell = 0; globalCell < nGlobalCells; ++globalCell)
    {
        Foam::dictionary dict;
        dict.add("TRefCell", globalCell);
        dict.add("TRefValue", 1.5);
        Foam::label refCell = -2;
        Foam::scalar refValue = 0;

        const bool needsReference = NeoFOAM::setRefCell(T, dict, refCell, refValue);

        CHECK(needsReference);
        CHECK(refValue == 1.5);
        const Foam::label nOwners =
            Foam::returnReduce<Foam::label>(refCell >= 0 ? 1 : 0, Foam::sumOp<Foam::label>());
        CHECK(nOwners == 1);
        if (refCell >= 0)
        {
            const bool isLocalCell = refCell < cellProcAddressing.size();
            CHECK(isLocalCell);
            if (isLocalCell)
            {
                CHECK(cellProcAddressing[refCell] == globalCell);
                if (Foam::Pstream::myProcNo() != 0 && refCell != globalCell) ++nRemoteCells;
            }
        }
        else
        {
            CHECK(refCell == -1);
        }
    }
    REQUIRE(Foam::returnReduce(nRemoteCells, Foam::sumOp<Foam::label>()) > 0);
}
