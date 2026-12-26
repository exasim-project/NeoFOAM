// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2023 NeoFOAM authors
#pragma once

#include <tuple>

#include "NeoN/core/executor/executor.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"

#include "argList.H"
#include "fvc.H"

namespace NeoFOAM
{

/*@brief based on the Courant number this function synchronizes the deltaT value in both runtimes*/
void setDeltaT(Foam::Time& ofRunTime, RunTime& nfRunTime, Foam::scalar coNum);

/*@brief syncroncize between OpenFOAM and NeoFOAM runtimes */
void syncRunTimes(Foam::Time& ofRunTime, RunTime& nfRunTime, Foam::scalar coNum);

/* @brief create a NeoN executor from a dictionary
 * @return the Neon::Executor
 */
NeoN::Executor createExecutor(const Foam::dictionary& dict);

/* @brief create a NeoN executor from its name
 * @return the Neon::Executor
 */
NeoN::Executor createExecutor(const Foam::word& execName);

/* @brief create a NeoN executor from its name, with the dictionary's optional allocator entries
 * @return the Neon::Executor
 */
NeoN::Executor createExecutor(const Foam::word& execName, const Foam::dictionary& dict);

/* @brief create a NeoN executor, preferring the -executor CLI flag over the dictionary entry
 * @return the NeoN::Executor
 */
NeoN::Executor createExecutor(const Foam::argList& args, const Foam::dictionary& dict);

/* @brief create the commonly required objects for a simulation on the mesh of a region
 * @return a tuple of the executor, the controlDict, the schemesDict, the  solutionDict*/
RunTime createAdapterRunTime(
    const Foam::Time& runTime,
    const NeoN::Executor exec,
    const Foam::word& regionName = Foam::polyMesh::defaultRegion
);

/* @brief create a struct holding the commonly required objects for a simulation
 * @return the RunTime instance*/
RunTime createAdapterRunTime(const Foam::Time& runTime);

/* @brief create a struct holding the commonly required objects for a simulation,
 *        honouring the -executor CLI flag when present
 * @return the RunTime instance*/
RunTime createAdapterRunTime(const Foam::Time& runTime, const Foam::argList& args);

} // namespace NeoFoam
