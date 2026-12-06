// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "uniformDimensionedFields.H"

#include "NeoFOAM/datastructures/runTime.hpp"

// The inputs of OpenFOAM's gh.H, shared by the Boussinesq gh/ghf and the VoF frame gravity.

namespace NeoFOAM
{

/* @brief constant/g as readGravitationalAcceleration.H reads it; a missing file is an error. */
Foam::uniformDimensionedVectorField readGravity(const RunTime& rt);

/* @brief readhRef.H's hRef: constant/hRef, 0 when the file is absent. */
Foam::scalar readHRef(const RunTime& rt);

/* @brief gh.H's ghRef = g & (cmptMag(g)/|g|)*hRef; 0 when |g| vanishes. */
Foam::scalar ghRef(const Foam::vector& g, Foam::scalar hRef);

} // namespace NeoFOAM
