// SPDX-License-Identifier: GPL-3.0-or-later
//
// SPDX-FileCopyrightText: 2026 NeoFOAM authors
#pragma once

#include "dictionary.H"
#include "volFields.H"

namespace NeoFOAM
{

/* @brief Read the reference cell and value of a field from dict.
 *
 * <field>RefCell is the cell index of the undecomposed mesh. In parallel it is mapped to the
 * processor that owns the cell through cellProcAddressing, so the reference cell does not depend
 * on the decomposition. Foam::setRefCell instead takes it as a cell of the master processor.
 * <field>RefPoint is handled by Foam::setRefCell.
 *
 * refCelli is the local index on the processor that owns the reference cell and -1 on all others.
 * Has to be called on all ranks.
 *
 * Example:
 *   NeoFOAM::setRefCell(ofP, mesh.solutionDict().subDict("PISO"), pRefCell, pRefValue);
 *
 * @return whether the field needs a reference
 */
bool setRefCell(
    const Foam::volScalarField& field,
    const Foam::dictionary& dict,
    Foam::label& refCelli,
    Foam::scalar& refValue
);

} // namespace NeoFOAM
