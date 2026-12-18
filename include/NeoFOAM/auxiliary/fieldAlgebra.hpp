// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"

namespace NeoFOAM
{

/* @brief out = a*x + b*y on internal and boundary values, without a temporary field.
 *
 * @detail Field is a scalar NeoN VolumeField or SurfaceField; out may be x or y.
 *
 * @code
 * NeoFOAM::linearCombination(1.0, alphaPhi, 1.0, alphaPhiCorr, alphaPhi); // alphaPhi += corr
 * @endcode
 */
template<typename Field>
void linearCombination(NeoN::scalar a, const Field& x, NeoN::scalar b, const Field& y, Field& out);

/* @brief linearCombination of plain vectors. */
void linearCombination(
    NeoN::scalar a,
    const NeoN::Vector<NeoN::scalar>& x,
    NeoN::scalar b,
    const NeoN::Vector<NeoN::scalar>& y,
    NeoN::Vector<NeoN::scalar>& out
);

} // namespace NeoFOAM
