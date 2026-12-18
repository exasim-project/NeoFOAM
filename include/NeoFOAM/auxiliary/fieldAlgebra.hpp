// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "NeoN/core/primitives/scalar.hpp"
#include "NeoN/core/vector/vector.hpp"

namespace NeoFOAM
{

// Products and sums of scalar fields into an existing field, for loops whose field arithmetic
// would allocate a temporary field per operation. Field is a scalar NeoN VolumeField or
// SurfaceField; internal and boundary values are written, and out may be x or y.

/* @brief out = a*x + b*y.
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

/* @brief out = x*y.
 *
 * @code
 * NeoFOAM::multiply(rho, rAU, rhorAU);
 * @endcode
 */
template<typename Field>
void multiply(const Field& x, const Field& y, Field& out);

} // namespace NeoFOAM
