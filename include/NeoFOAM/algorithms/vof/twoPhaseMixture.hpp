// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

/* @brief The constant/transportProperties of an incompressible two-phase (VoF) case. */
struct TwoPhaseTransportProperties
{
    std::string phase1; ///< first entry of `phases`; alpha1 is alpha.<phase1>
    std::string phase2;
    NeoN::scalar rho1;
    NeoN::scalar nu1;
    NeoN::scalar rho2;
    NeoN::scalar nu2;
    NeoN::scalar sigma;
};

/* @brief Read constant/transportProperties as incompressibleTwoPhaseMixture does.
 *
 * @detail Throws unless both phases are Newtonian and sigma is constant (`sigma 0.07;` or
 * `sigma { type constant; sigma 0.07; }`).
 *
 * @code
 * const NeoFOAM::TwoPhaseTransportProperties properties =
 *     NeoFOAM::readTwoPhaseTransportProperties(rt);
 * @endcode
 */
TwoPhaseTransportProperties readTwoPhaseTransportProperties(RunTime& rt);

/* @brief alphaEqnSubCycle.H's rho == alpha1*rho1 + alpha2*rho2, alpha1 not clamped, on internal and
 * boundary values.
 *
 * @code
 * NeoFOAM::updateMixtureDensity(alpha1, properties.rho1, properties.rho2, rho);
 * @endcode
 */
void updateMixtureDensity(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    NeoN::scalar rho1,
    NeoN::scalar rho2,
    nnfvcc::VolumeField<NeoN::scalar>& rho
);

/* @brief Mixture kinematic viscosity of incompressibleTwoPhaseMixture::calcNu, alpha1 clamped to
 * [0, 1], on internal and boundary values.
 *
 * @code
 * NeoFOAM::updateMixtureViscosity(alpha1, properties, nu);
 * @endcode
 */
void updateMixtureViscosity(
    const nnfvcc::VolumeField<NeoN::scalar>& alpha1,
    const TwoPhaseTransportProperties& properties,
    nnfvcc::VolumeField<NeoN::scalar>& nu
);

} // namespace NeoFOAM
