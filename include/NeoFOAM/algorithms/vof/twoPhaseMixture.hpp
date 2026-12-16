// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>

#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"

#include "NeoFOAM/datastructures/runTime.hpp"

namespace NeoFOAM
{

namespace nnfvcc = NeoN::finiteVolume::cellCentred;

// The two-phase mixture of interFoam's createFields.H, UEqn.H and pEqn.H on the device: the
// transport properties, the mixture density and viscosity, and the field products and linear
// interpolation the momentum and pressure equations need without a temporary per operation.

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
 * @detail Use it once at start-up; the mixture operators below take its values. Both phases
 * must use the Newtonian viscosity model and sigma must be a constant (the constant
 * surfaceTensionModel: `sigma 0.07;` or `sigma { type constant; sigma 0.07; }`); anything else
 * throws, since the mixture operators below only implement those.
 *
 * @code
 * const NeoFOAM::TwoPhaseTransportProperties properties =
 *     NeoFOAM::readTwoPhaseTransportProperties(rt);
 * @endcode
 */
TwoPhaseTransportProperties readTwoPhaseTransportProperties(RunTime& rt);

/* @brief rho = alpha1*rho1 + alpha2*rho2 with alpha2 = 1 - alpha1, as alphaEqnSubCycle.H's
 * `rho == alpha1*rho1 + alpha2*rho2` (internal and boundary values, alpha1 not clamped).
 *
 * @detail Use it after every alpha solve, before the momentum equation.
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

/* @brief Mixture kinematic viscosity of incompressibleTwoPhaseMixture::calcNu (Newtonian phases).
 *
 * @detail nu = mu/(a*rho1 + (1 - a)*rho2) with mu = a*rho1*nu1 + (1 - a)*rho2*nu2 and
 * a = clamp(alpha1, 0, 1), in OpenFOAM's evaluation order, on the internal and boundary values.
 * interFoam's laminar stress uses rho*nu (divDevRhoReff), not the mixture's mu. Use it after
 * every alpha solve, as interFoam's mixture.correct().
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

/* @brief out = x*y on the internal and boundary values; @p out may be @p x or @p y.
 *
 * @detail Use it for the field products of interFoam's momentum and pressure equations
 * (rho*nuEff, rho*rAU, interpolate(rho)*phi) without a temporary field per product.
 *
 * @code
 * NeoFOAM::multiply(rho, rAU, rhorAU);
 * @endcode
 */
void multiply(
    const nnfvcc::VolumeField<NeoN::scalar>& x,
    const nnfvcc::VolumeField<NeoN::scalar>& y,
    nnfvcc::VolumeField<NeoN::scalar>& out
);

/* @brief multiply of surface fields. */
void multiply(
    const nnfvcc::SurfaceField<NeoN::scalar>& x,
    const nnfvcc::SurfaceField<NeoN::scalar>& y,
    nnfvcc::SurfaceField<NeoN::scalar>& out
);

/* @brief fvc::interpolate(vf) under "linear" with OpenFOAM's weights, into @p out.
 *
 * @detail Use it where interFoam interpolates a cell field linearly (rAUf, interpolate(rho));
 * NeoN's own linear interpolation computes the weights differently and so rounds differently.
 * Internal faces w*(P - N) + N with the weights cached by foamGeometry, so Serial and CPU match
 * OpenFOAM bit for bit; boundary faces take the patch values. Processor faces interpolate
 * like a coupled patch.
 *
 * @code
 * NeoFOAM::linearInterpolate(rt, rAU, rAUf);
 * @endcode
 */
void linearInterpolate(
    RunTime& rt,
    const nnfvcc::VolumeField<NeoN::scalar>& vf,
    nnfvcc::SurfaceField<NeoN::scalar>& out
);

} // namespace NeoFOAM
