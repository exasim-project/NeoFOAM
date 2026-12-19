// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <stdexcept>
#include <string>
#include <utility>

#include "NeoN/core/parallelAlgorithms.hpp"

#include "NeoFOAM/algorithms/vof/twoPhaseMixture.hpp"

#include "IOdictionary.H"
#include "dimensionedScalar.H"
#include "wordList.H"

namespace fvcc = NeoN::finiteVolume::cellCentred;

namespace NeoFOAM
{

namespace
{

using NeoN::localIdx;
using NeoN::scalar;

void mixtureDensityValues(
    const NeoN::Vector<scalar>& alpha1,
    scalar rho1,
    scalar rho2,
    NeoN::Vector<scalar>& rho
)
{
    const auto a = alpha1.view();
    auto r = rho.view();
    NeoN::parallelFor(
        rho.exec(),
        {0, rho.size()},
        NEON_LAMBDA(const localIdx i) {
            const scalar alpha2 = 1.0 - a[i];
            r[i] = a[i] * rho1 + alpha2 * rho2;
        },
        "twoPhase::mixtureDensity"
    );
}

// Kokkos::clamp passes NaN and the sign of zero through, as Scalar.H's clamp(val, zero_one) does.
void mixtureViscosityValues(
    const NeoN::Vector<scalar>& alpha1,
    const TwoPhaseTransportProperties& p,
    NeoN::Vector<scalar>& nu
)
{
    const auto a = alpha1.view();
    auto n = nu.view();
    const scalar rho1 = p.rho1;
    const scalar nu1 = p.nu1;
    const scalar rho2 = p.rho2;
    const scalar nu2 = p.nu2;
    NeoN::parallelFor(
        nu.exec(),
        {0, nu.size()},
        NEON_LAMBDA(const localIdx i) {
            const scalar limited = Kokkos::clamp(a[i], 0.0, 1.0);
            const scalar mu = limited * rho1 * nu1 + (1.0 - limited) * rho2 * nu2;
            n[i] = mu / (limited * rho1 + (1.0 - limited) * rho2);
        },
        "twoPhase::mixtureViscosity"
    );
}

// The phase sub-dictionary's Newtonian nu and rho, as viscosityModels::Newtonian and
// incompressibleTwoPhaseMixture read them.
std::pair<scalar, scalar>
readNewtonianPhase(const Foam::dictionary& phaseDict, const Foam::word& phase)
{
    const Foam::word model = phaseDict.get<Foam::word>("transportModel");
    if (model != "Newtonian")
    {
        throw std::runtime_error(
            "two-phase mixture: phase '" + phase + "' uses transportModel " + model
            + "; only Newtonian is supported"
        );
    }
    const Foam::dimensionedScalar rho("rho", Foam::dimDensity, phaseDict);
    const Foam::dimensionedScalar nu("nu", Foam::dimViscosity, phaseDict);
    return {rho.value(), nu.value()};
}

} // namespace

TwoPhaseTransportProperties readTwoPhaseTransportProperties(RunTime& rt)
{
    const Foam::IOdictionary transportProperties(Foam::IOobject(
        "transportProperties",
        rt.mesh.time().constant(),
        rt.mesh,
        Foam::IOobject::MUST_READ,
        Foam::IOobject::NO_WRITE,
        Foam::IOobject::NO_REGISTER
    ));
    const Foam::wordList phases(transportProperties.get<Foam::wordList>("phases"));
    if (phases.size() != 2)
    {
        throw std::runtime_error("transportProperties: 'phases' must list exactly two phases");
    }
    // surfaceTensionModel::New: a sigma dictionary selects a model by its type, of which only
    // constant (sigma read from that dictionary) is supported; a plain entry is constant too.
    const Foam::dictionary* sigmaDict = transportProperties.findDict("sigma");
    if (sigmaDict != nullptr && sigmaDict->get<Foam::word>("type") != "constant")
    {
        throw std::runtime_error(
            "transportProperties: sigma must be constant; surface tension models are not "
            "supported"
        );
    }
    const auto [rho1, nu1] = readNewtonianPhase(transportProperties.subDict(phases[0]), phases[0]);
    const auto [rho2, nu2] = readNewtonianPhase(transportProperties.subDict(phases[1]), phases[1]);
    const Foam::dimensionedScalar sigma(
        "sigma",
        Foam::dimensionSet(1, 0, -2, 0, 0),
        sigmaDict != nullptr ? *sigmaDict : transportProperties
    );
    return {phases[0], phases[1], rho1, nu1, rho2, nu2, sigma.value()};
}

void updateMixtureDensity(
    const fvcc::VolumeField<scalar>& alpha1,
    scalar rho1,
    scalar rho2,
    fvcc::VolumeField<scalar>& rho
)
{
    mixtureDensityValues(alpha1.internalVector(), rho1, rho2, rho.internalVector());
    mixtureDensityValues(alpha1.boundaryData().value(), rho1, rho2, rho.boundaryData().value());
    rho.boundaryData().markGhostsExchanged(alpha1.boundaryData().ghostsExchanged());
}

void updateMixtureViscosity(
    const fvcc::VolumeField<scalar>& alpha1,
    const TwoPhaseTransportProperties& properties,
    fvcc::VolumeField<scalar>& nu
)
{
    mixtureViscosityValues(alpha1.internalVector(), properties, nu.internalVector());
    mixtureViscosityValues(alpha1.boundaryData().value(), properties, nu.boundaryData().value());
    nu.boundaryData().markGhostsExchanged(alpha1.boundaryData().ghostsExchanged());
}

} // namespace NeoFOAM
