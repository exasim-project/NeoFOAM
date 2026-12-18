// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include "NeoN/finiteVolume/cellCentred/boundary.hpp"

#include "NeoFOAM/algorithms/vof/courant.hpp"
#include "NeoFOAM/algorithms/vof/fluxes.hpp"
#include "NeoFOAM/algorithms/vof/mules.hpp"
#include "NeoFOAM/algorithms/vof/twoPhaseMixture.hpp"
#include "NeoFOAM/auxiliary/fieldAlgebra.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"
#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;
namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

namespace
{

using SurfaceScalar = fvcc::SurfaceField<NeoN::scalar>;
using VolumeScalar = fvcc::VolumeField<NeoN::scalar>;

// Without @p out the result is a new field on @p like's mesh; with it the result goes into @p out
// and None is returned. No keep_alive for the borrowed mesh: the runtime outlives its fields by
// convention, as for create_gh or flux.
template<typename Like, typename Into>
nb::object intoOrNew(SurfaceScalar* out, const Like& like, const std::string& name, Into into)
{
    if (out != nullptr)
    {
        into(*out);
        return nb::none();
    }
    SurfaceScalar result(
        like.exec(),
        name,
        like.mesh(),
        fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(like.mesh())
    );
    into(result);
    return nb::cast(std::move(result), nb::rv_policy::move);
}

template<typename Field>
void registerFieldAlgebra(nb::module_& m)
{
    m.def(
        "linear_combination",
        [](double a, const Field& x, double b, const Field& y, Field& out)
        { nf::linearCombination(a, x, b, y, out); },
        "a"_a,
        "x"_a,
        "b"_a,
        "y"_a,
        "out"_a,
        "out = a*x + b*y on internal and boundary values, without a temporary field; out may be "
        "x or y"
    );

    m.def(
        "multiply",
        [](const Field& x, const Field& y, Field& out) { nf::multiply(x, y, out); },
        "x"_a,
        "y"_a,
        "out"_a,
        "out = x*y on internal and boundary values, without a temporary field; out may be x or y"
    );
}

void registerTwoPhaseMixture(nb::module_& m)
{
    nb::class_<nf::TwoPhaseTransportProperties>(
        m,
        "TwoPhaseTransportProperties",
        "constant/transportProperties of a two-phase case (read_two_phase_transport_properties)"
    )
        .def_ro("phase1", &nf::TwoPhaseTransportProperties::phase1)
        .def_ro("phase2", &nf::TwoPhaseTransportProperties::phase2)
        .def_ro("rho1", &nf::TwoPhaseTransportProperties::rho1)
        .def_ro("nu1", &nf::TwoPhaseTransportProperties::nu1)
        .def_ro("rho2", &nf::TwoPhaseTransportProperties::rho2)
        .def_ro("nu2", &nf::TwoPhaseTransportProperties::nu2)
        .def_ro("sigma", &nf::TwoPhaseTransportProperties::sigma);

    m.def(
        "read_two_phase_transport_properties",
        &nf::readTwoPhaseTransportProperties,
        "runtime"_a,
        "constant/transportProperties of a two-phase case (phase1, phase2, rho1, nu1, rho2, nu2, "
        "sigma); Newtonian phases and a constant sigma only"
    );

    m.def(
        "update_mixture_density",
        &nf::updateMixtureDensity,
        "alpha1"_a,
        "rho1"_a,
        "rho2"_a,
        "rho"_a,
        "rho = alpha1*rho1 + (1 - alpha1)*rho2 on internal and boundary values (alphaEqnSubCycle.H)"
    );

    m.def(
        "update_mixture_viscosity",
        &nf::updateMixtureViscosity,
        "alpha1"_a,
        "properties"_a,
        "nu"_a,
        "Mixture kinematic viscosity of incompressibleTwoPhaseMixture::calcNu (Newtonian phases, "
        "alpha1 clamped to [0, 1]) on internal and boundary values"
    );
}

} // namespace

void registerVofOperators(nb::module_& m)
{
    m.def(
        "linear_interpolate",
        [](const VolumeScalar& field, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                field,
                field.name + "f",
                [&](SurfaceScalar& faces) { nf::linearInterpolate(field, faces); }
            );
        },
        "field"_a,
        "out"_a.none() = nb::none(),
        "fvc::interpolate(field) under linear; with out, written into out and None returned"
    );

    m.def(
        "upwind_flux",
        [](const VolumeScalar& alpha, const SurfaceScalar& phi, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                phi,
                "alphaPhiUpwind",
                [&](SurfaceScalar& flux) { nf::upwindAlphaFlux(alpha, phi, flux); }
            );
        },
        "alpha"_a,
        "phi"_a,
        "out"_a.none() = nb::none(),
        "fvc::flux(phi, alpha, 'Gauss upwind'); with out, written into out and None returned"
    );

    m.def(
        "vanleer_flux",
        [](const VolumeScalar& alpha, const SurfaceScalar& phi, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                phi,
                "alphaPhiVanLeer",
                [&](SurfaceScalar& flux) { nf::vanLeerAlphaFlux(alpha, phi, flux); }
            );
        },
        "alpha"_a,
        "phi"_a,
        "out"_a.none() = nb::none(),
        "fvc::flux(phi, alpha, 'Gauss vanLeer'); with out, written into out and None returned"
    );

    m.def(
        "interface_compression_velocity",
        [](const SurfaceScalar& phi, double cAlpha, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                phi,
                "phic",
                [&](SurfaceScalar& phic) { nf::interfaceCompressionVelocity(phi, cAlpha, phic); }
            );
        },
        "phi"_a,
        "c_alpha"_a,
        "out"_a.none() = nb::none(),
        "Interface compression velocity phic = cAlpha*|phi/magSf| (alphaEqn.H), 0 on "
        "boundaries; with out, written into out and None returned"
    );

    m.def(
        "interface_nhatf",
        [](const VolumeScalar& alpha1, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                alpha1,
                "nHatf",
                [&](SurfaceScalar& nHatf) { nf::computeNHatf(alpha1, nHatf); }
            );
        },
        "alpha1"_a,
        "out"_a.none() = nb::none(),
        "Interface unit-normal flux nHatf = nHatfv & Sf (interfaceProperties::calculateK); "
        "with out, written into out and None returned"
    );

    m.def(
        "add_interface_compression_flux",
        &nf::addInterfaceCompressionFlux,
        "alpha1"_a,
        "phic"_a,
        "nhatf"_a,
        "alpha_phi"_a,
        "alpha_phi += fvc::flux(-fvc::flux(-phir, 1 - alpha1, linear), alpha1, linear) with "
        "phir = phic*nhatf; after vanleer_flux into alpha_phi this is interFoam's alphaPhiUn"
    );

    nb::class_<nf::MulesControls>(
        m,
        "MulesControls",
        "The time step and limiter sweeps (fvSolution nLimiterIter) of a MULES call"
    )
        .def(nb::init<NeoN::scalar, int>(), "delta_t"_a, "n_limiter_iter"_a = 3)
        .def_rw("delta_t", &nf::MulesControls::deltaT)
        .def_rw("n_limiter_iter", &nf::MulesControls::nLimiterIter);

    m.def(
        "mules_explicit_solve",
        &nf::mulesExplicitSolve,
        "alpha"_a,
        "alpha_old"_a,
        "phi"_a,
        "alpha_phi"_a,
        "controls"_a,
        "Bounded explicit MULES solve (MULES::explicitSolve; rho=1, Sp=Su=0, static mesh). "
        "alpha is the current corrector's field (upwind flux, local extrema), alpha_old the "
        "field at the start of the time step (psi.oldTime(): bounds and update; may be alpha "
        "itself). Limits alpha_phi in place and advances alpha conservatively."
    );

    m.def(
        "mules_correct",
        &nf::mulesCorrect,
        "alpha"_a,
        "phi"_a,
        "phi_corr"_a,
        "controls"_a,
        "relax_old"_a = 0.0,
        "MULES::correct: limit phi_corr in place and apply it to alpha. phi is the flux whose "
        "boundary value marks outlet faces (interFoam passes alphaPhiUn). relax_old > 0 blends "
        "with the pre-correction field (interFoam aCorr > 0). Boundary values of alpha are not "
        "corrected; call alpha.correct_boundary_conditions(phi), with the volumetric flux, "
        "afterwards."
    );

    m.def(
        "courant_numbers",
        &nf::courantNumbers,
        "alpha"_a,
        "phi"_a,
        "delta_t"_a,
        "(CoNum, alphaCoNum) of advectorVoF's setDeltaT.H: 0.5*max(surfaceSum(|phi|)/V)*delta_t, "
        "the second over the cells with 0.01 < alpha < 0.99 (advectorVoF's strict bounds; "
        "interFoam's nearInterface() includes 0.01 and 0.99)"
    );

    registerFieldAlgebra<VolumeScalar>(m);
    registerFieldAlgebra<SurfaceScalar>(m);
    registerTwoPhaseMixture(m);
}

} // namespace NeoFOAM::bindings
