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

// The return-new / write-into-out convention of the per-step VoF bindings: without @p out the
// result is a new field on @p like's mesh, with it the result goes into @p out (reused buffers)
// and None is returned. The new field borrows the mesh, which the RunTime owns, so no keep_alive:
// as for create_gh or flux, the runtime outlives its fields by convention.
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

} // namespace

void registerVofOperators(nb::module_& m)
{
    m.def(
        "upwind_flux",
        [](const fvcc::VolumeField<NeoN::scalar>& alpha,
           const SurfaceScalar& phi,
           SurfaceScalar* out)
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
        "Upwind convective flux phi_f * alpha_upwind(f); with out, written into out and None "
        "returned"
    );

    m.def(
        "linear_combination",
        [](double a,
           const fvcc::VolumeField<NeoN::scalar>& x,
           double b,
           const fvcc::VolumeField<NeoN::scalar>& y,
           fvcc::VolumeField<NeoN::scalar>& out) { nf::linearCombination(a, x, b, y, out); },
        "a"_a,
        "x"_a,
        "b"_a,
        "y"_a,
        "out"_a,
        "out = a*x + b*y on internal and boundary values, without a temporary field; out may be "
        "x or y"
    );

    m.def(
        "linear_combination",
        [](double a, const SurfaceScalar& x, double b, const SurfaceScalar& y, SurfaceScalar& out)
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
        "vanleer_flux",
        [](nf::RunTime& rt,
           const fvcc::VolumeField<NeoN::scalar>& alpha,
           const SurfaceScalar& phi,
           SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                phi,
                "alphaPhiVanLeer",
                [&](SurfaceScalar& flux) { nf::vanLeerAlphaFlux(rt, alpha, phi, flux); }
            );
        },
        "runtime"_a,
        "alpha"_a,
        "phi"_a,
        "out"_a.none() = nb::none(),
        "vanLeer-limited convective flux fvc::flux(phi, alpha, 'Gauss vanLeer'); with out, "
        "written into out and None returned"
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
        "add_interface_compression_flux",
        [](nf::RunTime& rt,
           const fvcc::VolumeField<NeoN::scalar>& alpha1,
           const SurfaceScalar& phic,
           const SurfaceScalar& nHatf,
           SurfaceScalar& alphaPhi)
        { nf::addInterfaceCompressionFlux(rt, alpha1, phic, nHatf, alphaPhi); },
        "runtime"_a,
        "alpha1"_a,
        "phic"_a,
        "nhatf"_a,
        "alpha_phi"_a,
        "alpha_phi += fvc::flux(-fvc::flux(-phir, 1 - alpha1, linear), alpha1, linear) with "
        "phir = phic*nhatf and OpenFOAM's linear weights, without intermediate fields; after "
        "vanleer_flux into alpha_phi this is interFoam's alphaPhiUn"
    );

    m.def(
        "interface_nhatf",
        [](nf::RunTime& rt, const fvcc::VolumeField<NeoN::scalar>& alpha1, SurfaceScalar* out
        ) -> nb::object
        {
            if (out != nullptr)
            {
                nf::computeNHatf(rt, alpha1, *out);
                return nb::none();
            }
            return nb::cast(nf::computeNHatf(rt, alpha1), nb::rv_policy::move);
        },
        "runtime"_a,
        "alpha1"_a,
        "out"_a.none() = nb::none(),
        "Interface unit-normal flux nHatf = nHatfv & Sf (interfaceProperties::calculateK); "
        "with out, written into out and None returned"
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
        "corrected; call correct_boundary_conditions_with_flux afterwards."
    );

    m.def(
        "courant_numbers",
        [](const fvcc::VolumeField<NeoN::scalar>& alpha,
           const fvcc::SurfaceField<NeoN::scalar>& phi,
           double deltaT) { return nf::courantNumbers(alpha, phi, deltaT); },
        "alpha"_a,
        "phi"_a,
        "delta_t"_a,
        "(CoNum, alphaCoNum) of advectorVoF's setDeltaT.H: 0.5*max(surfaceSum(|phi|)/V)*delta_t, "
        "the second over the cells with 0.01 < alpha < 0.99 (advectorVoF's strict bounds; "
        "interFoam's nearInterface() includes 0.01 and 0.99)"
    );

    m.def(
        "correct_boundary_conditions_with_flux",
        [](fvcc::VolumeField<NeoN::scalar>& alpha, const fvcc::SurfaceField<NeoN::scalar>& phi)
        { nf::correctBoundaryConditionsWithFlux(alpha, phi); },
        "alpha"_a,
        "phi"_a,
        "Correct alpha's boundary values with phi as the BoundaryContext flux (inletOutlet)"
    );
}

} // namespace NeoFOAM::bindings
