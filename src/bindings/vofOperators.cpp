// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>

#include "NeoN/finiteVolume/cellCentred/boundary.hpp"

#include "NeoFOAM/algorithms/vof/buoyancy.hpp"
#include "NeoFOAM/algorithms/vof/courant.hpp"
#include "NeoFOAM/algorithms/vof/fluxes.hpp"
#include "NeoFOAM/algorithms/vof/interface.hpp"
#include "NeoFOAM/algorithms/vof/mules.hpp"
#include "NeoFOAM/algorithms/vof/twoPhaseMixture.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"
#include "bindings.hpp"

#include "cutCellIso.H"
#include "cutFaceIso.H"
#include "fvMesh.H"
#include "volFields.H"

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
using VolumeVector = fvcc::VolumeField<NeoN::Vec3>;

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

using HostScalars = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using NumpyScalars = nb::ndarray<nb::numpy, double, nb::c_contig>;

NumpyScalars ownedArray(const Foam::UList<Foam::scalar>& values)
{
    auto* buffer = new double[values.size()];
    std::copy(values.begin(), values.end(), buffer);
    nb::capsule owner(buffer, [](void* data) noexcept { delete[] static_cast<double*>(data); });
    const size_t shape[1] = {static_cast<size_t>(values.size())};
    return NumpyScalars(buffer, 1, shape, owner);
}

// Sets IOstream::defaultPrecision for its lifetime, so a throwing write() restores it too.
class PrecisionGuard
{
public:

    explicit PrecisionGuard(unsigned precision)
        : previous_(Foam::IOstream::defaultPrecision(precision))
    {}

    ~PrecisionGuard() { Foam::IOstream::defaultPrecision(previous_); }

    PrecisionGuard(const PrecisionGuard&) = delete;
    PrecisionGuard& operator=(const PrecisionGuard&) = delete;

private:

    unsigned previous_;
};

void requireSize(const HostScalars& values, Foam::label expected, const std::string& what)
{
    if (values.size() != static_cast<size_t>(expected))
    {
        throw nb::value_error((what + ": expected " + std::to_string(expected) + " values, got "
                               + std::to_string(values.size()))
                                  .c_str());
    }
}

// The cell and boundary loops of setAlpha in OpenFOAM's setAlphaField.C.
nb::tuple isoVolumeFractions(const Foam::fvMesh& mesh, HostScalars pointValues, double isoValue)
{
    requireSize(pointValues, mesh.nPoints(), "iso_volume_fractions: point_values");
    Foam::scalarField f(mesh.nPoints());
    std::copy_n(pointValues.data(), mesh.nPoints(), f.begin());
    Foam::cutCellIso cutCell(mesh, f);
    Foam::cutFaceIso cutFace(mesh, f);

    Foam::scalarField cells(mesh.nCells());
    forAll(cells, celli)
    {
        cutCell.calcSubCell(celli, isoValue);
        cells[celli] = Foam::clamp(cutCell.VolumeOfFluid(), Foam::zero_one {});
    }

    nb::dict patches;
    forAll(mesh.boundary(), patchi)
    {
        const Foam::fvPatch& patch = mesh.boundary()[patchi];
        const Foam::scalarField& magSf = mesh.magSf().boundaryField()[patchi];
        Foam::scalarField wetted(patch.size());
        forAll(wetted, patchFacei)
        {
            cutFace.calcSubFace(patch.start() + patchFacei, isoValue);
            wetted[patchFacei] = Foam::mag(cutFace.subFaceArea()) / magSf[patchFacei];
        }
        patches[patch.name().c_str()] = ownedArray(wetted);
    }
    return nb::make_tuple(ownedArray(cells), patches);
}

// Assigns the patch values directly, as setAlpha does: evaluating the boundary conditions would
// replace the wetted area fractions. Written with setAlphaField's 18 digits.
void writeVolumeFractions(Foam::volScalarField& field, HostScalars cells, const nb::dict& patches)
{
    requireSize(cells, field.size(), "write_volume_fractions: cells");
    std::copy_n(cells.data(), field.size(), field.primitiveFieldRef().begin());
    for (const auto& [name, values] : patches)
    {
        const auto patchName = nb::cast<std::string>(name);
        const Foam::label patchi = field.mesh().boundary().findPatchID(patchName);
        if (patchi < 0)
        {
            throw nb::value_error(("write_volume_fractions: no patch " + patchName).c_str());
        }
        const auto patchValues = nb::cast<HostScalars>(values);
        Foam::scalarField& target = field.boundaryFieldRef()[patchi];
        requireSize(patchValues, target.size(), "write_volume_fractions: patch " + patchName);
        std::copy_n(patchValues.data(), target.size(), target.begin());
    }
    const PrecisionGuard precision(18);
    field.write();
}

void registerIsoVolumeFractions(nb::module_& m)
{
    m.def(
        "iso_volume_fractions",
        &isoVolumeFractions,
        "mesh"_a,
        "point_values"_a,
        "iso_value"_a = 0.0,
        "(cell volume fractions, {patch: wetted area fractions}) of the region where "
        "point_values > iso_value, from OpenFOAM's cutCellIso and cutFaceIso"
    );
    m.def(
        "write_volume_fractions",
        &writeVolumeFractions,
        "field"_a,
        "cells"_a,
        "patches"_a,
        "Assign cell and patch values to a volScalarField and write it"
    );
}

// The two-phase mixture properties and field products of interFoam's createFields.H /
// UEqn.H / pEqn.H.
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
        [](const VolumeScalar& alpha1, double rho1, double rho2, VolumeScalar& rho)
        { nf::updateMixtureDensity(alpha1, rho1, rho2, rho); },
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

    m.def(
        "multiply",
        [](const VolumeScalar& x, const VolumeScalar& y, VolumeScalar& out)
        { nf::multiply(x, y, out); },
        "x"_a,
        "y"_a,
        "out"_a,
        "out = x*y on internal and boundary values, without a temporary field; out may be x or y"
    );

    m.def(
        "multiply",
        [](const SurfaceScalar& x, const SurfaceScalar& y, SurfaceScalar& out)
        { nf::multiply(x, y, out); },
        "x"_a,
        "y"_a,
        "out"_a,
        "out = x*y on internal and boundary values, without a temporary field; out may be x or y"
    );

    m.def(
        "linear_interpolate",
        [](nf::RunTime& rt, const VolumeScalar& field, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                field,
                field.name + "f",
                [&](SurfaceScalar& faces) { nf::linearInterpolate(rt, field, faces); }
            );
        },
        "runtime"_a,
        "field"_a,
        "out"_a.none() = nb::none(),
        "fvc::interpolate(field) under linear with OpenFOAM's weights, boundary = patch values; "
        "with out, written into out and None returned"
    );
}

// interFoam's interface curvature, face forces and buoyant pressure-velocity terms.
void registerForces(nb::module_& m)
{
    m.def(
        "interface_curvature",
        [](const SurfaceScalar& nHatf, VolumeScalar& out) { nf::interfaceCurvature(nHatf, out); },
        "nhatf"_a,
        "out"_a,
        "Interface curvature K = -fvc::div(nhatf) (interfaceProperties::calculateK) into out; "
        "boundary values = owner-cell values. Use it on interface_nhatf's result; sigma*K feeds "
        "surface_tension_face_force. Example: interface_curvature(interface_nhatf(rt, alpha1), K)"
    );

    m.def(
        "gravity_face_force",
        [](nf::RunTime& rt, const SurfaceScalar& ghf, const VolumeScalar& rho, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                ghf,
                "gravityFaceForce",
                [&](SurfaceScalar& force) { nf::gravityFaceForce(rt, ghf, rho, force); }
            );
        },
        "runtime"_a,
        "ghf"_a,
        "rho"_a,
        "out"_a.none() = nb::none(),
        "-ghf*snGrad(rho), the gravity face force of interFoam's UEqn.H/pEqn.H; with out (not "
        "ghf), written into out and None returned. Use it (plus surface_tension_face_force with "
        "surface tension) as the face force of buoyancy_flux and buoyant_momentum_flux. "
        "Example: force = gravity_face_force(rt, ghf, rho)"
    );

    m.def(
        "surface_tension_face_force",
        [](nf::RunTime& rt,
           const VolumeScalar& sigmaK,
           const VolumeScalar& alpha1,
           SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                alpha1,
                "surfaceTensionForce",
                [&](SurfaceScalar& force)
                { nf::surfaceTensionFaceForce(rt, sigmaK, alpha1, force); }
            );
        },
        "runtime"_a,
        "sigma_k"_a,
        "alpha1"_a,
        "out"_a.none() = nb::none(),
        "interpolate(sigma_k)*snGrad(alpha1), interfaceProperties::surfaceTensionForce (sigma_k's "
        "interpolation scheme must be linear); with out, written into out and None returned. "
        "Use it for the surface tension part of the face force, sigma_k = sigma*K from "
        "interface_curvature. Example: force = surface_tension_face_force(rt, sigma_k, alpha1)"
    );

    m.def(
        "buoyancy_flux",
        [](const SurfaceScalar& force, const SurfaceScalar& rAUf, SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                force,
                "phig",
                [&](SurfaceScalar& phig) { nf::buoyancyFlux(force, rAUf, phig); }
            );
        },
        "force"_a,
        "rAUf"_a,
        "out"_a.none() = nb::none(),
        "phig = force*rAUf*magSf (pEqn.H); with out, written into out and None returned. Use it "
        "once per pressure corrector: phig enters phiHbyA, constrain_pressure and "
        "update_velocity_buoyant_split. Example: buoyancy_flux(force, rAUf, out=phig); "
        "linear_combination(1.0, phi_hbya, 1.0, phig, phi_hbya)"
    );

    m.def(
        "buoyant_momentum_flux",
        [](nf::RunTime& rt,
           const SurfaceScalar& force,
           const VolumeScalar& p_rgh,
           SurfaceScalar* out)
        {
            return intoOrNew(
                out,
                force,
                "momentumFlux",
                [&](SurfaceScalar& flux) { nf::buoyantMomentumFlux(rt, force, p_rgh, flux); }
            );
        },
        "runtime"_a,
        "force"_a,
        "p_rgh"_a,
        "out"_a.none() = nb::none(),
        "(force - snGrad(p_rgh))*magSf, whose reconstruct is UEqn.H's momentum source; with out "
        "(not force), written into out and None returned. Use it for the momentum predictor's "
        "right-hand side. Example: reconstruct(buoyant_momentum_flux(rt, force, p_rgh), source)"
    );

    m.def(
        "reconstruct",
        [](const SurfaceScalar& ssf, VolumeVector& out) { nf::reconstruct(ssf, out); },
        "ssf"_a,
        "out"_a,
        "fvc::reconstruct(ssf) into out as OpenFOAM evaluates it (face order, Tensor::safeInv); "
        "boundary values = owner-cell values. Use it to match interFoam's rounding on a mesh "
        "without processor patches. Example: reconstruct(phi, U)"
    );

    m.def(
        "update_velocity_buoyant_split",
        &nf::updateVelocityBuoyantSplit,
        "hByA"_a,
        "rAU"_a,
        "numerator_flux"_a,
        "rAUf"_a,
        "U"_a,
        "U = HbyA + rAU*reconstruct(numerator_flux/rAUf) (pEqn.H) with OpenFOAM's reconstruct, "
        "internal values; numerator_flux = phig - p_rghEqn.flux(). Use it to match interFoam's "
        "rounding without processor patches; update_velocity_buoyant takes the same operands "
        "and reconstructs with NeoN's operator (processor patches too). Call "
        "U.correct_boundary_conditions() afterwards. Example: linear_combination(1.0, phig, "
        "-1.0, p_flux, numerator); update_velocity_buoyant_split(hbya, rAU, numerator, rAUf, U)"
    );

    m.def(
        "update_static_pressure",
        [](const VolumeScalar& p_rgh,
           const VolumeScalar& rho,
           const VolumeScalar& gh,
           VolumeScalar& p) { nf::updateStaticPressure(p_rgh, rho, gh, p); },
        "p_rgh"_a,
        "rho"_a,
        "gh"_a,
        "p"_a,
        "p = p_rgh + rho*gh on internal and boundary values (pEqn.H, without reference "
        "levelling). Use it after the last pressure corrector; on a closed domain level p and "
        "p_rgh afterwards. Example: update_static_pressure(p_rgh, rho, gh, p)"
    );

    // No keep_alive on the runtime: it borrows the runtime's NeoN mesh, and by convention the
    // runtime outlives every field and object built on it.
    nb::class_<nf::FrameGravity>(
        m,
        "FrameGravity",
        "gh/ghf for g - a(t), a(t) the Function1 'acceleration' of constant/frameAcceleration"
    )
        .def(nb::init<nf::RunTime&>(), "runtime"_a)
        .def_prop_ro(
            "time_varying",
            &nf::FrameGravity::timeVarying,
            "Whether constant/frameAcceleration exists"
        )
        .def(
            "update",
            &nf::FrameGravity::update,
            "t"_a,
            "gh"_a,
            "ghf"_a,
            "gh = (g_eff(t) & C) - ghRef and ghf likewise on the faces, in place, with "
            "g_eff = g - a(t); a no-op without constant/frameAcceleration"
        );
}

} // namespace

void registerVofOperators(nb::module_& m)
{
    registerIsoVolumeFractions(m);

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

    registerTwoPhaseMixture(m);
    registerForces(m);
}

} // namespace NeoFOAM::bindings
