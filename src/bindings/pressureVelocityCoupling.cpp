// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>

// NeoN headers
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtOperator.hpp"

// NeoFOAM headers
#include "NeoFOAM/algorithms/pressureVelocityCoupling.hpp"
#include "NeoFOAM/datastructures/pde.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"
#include "NeoFOAM/solutionControl/pimpleControl.hpp"
#include "NeoFOAM/auxiliary/continuityError.hpp"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace NeoFOAM::bindings
{

void registerPressureVelocityCoupling(nb::module_& m)
{
    // -------------------------------------------------------------------
    // Pressure-velocity coupling helpers (free functions)
    // -------------------------------------------------------------------
    m.def(
        "compute_rau_and_hbya",
        [](const nf::PDE<NeoN::Vec3>& UEqn) { return nf::computeRAUandHByA(UEqn); },
        "UEqn"_a,
        "Compute rAU and HbyA from the assembled momentum equation"
    );

    m.def(
        "constrain_hbya",
        [](const fvcc::VolumeField<NeoN::Vec3>& U,
           const fvcc::VolumeField<NeoN::scalar>& p,
           fvcc::VolumeField<NeoN::Vec3>& hByA) { nf::constrainHbyA(U, p, hByA); },
        "U"_a,
        "p"_a,
        "hByA"_a,
        "Constrain HbyA at boundaries with assigned velocity BCs"
    );

    m.def(
        "compute_ratu",
        [](const nf::PDE<NeoN::Vec3>& UEqn, const fvcc::VolumeField<NeoN::scalar>& rAU)
        { return nf::computeRAtU(UEqn, rAU); },
        "UEqn"_a,
        "rAU"_a,
        "SIMPLEC consistent reciprocal diagonal rAtU = 1/(1/rAU - UEqn.H1())"
    );

    m.def(
        "add_consistent_flux_correction",
        [](fvcc::SurfaceField<NeoN::scalar>& phiHbyA,
           const fvcc::VolumeField<NeoN::scalar>& rAU,
           const fvcc::VolumeField<NeoN::scalar>& rAtU,
           const fvcc::VolumeField<NeoN::scalar>& p,
           const NeoN::Dictionary& fvSchemes)
        { nf::addConsistentFluxCorrection(phiHbyA, rAU, rAtU, p, fvSchemes); },
        "phi_hbya"_a,
        "rAU"_a,
        "rAtU"_a,
        "p"_a,
        "fv_schemes"_a,
        "SIMPLEC flux correction: phiHbyA += interpolate(rAtU - rAU)*snGrad(p)*magSf. The "
        "snGrad scheme comes from the snGradSchemes subdict of fv_schemes (key snGrad(<p>), "
        "else default)"
    );

    m.def(
        "subtract_consistent_hbya",
        [](fvcc::VolumeField<NeoN::Vec3>& hByA,
           const fvcc::VolumeField<NeoN::scalar>& rAU,
           const fvcc::VolumeField<NeoN::scalar>& rAtU,
           const fvcc::VolumeField<NeoN::scalar>& p)
        { nf::subtractConsistentHbyA(hByA, rAU, rAtU, p); },
        "hByA"_a,
        "rAU"_a,
        "rAtU"_a,
        "p"_a,
        "SIMPLEC HbyA correction: hByA -= (rAU - rAtU)*grad(p)"
    );

    m.def(
        "flux",
        [](const fvcc::VolumeField<NeoN::Vec3>& volField) { return nf::flux(volField); },
        "vol_field"_a,
        "Compute face flux from a volume vector field"
    );
    m.def(
        "flux",
        [](const nf::PDE<NeoN::scalar>& eqn) { return nf::flux(eqn); },
        nb::keep_alive<0, 1>(),
        "eqn"_a,
        "fvMatrix::flux(): the face flux of an assembled scalar equation, including the stored "
        "non-orthogonal correction; the pressure corrector writes phi[:] = phiHbyA - flux(pEqn)"
    );

    m.def(
        "constrain_pressure",
        [](fvcc::VolumeField<NeoN::scalar>& pRgh,
           const fvcc::VolumeField<NeoN::Vec3>& U,
           const fvcc::SurfaceField<NeoN::scalar>& phiHbyA,
           const fvcc::SurfaceField<NeoN::scalar>& rAUf)
        { nf::constrainPressure(pRgh, U, phiHbyA, rAUf); },
        "p_rgh"_a,
        "U"_a,
        "phiHbyA"_a,
        "rAUf"_a,
        "OpenFOAM's constrainPressure (rho 1, no MRF): set the refGrad of every "
        "fixedFluxPressure patch to (phiHbyA - (Sf & U))/(magSf*rAUf), so the projection "
        "cancels the wall-normal flux, then correct p_rgh's boundary."
    );

    m.def(
        "cell_value",
        [](const fvcc::VolumeField<NeoN::scalar>& field, NeoN::localIdx cell)
        { return nf::cellValue(field, cell); },
        "field"_a,
        "cell"_a,
        "The value of one cell as getRefCellValue, summed over the ranks (cell -1 on all but its "
        "owner), read on the field's executor without copying the field to the host"
    );

    m.def(
        "update_velocity_buoyant",
        [](const fvcc::VolumeField<NeoN::Vec3>& hByA,
           const fvcc::VolumeField<NeoN::scalar>& rAU,
           const fvcc::SurfaceField<NeoN::scalar>& numeratorFlux,
           const fvcc::SurfaceField<NeoN::scalar>& rAUf,
           fvcc::VolumeField<NeoN::Vec3>& U)
        { nf::updateVelocityBuoyant(hByA, rAU, numeratorFlux, rAUf, U); },
        "hByA"_a,
        "rAU"_a,
        "numerator_flux"_a,
        "rAUf"_a,
        "U"_a,
        "Buoyant velocity corrector U = HbyA + rAU*reconstruct(numerator_flux/rAUf), with "
        "numerator_flux = phig - p_rghEqn.flux(); sets the internal cells only."
    );

    m.def(
        "update_face_velocity",
        [](const fvcc::SurfaceField<NeoN::scalar>& phiHbyA,
           const nf::PDE<NeoN::scalar>& pEqn,
           fvcc::SurfaceField<NeoN::scalar>& phi) { nf::updateFaceVelocity(phiHbyA, pEqn, phi); },
        "phi_hbya"_a,
        "pEqn"_a,
        "phi"_a,
        "Update face velocity (phi) after pressure correction"
    );

    m.def(
        "update_velocity",
        [](const fvcc::VolumeField<NeoN::Vec3>& hByA,
           const fvcc::VolumeField<NeoN::scalar>& rAU,
           const fvcc::VolumeField<NeoN::scalar>& p,
           fvcc::VolumeField<NeoN::Vec3>& U,
           nf::RunTime& rt) { nf::updateVelocity(hByA, rAU, p, U, rt); },
        "hByA"_a,
        "rAU"_a,
        "p"_a,
        "U"_a,
        "runtime"_a,
        "Update cell velocity: U = HbyA - rAU * grad(p), using the configured gradScheme"
    );
    m.def(
        "update_velocity",
        [](const fvcc::VolumeField<NeoN::Vec3>& hByA,
           const fvcc::VolumeField<NeoN::scalar>& rAU,
           const fvcc::VolumeField<NeoN::scalar>& p,
           fvcc::VolumeField<NeoN::Vec3>& U,
           const NeoN::Dictionary& schemes)
        {
            const auto gradP =
                nf::makeGradOperator(p.exec(), p.mesh(), schemes, "grad(" + p.name + ")");
            nf::updateVelocity(hByA, rAU, p, U, *gradP);
        },
        "hByA"_a,
        "rAU"_a,
        "p"_a,
        "U"_a,
        "schemes"_a,
        "Update cell velocity: U = HbyA - rAU * grad(p), with the gradSchemes grad(<p>) scheme"
    );

    m.def(
        "ddt_flux_corr",
        [](const fvcc::VolumeField<NeoN::Vec3>& U,
           const fvcc::SurfaceField<NeoN::scalar>& phi,
           double dt,
           fvcc::DdtScheme scheme)
        { return fvcc::ddtFluxCorr(U, phi, static_cast<NeoN::scalar>(dt), scheme); },
        "U"_a,
        "phi"_a,
        "dt"_a,
        "scheme"_a,
        "Compute ddt flux correction for PISO loop (BDF1/BDF2)"
    );

    // -------------------------------------------------------------------
    // Outer PIMPLE loop control (NeoFOAM-native, residual-driven).
    // residuals is a {field: (initResNorm, finalResNorm)} dict fed each pass.
    // -------------------------------------------------------------------
    nb::class_<nf::PimpleControl>(m, "PimpleControl")
        .def(
            "__init__",
            [](nf::PimpleControl* self, const NeoN::Dictionary& fvSolution)
            { new (self) nf::PimpleControl(fvSolution); },
            "fv_solution"_a,
            "Construct from the fvSolution dict (reads the PIMPLE subdict)"
        )
        .def(
            "loop",
            &nf::PimpleControl::loop,
            "residuals"_a,
            "Advance the outer corrector; returns True while another pass should run"
        )
        .def("final_iter", &nf::PimpleControl::finalIter, "True on the last outer pass")
        .def("first_iter", &nf::PimpleControl::firstIter, "True on the first outer pass")
        .def("n_outer_correctors", &nf::PimpleControl::nOuterCorrectors);

    // -------------------------------------------------------------------
    // Continuity-error report (sum local, global) — matches continuityErrs.H.
    // -------------------------------------------------------------------
    m.def(
        "compute_continuity_error",
        [](const fvcc::SurfaceField<NeoN::scalar>& phi, const nf::RunTime& rt)
        {
            const auto errs = nf::computeContinuityError(phi, rt);
            return std::make_pair(errs.sumLocal, errs.global);
        },
        "phi"_a,
        "runtime"_a,
        "Return (sum_local, global) time-step continuity errors from the face flux"
    );
}

} // namespace NeoFOAM::bindings
