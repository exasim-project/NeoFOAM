// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <stdexcept>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h> // copy_from_host (host array -> field)
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

// NeoN headers
#include "NeoN/core/database/fieldCollection.hpp"
#include "NeoN/core/executor/serialExecutor.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surface/processor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surfaceBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/processor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/processor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surface/processor.hpp"

// NeoFOAM headers
#include "NeoFOAM/datastructures/runTime.hpp"
#include "NeoFOAM/auxiliary/readers.hpp"
#include "NeoFOAM/fvcc/boundary/volume/epsilonWallFunction.hpp"
#include "NeoFOAM/fvcc/boundary/volume/kqRWallFunction.hpp"
#include "NeoFOAM/fvcc/boundary/volume/nutkWallFunction.hpp"
#include "NeoFOAM/fvcc/boundary/volume/omegaWallFunction.hpp"
#include "NeoFOAM/fvcc/boundary/volume/nutWallFunction.hpp"

// OpenFOAM headers
#include "fvCFD.H"

#include "bindings.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

// Force CRTP self-registration of the turbulence wall-function volume BCs into
// libNeoN's VolumeBoundaryFactory<scalar> runtime-selection table, without
// modifying the NeoN submodule. Each header defines a self-registering
// Register<>::REGISTERED static (its initialiser calls addSubType()); taking its
// address ODR-uses it in this TU, which is compiled into neofoam_bindings and
// links libNeoN, so the initialiser runs at module load and inserts the creator
// keyed by name() (e.g. "epsilonWallFunction") into the shared singleton table.
namespace
{
namespace vb = NeoN::finiteVolume::cellCentred::volumeBoundary;
using ScalarVolBCFactory = NeoN::finiteVolume::cellCentred::VolumeBoundaryFactory<NeoN::scalar>;

[[maybe_unused]] const bool* const registerWallFunctionBCs[] = {
    &ScalarVolBCFactory::Register<vb::EpsilonWallFunction>::REGISTERED,
    &ScalarVolBCFactory::Register<vb::KqRWallFunction>::REGISTERED,
    &ScalarVolBCFactory::Register<vb::NutkWallFunction>::REGISTERED,
    &ScalarVolBCFactory::Register<vb::OmegaWallFunction>::REGISTERED,
    &ScalarVolBCFactory::Register<vb::NutUSpaldingWallFunction>::REGISTERED,
};

// Same workaround for NeoN's own processor (halo-exchange) BCs: their libNeoN
// instantiation registers them only in libNeoN's table copy, so a decomposed
// case read through this TU aborts with "Could not find constructor for
// processor" without these.
namespace sb = NeoN::finiteVolume::cellCentred::surfaceBoundary;
using VectorVolBCFactory = NeoN::finiteVolume::cellCentred::VolumeBoundaryFactory<NeoN::Vec3>;
using ScalarSurfBCFactory = NeoN::finiteVolume::cellCentred::SurfaceBoundaryFactory<NeoN::scalar>;

[[maybe_unused]] const bool* const registerProcessorBCs[] = {
    &ScalarVolBCFactory::Register<vb::Processor<NeoN::scalar>>::REGISTERED,
    &VectorVolBCFactory::Register<vb::Processor<NeoN::Vec3>>::REGISTERED,
    &ScalarSurfBCFactory::Register<sb::Processor<NeoN::scalar>>::REGISTERED,
};
// A boundaryField entry with every number as a scalar: OpenFOAM writes `p uniform 0` with a
// label token, which Python would otherwise have to tell apart from `p uniform 0.5`.
NeoN::Dictionary patchDict(const Foam::dictionary& dict)
{
    auto converted = nf::convert(dict);
    for (const Foam::entry& entry : dict)
    {
        if (!entry.isStream()) continue;
        NeoN::TokenList tokens {};
        for (const auto& token : entry.stream())
        {
            if (token.isNumber())
            {
                tokens.insert(static_cast<NeoN::scalar>(token.number()));
            }
            else if (token.isWord())
            {
                tokens.insert(std::string(token.wordToken()));
            }
        }
        if (tokens.size() > 1) converted.insert(entry.keyword(), tokens);
    }
    return converted;
}

} // namespace

namespace NeoFOAM::bindings
{

void registerFieldFactories(nb::module_& m)
{
    // -------------------------------------------------------------------
    // Field factories — read OF fields, return NeoN fields registered in db
    // -------------------------------------------------------------------
    m.def(
        "read_scalar_volume_field",
        [](nf::RunTime& rt, const std::string& name) -> fvcc::VolumeField<NeoN::scalar>&
        {
            Foam::volScalarField ofField(
                Foam::IOobject(
                    name,
                    rt.mesh.time().timeName(),
                    rt.mesh,
                    Foam::IOobject::MUST_READ,
                    Foam::IOobject::NO_WRITE,
                    Foam::IOobject::NO_REGISTER
                ),
                rt.mesh
            );
            fvcc::VectorCollection& vc =
                fvcc::VectorCollection::instance(rt.db, "VectorCollection");
            return vc.registerVector<fvcc::VolumeField<NeoN::scalar>>(
                nf::CreateFromFoamField<Foam::volScalarField> {
                    .exec = rt.exec,
                    .nfMesh = rt.nfMesh,
                    .foamField = ofField,
                    .name = name
                }
            );
        },
        "runtime"_a,
        "name"_a,
        nb::rv_policy::reference,
        "Read an OpenFOAM scalar field and register it as a NeoN VolumeField"
    );

    m.def(
        "read_vector_volume_field",
        [](nf::RunTime& rt, const std::string& name) -> fvcc::VolumeField<NeoN::Vec3>&
        {
            Foam::volVectorField ofField(
                Foam::IOobject(
                    name,
                    rt.mesh.time().timeName(),
                    rt.mesh,
                    Foam::IOobject::MUST_READ,
                    Foam::IOobject::NO_WRITE,
                    Foam::IOobject::NO_REGISTER
                ),
                rt.mesh
            );
            fvcc::VectorCollection& vc =
                fvcc::VectorCollection::instance(rt.db, "VectorCollection");
            return vc.registerVector<fvcc::VolumeField<NeoN::Vec3>>(
                nf::CreateFromFoamField<Foam::volVectorField> {
                    .exec = rt.exec,
                    .nfMesh = rt.nfMesh,
                    .foamField = ofField,
                    .name = name
                }
            );
        },
        "runtime"_a,
        "name"_a,
        nb::rv_policy::reference,
        "Read an OpenFOAM vector field and register it as a NeoN VolumeField"
    );

    m.def(
        "create_phi",
        [](nf::RunTime& rt, const std::string& uFieldName) -> fvcc::SurfaceField<NeoN::scalar>&
        {
            Foam::volVectorField ofU(
                Foam::IOobject(
                    uFieldName,
                    rt.mesh.time().timeName(),
                    rt.mesh,
                    Foam::IOobject::MUST_READ,
                    Foam::IOobject::NO_WRITE,
                    Foam::IOobject::NO_REGISTER
                ),
                rt.mesh
            );
            Foam::surfaceScalarField ofPhi(
                Foam::IOobject(
                    "phi",
                    rt.mesh.time().timeName(),
                    rt.mesh,
                    Foam::IOobject::READ_IF_PRESENT,
                    Foam::IOobject::NO_WRITE,
                    Foam::IOobject::NO_REGISTER
                ),
                Foam::fvc::flux(ofU)
            );
            fvcc::VectorCollection& vc =
                fvcc::VectorCollection::instance(rt.db, "VectorCollection");
            return vc.registerVector<fvcc::SurfaceField<NeoN::scalar>>(
                nf::CreateFromFoamField<Foam::surfaceScalarField> {
                    .exec = rt.exec,
                    .nfMesh = rt.nfMesh,
                    .foamField = ofPhi,
                    .name = std::string("phi")
                }
            );
        },
        "runtime"_a,
        "u_field_name"_a = std::string("U"),
        nb::rv_policy::reference,
        "Create phi (face flux) SurfaceField registered in VectorCollection"
    );

    m.def(
        "create_uniform_surface_field",
        [](nf::RunTime& rt, const std::string& name, double value)
        {
            auto bcs = fvcc::createCalculatedBCs<fvcc::SurfaceBoundary<NeoN::scalar>>(rt.nfMesh);
            fvcc::SurfaceField<NeoN::scalar> field(rt.exec, name, rt.nfMesh, bcs);
            NeoN::fill(field.internalVector(), value);
            NeoN::fill(field.boundaryData().value(), value);
            return field;
        },
        "runtime"_a,
        "name"_a,
        "value"_a,
        "Create a uniform scalar surface field (e.g. viscosity)"
    );

    m.def(
        "set_ref_cell",
        [](nf::RunTime& rt,
           const std::string& fieldName,
           const std::string& pisoDict,
           const std::string& solvedFieldName) -> std::tuple<int, double, bool>
        {
            // Read the OF fields temporarily just to check needReference
            auto readField = [&rt](const std::string& name)
            {
                return Foam::volScalarField(
                    Foam::IOobject(
                        name,
                        rt.mesh.time().timeName(),
                        rt.mesh,
                        Foam::IOobject::MUST_READ,
                        Foam::IOobject::NO_WRITE,
                        Foam::IOobject::NO_REGISTER
                    ),
                    rt.mesh
                );
            };
            const Foam::volScalarField ofField(readField(fieldName));
            // A Boussinesq solver references p (pRefCell/pRefValue) but solves for p_rgh,
            // whose boundary conditions decide whether a reference is needed.
            const Foam::volScalarField solvedField(
                readField(solvedFieldName.empty() ? fieldName : solvedFieldName)
            );
            Foam::label refCell = 0;
            Foam::scalar refValue = 0.0;
            Foam::setRefCell(
                ofField,
                solvedField,
                rt.mesh.solutionDict().subDict(pisoDict),
                refCell,
                refValue
            );
            bool needs = solvedField.needReference() && refCell >= 0;
            return {static_cast<int>(refCell), refValue, needs};
        },
        "runtime"_a,
        "field_name"_a = std::string("p"),
        "piso_dict"_a = std::string("PISO"),
        "solved_field_name"_a = std::string(),
        "Get (refCell, refValue, needsReference) from fvSolution: the <field_name>RefCell/"
        "RefValue entries, needed when solved_field_name (default field_name) needs a reference"
    );

    m.def(
        "read_patch_dicts",
        [](nf::RunTime& rt, const std::string& fieldName) -> std::vector<NeoN::Dictionary>
        {
            // Reading the field lets OpenFOAM pick each patch's boundaryField entry (its name,
            // then its groups, then a regex key) in the time directory of the runtime's mesh.
            const Foam::volScalarField ofField(
                Foam::IOobject(
                    fieldName,
                    rt.mesh.time().timeName(),
                    rt.mesh,
                    Foam::IOobject::MUST_READ,
                    Foam::IOobject::NO_WRITE,
                    Foam::IOobject::NO_REGISTER
                ),
                rt.mesh
            );
            Foam::OStringStream os;
            ofField.boundaryField().writeEntries(os);
            Foam::IStringStream is(os.str());
            const Foam::dictionary entries(is);
            std::vector<NeoN::Dictionary> dicts;
            for (const auto& patch : nf::computePatchNames(rt.mesh))
            {
                dicts.push_back(patchDict(entries.subDict(patch)));
            }
            return dicts;
        },
        "runtime"_a,
        "field_name"_a,
        "The boundaryField entry OpenFOAM applies to each patch of the scalar field <field_name> "
        "at the runtime's current time (the start time while the solver initialises), in the "
        "NeoN patch order; the numbers of a multi-token entry (`p uniform 0`) are floats"
    );

    // -------------------------------------------------------------------
    // Uniform volume scalar field (nu, nut=0) for the explicit viscous stress.
    // Mirrors create_uniform_surface_field but on a VolumeField.
    // -------------------------------------------------------------------
    m.def(
        "create_uniform_volume_field",
        [](nf::RunTime& rt, const std::string& name, double value)
        {
            auto bcs = fvcc::createCalculatedBCs<fvcc::VolumeBoundary<NeoN::scalar>>(rt.nfMesh);
            fvcc::VolumeField<NeoN::scalar> field(rt.exec, name, rt.nfMesh, bcs);
            NeoN::fill(field.internalVector(), value);
            NeoN::fill(field.boundaryData().value(), value);
            return field;
        },
        "runtime"_a,
        "name"_a,
        "value"_a,
        "Create a uniform scalar volume field (e.g. nu or nut=0)"
    );

    // Overwrite a scalar field's internal values from a host array (the closure's
    // nonlinear scalar maths — chi, fv1, fw, ... — is authored in plain NumPy).
    m.def(
        "copy_from_host",
        [](fvcc::VolumeField<NeoN::scalar>& field,
           nb::ndarray<const NeoN::scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu> values)
        {
            const auto n = field.internalVector().size();
            if (static_cast<std::size_t>(values.shape(0)) != static_cast<std::size_t>(n))
            {
                throw std::runtime_error("copy_from_host: array size != field size");
            }
            field.internalVector() =
                NeoN::Vector<NeoN::scalar>(field.exec(), values.data(), n, NeoN::SerialExecutor());
            field.correctBoundaryConditions();
        },
        "field"_a,
        "values"_a,
        "Overwrite a scalar field's internal values from a host array; corrects BCs"
    );

    // NeoN's set_patch_fixed_values also sets refValue and valueFraction; a Neumann side
    // whose flux enters as a source only refreshes the face values it reports, in one
    // kernel instead of one fill per face.
    m.def(
        "set_patch_values",
        [](fvcc::VolumeField<NeoN::scalar>& field,
           NeoN::localIdx patchID,
           nb::ndarray<const NeoN::scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu> values)
        {
            const auto& offset = field.mesh().boundaryMesh().offset();
            if (patchID < 0 || static_cast<std::size_t>(patchID) + 1 >= offset.size())
            {
                throw std::invalid_argument("set_patch_values: patch id out of range");
            }
            const auto start = offset[static_cast<std::size_t>(patchID)];
            const auto n = offset[static_cast<std::size_t>(patchID) + 1] - start;
            if (static_cast<NeoN::localIdx>(values.shape(0)) != n)
            {
                throw std::invalid_argument(
                    "set_patch_values: " + std::to_string(values.shape(0)) + " values but patch "
                    + std::to_string(patchID) + " has " + std::to_string(n) + " faces"
                );
            }
            const auto exec = field.exec();
            NeoN::Vector<NeoN::scalar> deviceValues(exec, values.data(), n, NeoN::SerialExecutor());
            auto [value, patchValues] = NeoN::views(field.boundaryData().value(), deviceValues);
            NeoN::parallelFor(
                exec,
                {start, start + n},
                NEON_LAMBDA(const NeoN::localIdx i) { value[i] = patchValues[i - start]; },
                "setPatchValues"
            );
        },
        "field"_a,
        "patch_id"_a,
        "values"_a,
        "Overwrite one patch's face values, per face; refValue, refGrad and valueFraction stay."
    );

    // NeoN binds per-face Dirichlet values (set_patch_fixed_values) but no mixed ones; a
    // Robin coupling (OpenFOAM's turbulentTemperatureCoupledBaffleMixed) needs the
    // valueFraction per face, which the laplacian treats implicitly.
    m.def(
        "set_patch_mixed_values",
        [](fvcc::VolumeField<NeoN::scalar>& field,
           NeoN::localIdx patchID,
           nb::ndarray<const NeoN::scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu> refValues,
           nb::ndarray<const NeoN::scalar, nb::ndim<1>, nb::c_contig, nb::device::cpu> fractions)
        {
            const auto& boundaryMesh = field.mesh().boundaryMesh();
            const auto& offset = boundaryMesh.offset();
            if (patchID < 0 || static_cast<std::size_t>(patchID) + 1 >= offset.size())
            {
                throw std::invalid_argument("set_patch_mixed_values: patch id out of range");
            }
            const auto start = offset[static_cast<std::size_t>(patchID)];
            const auto end = offset[static_cast<std::size_t>(patchID) + 1];
            const auto n = end - start;
            if (static_cast<NeoN::localIdx>(refValues.shape(0)) != n
                || static_cast<NeoN::localIdx>(fractions.shape(0)) != n)
            {
                throw std::invalid_argument(
                    "set_patch_mixed_values: " + std::to_string(refValues.shape(0)) + " and "
                    + std::to_string(fractions.shape(0)) + " values but patch "
                    + std::to_string(patchID) + " has " + std::to_string(n) + " faces"
                );
            }
            const auto exec = field.exec();
            NeoN::Vector<NeoN::scalar> deviceRef(exec, refValues.data(), n, NeoN::SerialExecutor());
            NeoN::Vector<NeoN::scalar>
                deviceFraction(exec, fractions.data(), n, NeoN::SerialExecutor());
            auto& bd = field.boundaryData();
            auto [refGrad, value, valueFraction, refValue, cells, owners, patchRef, patchFraction] =
                NeoN::views(
                    bd.refGrad(),
                    bd.value(),
                    bd.valueFraction(),
                    bd.refValue(),
                    field.internalVector(),
                    boundaryMesh.faceOwners(),
                    deviceRef,
                    deviceFraction
                );
            NeoN::parallelFor(
                exec,
                {start, end},
                NEON_LAMBDA(const NeoN::localIdx i) {
                    const auto f = patchFraction[i - start];
                    refValue[i] = patchRef[i - start];
                    valueFraction[i] = f;
                    refGrad[i] = 0.0;
                    value[i] = f * patchRef[i - start] + (1.0 - f) * cells[owners[i]];
                },
                "setPatchMixedValues"
            );
        },
        "field"_a,
        "patch_id"_a,
        "ref_values"_a,
        "value_fractions"_a,
        "Impose a mixed condition with zero refGrad on one patch, per face: refValue, "
        "valueFraction, and the face value f refValue + (1 - f) T_cell from the current cells. "
        "Call it again after a solve to refresh the face values. Declare the patch 'calculated'."
    );

    // NeoN binds `boundary_data_value` on its scalar VolumeField only, so the boundary
    // values a vector field's boundary conditions produced — what the patch-type
    // translation in readers.hpp is observed through — are unreachable from Python.
    m.def(
        "vector_boundary_values",
        [](fvcc::VolumeField<NeoN::Vec3>& field) -> NeoN::Vector<NeoN::Vec3>&
        { return field.boundaryData().value(); },
        "field"_a,
        nb::rv_policy::reference,
        nb::keep_alive<0, 1>(), // the returned view borrows from the field
        "Boundary values of a NeoN vector VolumeField, flat in patch order"
    );
}

} // namespace NeoFOAM::bindings
