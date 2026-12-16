// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// Bindings for the cross-backend operator parity tests (test/operators/):
//   - evaluate_explicit: zero the result vector, resolve the operator's
//     discretisation scheme (from the mapped fvSchemes Dictionary or a raw
//     TokenList), and run its explicitOperation — the Python equivalent of
//     what test/operators.cpp does with read() + explicitOperation().
//   - exp_div: dsl::exp::div(flux, VolumeField<Vec3>) — the _neon module
//     only binds the scalar explicit div overloads.
//   - evaluate / residual: the same for a sum of explicit operators and for an
//     assembled linear system, returned as a new vector.
//   - evaluate_implicit: assemble the operator into a fresh linear system and
//     return the matrix-vector residual A·x − b, the volume-integrated
//     equivalent of the explicit operation (cf. applyOperator/operator& in
//     include/NeoFOAM/datastructures/pde.hpp).
//   - GradScheme: the gradient operator the case's gradSchemes selects for one
//     field (e.g. "grad(U) cellLimited Gauss linear 1"), as a reusable handle
//     over the explicit tensor gradient the viscous stress consumes.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <string>

// NeoN headers
#include "NeoN/core/dictionary.hpp"
#include "NeoN/core/input.hpp"
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/core/primitives/tensor.hpp"
#include "NeoN/core/vector/vectorFreeFunctions.hpp"
#include "NeoN/fields/ownedVector.hpp"
#include "NeoN/mesh/unstructured/ghostFaceAddressing.hpp"
#include "NeoN/core/primitives/vec3.hpp"
#include "NeoN/core/tokenList.hpp"
#include "NeoN/core/vector/vector.hpp"
#include "NeoN/dsl/coeff.hpp"
#include "NeoN/dsl/explicit.hpp"
#include "NeoN/dsl/expression.hpp"
#include "NeoN/dsl/implicit.hpp"
#include "NeoN/dsl/spatialOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/surface/processor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volume/processor.hpp"
#include "NeoN/finiteVolume/cellCentred/boundary/volumeBoundaryFactory.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/boundedDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/cellLimitedGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtFluxCorr.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/ddtOperator.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gradOperator.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/utilities.hpp"
#include "NeoN/dsl/explicit.hpp"
#include "NeoN/linearAlgebra/linearSystem.hpp"
#include "NeoN/linearAlgebra/utilities.hpp"

#include "NeoN/finiteVolume/cellCentred/operators/boundedDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenDiv.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenLaplacian.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/gaussGreenGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/operators/cellLimitedGrad.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/uncorrected.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/corrected.hpp"
#include "NeoN/finiteVolume/cellCentred/faceNormalGradient/limitedCorrected.hpp"

// NeoFOAM headers
#include "NeoFOAM/compatibility/fvSchemes.hpp"
#include "NeoFOAM/datastructures/runTime.hpp"

#include "bindings.hpp"

// Same registration workaround as NeoN's src/bindings/dsl.cpp (see the TODO
// there): the operators are extern templates whose factory self-registration
// only fires in libNeoN, while this hidden-visibility module holds its own
// empty copy of the factory lookup tables. Operators constructed in this TU
// (exp_div) resolve their scheme against this module's tables, so instantiate
// them here to run the self-registration inside neofoam_bindings.
namespace NeoN::finiteVolume::cellCentred
{
template class GaussGreenDiv<scalar>;
template class GaussGreenDiv<Vec3>;
template class GaussGreenDiv<Vec3, scalar>;
// OpenFOAM's "bounded <scheme>" convection wrapper; without it a case whose divSchemes
// carry the prefix aborts here with "Could not find constructor for bounded".
template class BoundedDiv<scalar>;
template class BoundedDiv<Vec3>;
template class BoundedDiv<Vec3, scalar>;
template class GaussGreenLaplacian<scalar>;
template class GaussGreenLaplacian<Vec3>;
template class GaussGreenLaplacian<Vec3, scalar>;
// Carries the halo exchange of the tensor gradient field GradScheme allocates in
// this TU; NeoN's boundary.hpp instantiates the calculated boundary for Tensor
// but not the processor one.
template class volumeBoundary::Processor<Tensor>;
} // namespace NeoN::finiteVolume::cellCentred

namespace nb = nanobind;
using namespace nb::literals;

namespace fvcc = NeoN::finiteVolume::cellCentred;
namespace nf = NeoFOAM;

namespace
{

// Gradient schemes are plain classes, so the workaround above has no template to
// instantiate: odr-use their registration flags instead to run the same
// self-registration against this module's factory table.
[[maybe_unused]] const bool* gaussGreenGradRegistration = &fvcc::GaussGreenGrad::REGISTERED;
[[maybe_unused]] const bool* cellLimitedGradRegistration = &fvcc::CellLimitedGrad::REGISTERED;

/* @brief The gradient operator a case selects for one field in gradSchemes.
 *
 * NeoN looks a gradient scheme up under its literal key ("grad(U)") with no
 * fall-through to "default", so a case that does not name the field keeps the
 * plain Gauss-Green gradient this replaced.
 */
class GradScheme
{
public:

    GradScheme(nf::RunTime& rt, const std::string& fieldName)
        : GradScheme(rt.exec, rt.nfMesh, rt.fvSchemesDict, fieldName)
    {}

    GradScheme(
        const NeoN::Executor& exec,
        const NeoN::UnstructuredMesh& mesh,
        const NeoN::Dictionary& schemes,
        const std::string& fieldName
    )
        : grad_(fvcc::GradOperatorFactory<NeoN::Vec3>::create(
            exec,
            mesh,
            readScheme(schemes, fieldName)
        ))
    {}

    /* @brief The tensor gradient grad(u) of a vector field, e.g. grad(U). */
    fvcc::VolumeField<NeoN::Tensor> gradTensor(const fvcc::VolumeField<NeoN::Vec3>& u) const
    {
        // Proc-aware calculated BCs as in GaussGreenGrad::gradTensor: processor
        // patches need the halo-exchange BC to hold the neighbour value.
        auto bcs = fvcc::createCalculatedProcBCs<fvcc::VolumeBoundary<NeoN::Tensor>>(u.mesh());
        fvcc::VolumeField<NeoN::Tensor> gradU(u.exec(), "gradU", u.mesh(), bcs);
        grad_->gradTensor(u, gradU, NeoN::dsl::Coeff {});
        // The processor faces then hold the neighbour cell's gradient, which the face
        // interpolation of dev2(T(grad(U))) reads, as OpenFOAM's processor patch does.
        gradU.correctBoundaryConditions();
        return gradU;
    }

private:

    static NeoN::Input readScheme(const NeoN::Dictionary& schemes, const std::string& fieldName)
    {
        const std::string key = "grad(" + fieldName + ")";
        if (schemes.contains("gradSchemes"))
        {
            const NeoN::Dictionary& gradSchemes = schemes.subDict("gradSchemes");
            // A multi-word scheme ("Gauss linear") converts to a TokenList, a
            // single-word one ("pointCellsLeastSquares") to a plain string.
            if (gradSchemes.isType<NeoN::TokenList>(key))
            {
                return gradSchemes.get<NeoN::TokenList>(key);
            }
            if (gradSchemes.isType<std::string>(key))
            {
                return NeoN::TokenList({gradSchemes.get<std::string>(key)});
            }
        }
        return NeoN::TokenList({std::string("Gauss"), std::string("linear")});
    }

    std::unique_ptr<fvcc::GradOperatorFactory<NeoN::Vec3>> grad_;
};

template<typename ValueType, typename SchemeType>
void evaluateExplicit(
    NeoN::dsl::SpatialOperator<ValueType>& op,
    const SchemeType& schemes,
    NeoN::Vector<ValueType>& result
)
{
    // explicitOperation accumulates into the source vector, so start from zero.
    NeoN::fill(result, NeoN::zero<ValueType>());
    op.read(NeoN::Input {schemes});
    op.explicitOperation(result);
}

/* @brief evaluateExplicit into the owned cells of a volume field (internal_vector()); the ghost
 * cells behind them are left as they are.
 */
template<typename ValueType, typename SchemeType>
void evaluateExplicitOwned(
    NeoN::dsl::SpatialOperator<ValueType>& op,
    const SchemeType& schemes,
    NeoN::OwnedVector<ValueType>& result
)
{
    NeoN::Vector<ValueType> owned(result.vector->exec(), result.nOwned);
    evaluateExplicit(op, schemes, owned);
    NeoN::setContainer(*result.vector, owned.view(), {0, result.nOwned});
}

/* @brief The sum of the explicit spatial operators of @p expr as a new vector, per cell volume. */
template<typename ValueType>
NeoN::Vector<ValueType> evaluateExpression(
    NeoN::dsl::Expression<ValueType>& expr,
    const NeoN::UnstructuredMesh& mesh,
    const NeoN::Dictionary& schemes
)
{
    // explicitOperation() skips all other operators without a word.
    const auto isExplicit = [](const auto& op)
    { return op.getType() == NeoN::dsl::Operator::Type::Explicit; };
    if (!expr.temporalOperators().empty()
        || !std::ranges::all_of(expr.spatialOperators(), isExplicit))
    {
        throw std::invalid_argument(
            "evaluate() takes explicit spatial operators only; for implicit and ddt operators "
            "assemble a PDESolver and use residual()"
        );
    }
    expr.read(schemes);
    return expr.explicitOperation(mesh.nCells());
}

/* @brief A·x − b of the local block of an assembled system as a new vector (volume-integrated). */
template<typename ValueType>
NeoN::Vector<ValueType> localResidual(
    const NeoN::la::LinearSystem<NeoN::scalar, ValueType>& system,
    const NeoN::Vector<ValueType>& x
)
{
    if (x.exec() != system.exec() || x.size() != system.rhs().size())
    {
        throw std::invalid_argument(
            "residual(): x needs one value per row, on the executor of the linear system"
        );
    }
    NeoN::Vector<ValueType> result(x.exec(), x.size());
    NeoN::la::computeResidual(system.matrix(), system.rhs(), x, result);
    return result;
}

/* @brief A·x − b of an assembled system without processor faces (volume-integrated). */
template<typename ValueType>
NeoN::Vector<ValueType> residual(
    const NeoN::la::LinearSystem<NeoN::scalar, ValueType>& system,
    const NeoN::Vector<ValueType>& x
)
{
    // A plain vector has no neighbour-rank values, so the processor-face block would be dropped.
    if (system.offDiagonalMatrix().nNonZeros() > 0)
    {
        throw std::invalid_argument(
            "residual(): the system couples to other ranks; pass the field, whose ghost cells "
            "hold the neighbour values"
        );
    }
    return localResidual(system, x);
}

/* @brief residual() of the owned cells of a volume field (internal_vector()). */
template<typename ValueType>
NeoN::Vector<ValueType> ownedResidual(
    const NeoN::la::LinearSystem<NeoN::scalar, ValueType>& system,
    const NeoN::OwnedVector<ValueType>& x
)
{
    return residual(system, x.copy());
}

/* @brief A·psi − b of an assembled system, including the processor-face block, whose neighbour
 * values are the ghost cells of psi (volume-integrated).
 */
template<typename ValueType>
NeoN::Vector<ValueType> fieldResidual(
    const NeoN::la::LinearSystem<NeoN::scalar, ValueType>& system,
    const fvcc::VolumeField<ValueType>& psi
)
{
    // the rows are the owned cells
    auto result = localResidual(system, NeoN::take(psi.internalVector(), {0, psi.nOwned()}));
    const auto& mesh = psi.mesh();
    const auto nProcFaces = mesh.nProcBoundaryFaces();
    if (nProcFaces == 0) return result;

    const auto nBoundaryFaces = mesh.nBoundaryFaces();
    // the neighbour values are the ghost cells, nCells + processor face
    NeoN::requireGhostCells(psi, NeoN::ghostFaceAddressing(mesh));
    const auto nCells = static_cast<NeoN::localIdx>(mesh.nCells());
    // offDiagonalMatrix stores its values sorted by row; rowOrder maps a processor face to its slot
    const auto [coeffs, rowOrder, owners, values] = NeoN::views(
        system.offDiagonalMatrix().values(),
        mesh.boundaryMesh().getRowOrderWriteIndex(),
        mesh.boundaryMesh().faceOwners(),
        psi.internalVector()
    );
    auto res = result.view();
    NeoN::parallelFor(
        result.exec(),
        {0, nProcFaces},
        NEON_LAMBDA(const NeoN::localIdx procFacei) {
            const auto bfacei = nBoundaryFaces + procFacei;
            Kokkos::atomic_add(
                &res[owners[bfacei]],
                coeffs[rowOrder[procFacei]] * values[nCells + procFacei]
            );
        },
        "residualProcFaces"
    );
    return result;
}

template<typename ValueType, typename SchemeType>
void evaluateImplicit(
    NeoN::dsl::SpatialOperator<ValueType>& op,
    const SchemeType& schemes,
    const fvcc::VolumeField<ValueType>& psi,
    NeoN::Vector<ValueType>& result
)
{
    // Segregated scalar-matrix system — the only form computeResidual is
    // instantiated for; for scalar fields it is the plain LinearSystem<scalar>.
    // The system is freshly created, so the accumulation of implicitOperation
    // starts from zero.
    auto ls = NeoN::la::createEmptyLinearSystem<NeoN::scalar, ValueType>(psi.mesh());
    op.read(NeoN::Input {schemes});
    op.implicitOperation(ls);
    // A·x − b: the volume-integrated equivalent of the explicit operation.
    NeoN::la::computeResidual(ls.matrix(), ls.rhs(), psi.internalVector(), result);
}

/* @brief The ddt scheme the momentum equation of @p u resolves: ddtSchemes ddt(<name>), else
 * default, read exactly as the equation's DdtOperator reads it (expandSchemeDefaults fills
 * ddt(<name>) from a non-"none" default first).
 */
fvcc::DdtScheme readDdtScheme(const NeoN::Dictionary& schemes, fvcc::VolumeField<NeoN::Vec3>& u)
{
    fvcc::DdtOperator<NeoN::Vec3> ddt(NeoN::dsl::Operator::Type::Implicit, u);
    if (!schemes.contains("ddtSchemes"))
    {
        return ddt.scheme(); // the equation keeps its BDF1 default too
    }
    const NeoN::Dictionary& caseDdt = schemes.subDict("ddtSchemes");
    const std::string key = "ddt(" + u.name + ")";
    NeoN::Dictionary ddtSchemes;
    if (caseDdt.contains(key))
    {
        ddtSchemes.insert(key, caseDdt.get<std::string>(key));
    }
    else if (caseDdt.contains("default") && caseDdt.isType<std::string>("default") && caseDdt.get<std::string>("default") != "none")
    {
        ddtSchemes.insert(key, caseDdt.get<std::string>("default"));
    }
    NeoN::Dictionary resolved;
    resolved.insert("ddtSchemes", ddtSchemes);
    ddt.read(NeoN::Input {resolved});
    return ddt.scheme();
}

} // namespace

namespace NeoFOAM::bindings
{

/* @brief The explicit (OpenFOAM fvc::) operators whose C++ lives in NeoFOAM, as nfb.exp.
 *
 * Exec and mesh come from the fields and the scheme from the passed fvSchemes dictionary, so
 * these need no RunTime. NeoN's own explicit operators live in nn.exp.
 */
void registerExplicitNamespace(nb::module_& m)
{
    auto exp = m.def_submodule("exp", "Explicit operators (OpenFOAM fvc::) of NeoFOAM");

    exp.def(
        "grad",
        [](const fvcc::VolumeField<NeoN::Vec3>& u, const NeoN::Dictionary& schemes)
        { return GradScheme(u.exec(), u.mesh(), schemes, u.name).gradTensor(u); },
        nb::keep_alive<0, 1>(),
        "U"_a,
        "schemes"_a,
        "fvc::grad(U): the tensor gradient with gradSchemes grad(<name>), Gauss linear when "
        "the case does not name it"
    );
    exp.def(
        "grad",
        [](const fvcc::VolumeField<NeoN::scalar>& field, const NeoN::Dictionary& schemes)
        {
            return nf::makeGradOperator(
                       field.exec(),
                       field.mesh(),
                       schemes,
                       "grad(" + field.name + ")"
            )
                ->grad(field, NeoN::dsl::Coeff {});
        },
        nb::keep_alive<0, 1>(),
        "field"_a,
        "schemes"_a,
        "fvc::grad(field) of a scalar field with gradSchemes grad(<name>), else default, else "
        "Gauss linear"
    );
    exp.def(
        "ddt_corr",
        [](fvcc::VolumeField<NeoN::Vec3>& u,
           const fvcc::SurfaceField<NeoN::scalar>& phi,
           double dt,
           const NeoN::Dictionary& schemes) {
            return fvcc::ddtFluxCorr(
                u,
                phi,
                static_cast<NeoN::scalar>(dt),
                readDdtScheme(schemes, u)
            );
        },
        nb::keep_alive<0, 1>(),
        "U"_a,
        "phi"_a,
        "dt"_a,
        "schemes"_a,
        "fvc::ddtCorr(U, phi) with the ddtSchemes ddt(<name>) (else default) scheme"
    );
    // OpenFOAM's fvc:: names for the top-level functions, which stay for existing callers;
    // the aliases carry every overload (the RunTime and the fvSchemes forms).
    exp.attr("flux") = m.attr("flux");
    exp.attr("sn_grad") = m.attr("sn_grad");
    exp.attr("update_velocity") = m.attr("update_velocity");
}

void registerExplicitOperators(nb::module_& m)
{
    // -------------------------------------------------------------------
    // Explicit vector convection div(phi, U) — scalar overloads live in _neon.
    // The operator stores references to flux and field; keep them alive.
    // -------------------------------------------------------------------
    m.def(
        "exp_div",
        [](const fvcc::SurfaceField<NeoN::scalar>& faceFlux, fvcc::VolumeField<NeoN::Vec3>& field)
        { return NeoN::dsl::exp::div(faceFlux, field); },
        "face_flux"_a,
        "field"_a,
        nb::keep_alive<0, 1>(),
        nb::keep_alive<0, 2>(),
        "Explicit vector divergence operator div(phi, U)"
    );

    // -------------------------------------------------------------------
    // Evaluate an explicit spatial operator into a result vector:
    // zero result, read the scheme (fvSchemes Dictionary or TokenList),
    // run explicitOperation. Overloads: {scalar, Vec3} x {Dictionary, TokenList}.
    // -------------------------------------------------------------------
    m.def(
        "evaluate_explicit",
        &evaluateExplicit<NeoN::scalar, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit scalar operator; scheme looked up in the fvSchemes dict"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicit<NeoN::Vec3, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit vector operator; scheme looked up in the fvSchemes dict"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicit<NeoN::scalar, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit scalar operator with raw scheme tokens"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicit<NeoN::Vec3, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit vector operator with raw scheme tokens"
    );

    m.def(
        "evaluate_explicit",
        &evaluateExplicitOwned<NeoN::scalar, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit scalar operator into the owned cells of a volume field"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicitOwned<NeoN::scalar, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit scalar operator into the owned cells of a volume field"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicitOwned<NeoN::Vec3, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit vector operator into the owned cells of a volume field"
    );
    m.def(
        "evaluate_explicit",
        &evaluateExplicitOwned<NeoN::Vec3, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "result"_a,
        "Evaluate an explicit vector operator into the owned cells of a volume field"
    );

    // New vectors with the sum of explicit operators / the residual of an assembled system.
    m.def(
        "evaluate",
        &evaluateExpression<NeoN::scalar>,
        "expr"_a,
        "mesh"_a,
        "schemes"_a,
        "The sum of explicit scalar operators; schemes looked up in the fvSchemes dict"
    );
    m.def(
        "evaluate",
        &evaluateExpression<NeoN::Vec3>,
        "expr"_a,
        "mesh"_a,
        "schemes"_a,
        "The sum of explicit vector operators; schemes looked up in the fvSchemes dict"
    );
    m.def(
        "residual",
        &residual<NeoN::scalar>,
        "system"_a,
        "x"_a,
        "A·x − b of an assembled scalar system (volume-integrated)"
    );
    m.def(
        "residual",
        &residual<NeoN::Vec3>,
        "system"_a,
        "x"_a,
        "A·x − b of an assembled vector system (volume-integrated)"
    );
    m.def(
        "residual",
        &ownedResidual<NeoN::scalar>,
        "system"_a,
        "x"_a,
        "A·x − b of an assembled scalar system for the owned cells of a volume field"
    );
    m.def(
        "residual",
        &ownedResidual<NeoN::Vec3>,
        "system"_a,
        "x"_a,
        "A·x − b of an assembled vector system for the owned cells of a volume field"
    );
    m.def(
        "residual",
        &fieldResidual<NeoN::scalar>,
        "system"_a,
        "psi"_a,
        "A·psi − b of an assembled scalar system, processor faces included (volume-integrated)"
    );
    m.def(
        "residual",
        &fieldResidual<NeoN::Vec3>,
        "system"_a,
        "psi"_a,
        "A·psi − b of an assembled vector system, processor faces included (volume-integrated)"
    );

    // -------------------------------------------------------------------
    // Evaluate an implicit spatial operator as a matrix-vector product:
    // assemble A and b into a fresh linear system, then result = A·psi − b.
    // The result is volume-integrated — divide by the cell volumes to get
    // the per-volume density the explicit operators produce.
    // Overloads: {scalar, Vec3} x {Dictionary, TokenList}.
    // -------------------------------------------------------------------
    m.def(
        "evaluate_implicit",
        &evaluateImplicit<NeoN::scalar, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "psi"_a,
        "result"_a,
        "Apply an implicit scalar operator (A·psi − b); scheme from the fvSchemes dict"
    );
    m.def(
        "evaluate_implicit",
        &evaluateImplicit<NeoN::Vec3, NeoN::Dictionary>,
        "op"_a,
        "schemes"_a,
        "psi"_a,
        "result"_a,
        "Apply an implicit vector operator (A·psi − b); scheme from the fvSchemes dict"
    );
    m.def(
        "evaluate_implicit",
        &evaluateImplicit<NeoN::scalar, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "psi"_a,
        "result"_a,
        "Apply an implicit scalar operator (A·psi − b) with raw scheme tokens"
    );
    m.def(
        "evaluate_implicit",
        &evaluateImplicit<NeoN::Vec3, NeoN::TokenList>,
        "op"_a,
        "schemes"_a,
        "psi"_a,
        "result"_a,
        "Apply an implicit vector operator (A·psi − b) with raw scheme tokens"
    );

    // -------------------------------------------------------------------
    // Runtime-selected gradient operator: reads gradSchemes/grad(<field>) —
    // Gauss, cellLimited, ... — and computes the explicit tensor gradient.
    // -------------------------------------------------------------------
    nb::class_<GradScheme>(m, "GradScheme")
        .def(
            nb::init<nf::RunTime&, const std::string&>(),
            "runtime"_a,
            "field"_a,
            nb::keep_alive<1, 2>(), // the mesh reference must outlive the operator
            "Construct the gradient operator the case's gradSchemes selects for grad(<field>)"
        )
        .def(
            "grad_tensor",
            &GradScheme::gradTensor,
            "u"_a,
            "Compute the velocity gradient tensor field grad(U)"
        );
}

} // namespace NeoFOAM::bindings
