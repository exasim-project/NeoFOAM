// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-FileCopyrightText: 2026 NeoFOAM authors

// The patch values of NeoN and OpenFOAM fields as NeoN vectors, and the arithmetic a boundary
// condition needs on them. Every kernel runs on the executor of its vectors.

#include "bindings.hpp"
#include <stdexcept>
#include "NeoN/core/parallelAlgorithms.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/surfaceField.hpp"
#include "NeoN/finiteVolume/cellCentred/fields/volumeField.hpp"
#include "fvCFD.H"

namespace NeoFOAM::bindings
{
namespace patchVectorsDetail
{
namespace nb = nanobind;
using NeoN::localIdx;
using NeoN::scalar;
using NeoN::Vec3;
using NeoN::Vector;

template<typename Type>
using VolumeField = NeoN::finiteVolume::cellCentred::VolumeField<Type>;
template<typename Type>
using SurfaceField = NeoN::finiteVolume::cellCentred::SurfaceField<Type>;
template<typename Type>
using FoamVolumeField = Foam::GeometricField<Type, Foam::fvPatchField, Foam::volMesh>;
template<typename Type>
using FoamSurfaceField = Foam::GeometricField<Type, Foam::fvsPatchField, Foam::surfaceMesh>;

// Kernels are named functors: an NEON_LAMBDA in a template called from a binding fails on the GPU.

struct Add
{
    template<typename A, typename B>
    NEON_INLINE_FUNCTION auto operator()(const A& a, const B& b) const
    {
        return a + b;
    }
};

struct Subtract
{
    template<typename A, typename B>
    NEON_INLINE_FUNCTION auto operator()(const A& a, const B& b) const
    {
        return a - b;
    }
};

struct Multiply
{
    template<typename A, typename B>
    NEON_INLINE_FUNCTION auto operator()(const A& a, const B& b) const
    {
        return a * b;
    }
};

struct Divide
{
    template<typename A, typename B>
    NEON_INLINE_FUNCTION auto operator()(const A& a, const B& b) const
    {
        return a / b;
    }
};

struct Inflow
{
    NEON_INLINE_FUNCTION scalar operator()(const scalar flux) const { return flux < 0 ? 1 : 0; }
};

struct MagSqr
{
    NEON_INLINE_FUNCTION scalar operator()(const Vec3& a) const { return a & a; }
};

/* @brief one value for every face, indexed like a view */
template<typename Type>
struct Uniform
{
    Type value;

    NEON_INLINE_FUNCTION const Type& operator[](const localIdx) const { return value; }
};

template<typename Result, typename Operation, typename... Operands>
struct ApplyKernel;

template<typename Result, typename Operation, typename A>
struct ApplyKernel<Result, Operation, A>
{
    NeoN::View<Result> result;
    A a;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i) const { result[i] = Operation()(a[i]); }
};

template<typename Result, typename Operation, typename A, typename B>
struct ApplyKernel<Result, Operation, A, B>
{
    NeoN::View<Result> result;
    A a;
    B b;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i) const { result[i] = Operation()(a[i], b[i]); }
};

template<typename Type>
struct GatherKernel
{
    NeoN::View<Type> result;
    NeoN::View<const Type> values;
    NeoN::View<const NeoN::label> cells;
    localIdx start;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i) const { result[i] = values[cells[start + i]]; }
};

template<typename Type>
struct SliceKernel
{
    NeoN::View<Type> result;
    NeoN::View<const Type> values;
    localIdx start;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i) const { result[i] = values[start + i]; }
};

template<typename Type>
struct SumKernel
{
    NeoN::View<const Type> values;

    NEON_INLINE_FUNCTION
    void operator()(const localIdx i, Type& sum) const { sum += values[i]; }
};

/* @brief run a kernel over all entries of result
 *
 * No fence: Python may free the operands next, which NeoN orders after the kernel (see ~Vector).
 */
template<typename Type, typename Kernel>
Vector<Type> run(Vector<Type> result, const Kernel& kernel, const char* name)
{
    NeoN::parallelFor(result.exec(), {0, result.size()}, kernel, name);
    return result;
}

template<typename Type>
NeoN::View<const Type> operand(const Vector<Type>& vector)
{
    return vector.view();
}

template<typename Type>
Uniform<Type> operand(const Type& value)
{
    return {value};
}

template<typename A, typename B>
void requireMatching(const Vector<A>& a, const Vector<B>& b)
{
    if (a.exec() != b.exec())
        throw std::invalid_argument("The vectors live on different executors");
    if (a.size() != b.size())
        throw std::invalid_argument(
            "The vectors have " + std::to_string(a.size()) + " and " + std::to_string(b.size())
            + " entries"
        );
}

template<typename A, typename Type>
void requireMatching(const Vector<A>&, const Type&)
{}

/* @brief vector (operation) vector or value; reflected swaps the operands */
template<typename Result, typename Operation, bool reflected, typename A, typename B>
Vector<Result> combine(const Vector<A>& a, const B& b)
{
    requireMatching(a, b);
    Vector<Result> result(a.exec(), a.size());
    const auto left = operand(a);
    const auto right = operand(b);
    using Left = std::remove_const_t<decltype(left)>;
    using Right = std::remove_const_t<decltype(right)>;
    if constexpr (reflected)
    {
        const ApplyKernel<Result, Operation, Right, Left> kernel {result.view(), right, left};
        return run(std::move(result), kernel, "patchVectors::combine");
    }
    else
    {
        const ApplyKernel<Result, Operation, Left, Right> kernel {result.view(), left, right};
        return run(std::move(result), kernel, "patchVectors::combine");
    }
}

template<typename Operation, typename A>
Vector<scalar> map(const Vector<A>& a)
{
    Vector<scalar> result(a.exec(), a.size());
    const ApplyKernel<scalar, Operation, NeoN::View<const A>> kernel {result.view(), a.view()};
    return run(std::move(result), kernel, "patchVectors::map");
}

/* @brief sum over the patch and all processes */
template<typename Type, typename FoamType>
Type sum(const Vector<Type>& values)
{
    Type local {};
    NeoN::parallelReduce(values.exec(), {0, values.size()}, SumKernel<Type> {values.view()}, local);
    auto& total = reinterpret_cast<FoamType&>(local);
    Foam::reduce(total, Foam::sumOp<FoamType>());
    return local;
}

template<typename Type>
Vector<Type> slice(const Vector<Type>& values, const NeoN::BoundaryMesh& mesh, int patch)
{
    const auto start = mesh.offset().at(patch);
    Vector<Type> result(values.exec(), mesh.offset().at(patch + 1) - start);
    const SliceKernel<Type> kernel {result.view(), values.view(), start};
    return run(std::move(result), kernel, "patchVectors::slice");
}

template<typename Type, typename FoamType>
Vector<Type> copy(const Foam::UList<FoamType>& values)
{
    const auto* data = reinterpret_cast<const Type*>(values.cdata());
    return {NeoN::SerialExecutor(), data, static_cast<NeoN::sizeType>(values.size())};
}

/* @brief the accessors of the patches of a NeoN field */
template<typename Type, template<typename> typename Field>
void bindNeoNField(nb::module_& m)
{
    m.def(
        "patch_values",
        [](const Field<Type>& field, int patch)
        { return slice(field.boundaryData().value(), field.mesh().boundaryMesh(), patch); }
    );
}

template<typename Type>
void bindNeoNVolumeField(nb::module_& m)
{
    using Field = VolumeField<Type>;
    m.def(
        "patch_cell_values",
        [](const Field& field, int patch)
        {
            const auto& mesh = field.mesh().boundaryMesh();
            const auto start = mesh.offset().at(patch);
            Vector<Type> result(field.exec(), mesh.offset().at(patch + 1) - start);
            const GatherKernel<Type> kernel {
                result.view(),
                field.internalVector().view(),
                mesh.faceOwners().view(),
                start
            };
            return run(std::move(result), kernel, "patchVectors::gather");
        }
    );
    m.def(
        "patch_area",
        [](const Field& field, int patch)
        {
            const auto& mesh = field.mesh().boundaryMesh();
            return slice(mesh.faceAreas(), mesh, patch);
        }
    );
    m.def(
        "patch_normal",
        [](const Field& field, int patch)
        {
            const auto& mesh = field.mesh().boundaryMesh();
            return slice(mesh.faceUnitNormals(), mesh, patch);
        }
    );
}

/* @brief the same accessors for an OpenFOAM field; the vectors are copies on the host */
template<typename Type, typename Field>
void bindFoamField(nb::module_& m)
{
    m.def(
        "patch_values",
        [](const Field& field, int patch) { return copy<Type>(field.boundaryField()[patch]); }
    );
}

template<typename Type, typename Field>
void bindFoamVolumeField(nb::module_& m)
{
    m.def(
        "patch_cell_values",
        [](const Field& field, int patch)
        { return copy<Type>(field.boundaryField()[patch].patchInternalField()()); }
    );
    m.def(
        "patch_area",
        [](const Field& field, int patch)
        { return copy<scalar>(field.mesh().boundary()[patch].magSf()); }
    );
    m.def(
        "patch_normal",
        [](const Field& field, int patch)
        { return copy<Vec3>(field.mesh().boundary()[patch].nf()()); }
    );
}

/* @brief add ``vector (operation) B``, or ``B (operation) vector`` if reflected, to the class */
template<typename Result, typename Operation, typename A, typename B, bool reflected = false>
void bindOperator(nb::class_<Vector<A>>& cls, const char* name)
{
    cls.def(name, &combine<Result, Operation, reflected, A, B>, nb::is_operator());
}

// NeoN's vector classes have no arithmetic in Python yet; drop these when they do.
void bindOperators()
{
    nb::module_::import_("neon"); // registers the classes
    auto scalars = nb::borrow<nb::class_<Vector<scalar>>>(nb::type<Vector<scalar>>());
    bindOperator<scalar, Add, scalar, Vector<scalar>>(scalars, "__add__");
    bindOperator<scalar, Add, scalar, scalar>(scalars, "__add__");
    bindOperator<scalar, Add, scalar, scalar, true>(scalars, "__radd__");
    bindOperator<scalar, Subtract, scalar, Vector<scalar>>(scalars, "__sub__");
    bindOperator<scalar, Subtract, scalar, scalar>(scalars, "__sub__");
    bindOperator<scalar, Subtract, scalar, scalar, true>(scalars, "__rsub__");
    bindOperator<scalar, Multiply, scalar, Vector<scalar>>(scalars, "__mul__");
    bindOperator<scalar, Multiply, scalar, scalar>(scalars, "__mul__");
    bindOperator<scalar, Multiply, scalar, scalar, true>(scalars, "__rmul__");
    bindOperator<scalar, Divide, scalar, Vector<scalar>>(scalars, "__truediv__");
    bindOperator<scalar, Divide, scalar, scalar>(scalars, "__truediv__");
    bindOperator<scalar, Divide, scalar, scalar, true>(scalars, "__rtruediv__");

    auto vectors = nb::borrow<nb::class_<Vector<Vec3>>>(nb::type<Vector<Vec3>>());
    bindOperator<Vec3, Add, Vec3, Vector<Vec3>>(vectors, "__add__");
    bindOperator<Vec3, Add, Vec3, Vec3>(vectors, "__add__");
    bindOperator<Vec3, Add, Vec3, Vec3, true>(vectors, "__radd__");
    bindOperator<Vec3, Subtract, Vec3, Vector<Vec3>>(vectors, "__sub__");
    bindOperator<Vec3, Subtract, Vec3, Vec3>(vectors, "__sub__");
    bindOperator<Vec3, Subtract, Vec3, Vec3, true>(vectors, "__rsub__");
    bindOperator<Vec3, Multiply, Vec3, Vector<scalar>>(vectors, "__mul__");
    bindOperator<Vec3, Multiply, Vec3, Vector<scalar>, true>(vectors, "__rmul__");
    bindOperator<Vec3, Multiply, Vec3, scalar>(vectors, "__mul__");
    bindOperator<Vec3, Multiply, Vec3, scalar, true>(vectors, "__rmul__");
    bindOperator<Vec3, Divide, Vec3, Vector<scalar>>(vectors, "__truediv__");
    bindOperator<Vec3, Divide, Vec3, scalar>(vectors, "__truediv__");
}
}

void registerPatchVectors(nanobind::module_& m)
{
    using namespace patchVectorsDetail;
    bindNeoNField<scalar, VolumeField>(m);
    bindNeoNField<Vec3, VolumeField>(m);
    bindNeoNField<scalar, SurfaceField>(m);
    bindNeoNField<Vec3, SurfaceField>(m);
    bindNeoNVolumeField<scalar>(m);
    bindNeoNVolumeField<Vec3>(m);

    bindFoamField<scalar, FoamVolumeField<Foam::scalar>>(m);
    bindFoamField<Vec3, FoamVolumeField<Foam::vector>>(m);
    bindFoamField<scalar, FoamSurfaceField<Foam::scalar>>(m);
    bindFoamField<Vec3, FoamSurfaceField<Foam::vector>>(m);
    bindFoamVolumeField<scalar, FoamVolumeField<Foam::scalar>>(m);
    bindFoamVolumeField<Vec3, FoamVolumeField<Foam::vector>>(m);

    bindOperators();
    m.def("inflow", &map<Inflow, scalar>, "1 on faces with a negative flux, else 0");
    m.def("mag_sqr", &map<MagSqr, Vec3>, "The squared magnitude of each vector");
    m.def("patch_sum", &sum<scalar, Foam::scalar>, "The sum over all processes");
    m.def("patch_sum", &sum<Vec3, Foam::vector>, "The sum over all processes");
}
}
