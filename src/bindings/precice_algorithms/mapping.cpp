// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// preCICE's Eigen RBF mappings between two point sets: rbf-global-direct (RadialBasisFctMapping
// with the Eigen solver) and rbf-pum-direct (PartitionOfUnityMapping), consistent or conservative,
// with any of preCICE's basis functions. No PETSc: rbf-global-iterative is not available.

#include <cmath>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <variant>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "mapping/Mapping.hpp"
#include "mapping/PartitionOfUnityMapping.hpp"
#include "mapping/RadialBasisFctMapping.hpp"
#include "mapping/RadialBasisFctSolver.hpp"
#include "mapping/impl/BasisFunctions.hpp"
#include "mesh/Mesh.hpp"
#include "time/Sample.hpp"

#include "precice_algorithms.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::precice_algorithms
{

namespace
{

namespace pm = precice::mapping;

using Points = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
using Basis = std::variant<
    pm::CompactPolynomialC0,
    pm::CompactPolynomialC2,
    pm::CompactPolynomialC4,
    pm::CompactPolynomialC6,
    pm::CompactPolynomialC8,
    pm::CompactThinPlateSplinesC2,
    pm::ThinPlateSplines,
    pm::VolumeSplines,
    pm::Multiquadrics,
    pm::InverseMultiquadrics,
    pm::Gaussian>;

// the basis function of preCICE's <basis-function:NAME support-radius= shape-parameter=>
Basis basisOf(const std::string& name, double supportRadius, double shapeParameter)
{
    if (name == "compact-polynomial-c0") return pm::CompactPolynomialC0(supportRadius);
    if (name == "compact-polynomial-c2") return pm::CompactPolynomialC2(supportRadius);
    if (name == "compact-polynomial-c4") return pm::CompactPolynomialC4(supportRadius);
    if (name == "compact-polynomial-c6") return pm::CompactPolynomialC6(supportRadius);
    if (name == "compact-polynomial-c8") return pm::CompactPolynomialC8(supportRadius);
    if (name == "compact-tps-c2") return pm::CompactThinPlateSplinesC2(supportRadius);
    if (name == "thin-plate-splines") return pm::ThinPlateSplines();
    if (name == "volume-splines") return pm::VolumeSplines();
    if (name == "multiquadrics") return pm::Multiquadrics(shapeParameter);
    if (name == "inverse-multiquadrics") return pm::InverseMultiquadrics(shapeParameter);
    if (name == "gaussian")
    {
        // as preCICE configures it: a support radius sets the shape parameter
        if (shapeParameter <= 0.0 && supportRadius > 0.0)
        {
            shapeParameter = std::sqrt(-std::log(pm::Gaussian::cutoffThreshold)) / supportRadius;
        }
        return pm::Gaussian(shapeParameter);
    }
    throw std::invalid_argument("unknown RBF basis function '" + name + "'");
}

pm::Polynomial polynomialOf(const std::string& name)
{
    if (name == "separate") return pm::Polynomial::SEPARATE;
    if (name == "on") return pm::Polynomial::ON;
    if (name == "off") return pm::Polynomial::OFF;
    throw std::invalid_argument("unknown RBF polynomial '" + name + "': separate, on or off");
}

pm::Mapping::Constraint constraintOf(const std::string& name)
{
    if (name == "consistent") return pm::Mapping::CONSISTENT;
    if (name == "conservative") return pm::Mapping::CONSERVATIVE;
    throw std::invalid_argument(
        "unknown RBF mapping constraint '" + name + "': consistent or conservative"
    );
}

precice::mesh::PtrMesh meshOf(const std::string& name, const Points& points, int id)
{
    auto mesh = std::make_shared<precice::mesh::Mesh>(name, static_cast<int>(points.cols()), id);
    for (Eigen::Index row = 0; row < points.rows(); ++row)
    {
        Eigen::VectorXd coords = points.row(row).transpose();
        mesh->createVertex(coords).setGlobalIndex(static_cast<int>(row));
    }
    // serial: this rank owns every vertex of the mesh
    mesh->setGlobalNumberOfVertices(static_cast<int>(points.rows()));
    mesh->computeBoundingBox();
    return mesh;
}

class RBFMapping
{
public:

    RBFMapping(
        const std::string& solver,
        const std::string& basisFunction,
        double supportRadius,
        double shapeParameter,
        const std::string& constraint,
        const std::string& polynomial,
        int verticesPerCluster,
        double relativeOverlap,
        bool projectToInput,
        const Points& source,
        const Points& target
    )
        : sourceSize_(source.rows())
        , targetSize_(target.rows())
    {
        const int dimensions = static_cast<int>(source.cols());
        if ((dimensions != 2 && dimensions != 3) || target.cols() != dimensions)
        {
            throw std::invalid_argument(
                "an RBF mapping maps between 2-d or 3-d points of the same dimension, not "
                + std::to_string(source.cols()) + "-d onto " + std::to_string(target.cols()) + "-d"
            );
        }
        const std::lock_guard<std::mutex> lock(preciceMutex());
        auto mapConstraint = constraintOf(constraint);
        auto mapPolynomial = polynomialOf(polynomial);
        auto basis = basisOf(basisFunction, supportRadius, shapeParameter);
        std::visit(
            [&](auto&& function)
            {
                using Function = std::decay_t<decltype(function)>;
                if (solver == "global-direct")
                {
                    mapping_ = std::make_unique<
                        pm::RadialBasisFctMapping<pm::RadialBasisFctSolver<Function>>>(
                        mapConstraint,
                        dimensions,
                        function,
                        std::array<bool, 3> {false, false, false},
                        mapPolynomial
                    );
                }
                else if (solver == "pum-direct")
                {
                    mapping_ = std::make_unique<pm::PartitionOfUnityMapping<Function>>(
                        mapConstraint,
                        dimensions,
                        function,
                        mapPolynomial,
                        static_cast<unsigned int>(verticesPerCluster),
                        relativeOverlap,
                        projectToInput
                    );
                }
                else
                {
                    throw std::invalid_argument(
                        "unknown RBF solver '" + solver + "': global-direct or pum-direct"
                    );
                }
            },
            basis
        );
        mapping_->setMeshes(meshOf("source", source, 0), meshOf("target", target, 1));
        mapping_->computeMapping();
    }

    // The values on the target points: a column per component, a row per point.
    Points map(const Points& values)
    {
        if (values.rows() != sourceSize_)
        {
            throw std::invalid_argument(
                "the RBF mapping maps " + std::to_string(sourceSize_) + " values, not "
                + std::to_string(values.rows())
            );
        }
        const std::lock_guard<std::mutex> lock(preciceMutex());
        Points mapped(targetSize_, values.cols());
        for (Eigen::Index column = 0; column < values.cols(); ++column)
        {
            Eigen::VectorXd output = Eigen::VectorXd::Zero(targetSize_);
            mapping_->map(precice::time::Sample(1, values.col(column)), output);
            mapped.col(column) = output;
        }
        return mapped;
    }

private:

    Eigen::Index sourceSize_;
    Eigen::Index targetSize_;
    std::unique_ptr<pm::Mapping> mapping_;
};

} // namespace

void registerMapping(nb::module_& m)
{
    nb::class_<RBFMapping>(
        m,
        "RBFMapping",
        "preCICE's Eigen RBF mapping from source onto target points"
    )
        .def(
            nb::init<
                const std::string&,
                const std::string&,
                double,
                double,
                const std::string&,
                const std::string&,
                int,
                double,
                bool,
                const Points&,
                const Points&>(),
            "solver"_a,
            "basis_function"_a,
            "support_radius"_a,
            "shape_parameter"_a,
            "constraint"_a,
            "polynomial"_a,
            "vertices_per_cluster"_a,
            "relative_overlap"_a,
            "project_to_input"_a,
            "source"_a,
            "target"_a
        )
        .def("map", &RBFMapping::map, "values"_a, "The values on the target points.");
}

} // namespace NeoFOAM::precice_algorithms
