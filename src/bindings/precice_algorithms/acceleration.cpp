// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// preCICE's IQNILSAcceleration over one time window after another, on flat numpy vectors.
//
// Each vector is a preCICE coupling data of its own (dimension 1, one vertex per value), so the
// preconditioner scales each separately. A window spans [n, n + 1]: its data is the sample at the
// window end; ``previous`` is what the last iteration took in, ``values`` what it gave back.

#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "acceleration/Acceleration.hpp"
#include "acceleration/IQNILSAcceleration.hpp"
#include "acceleration/impl/ConstantPreconditioner.hpp"
#include "acceleration/impl/ResidualPreconditioner.hpp"
#include "acceleration/impl/ResidualSumPreconditioner.hpp"
#include "acceleration/impl/ValuePreconditioner.hpp"
#include "cplscheme/CouplingData.hpp"
#include "mesh/Data.hpp"
#include "mesh/Mesh.hpp"
#include "time/Sample.hpp"

#include "precice_algorithms.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::precice_algorithms
{

namespace
{

using Vectors = std::vector<Eigen::VectorXd>;
namespace acc = precice::acceleration;

int filterOf(const std::string& name)
{
    if (name == "QR1") return acc::Acceleration::QR1FILTER;
    if (name == "QR1-absolute") return acc::Acceleration::QR1FILTER_ABS;
    if (name == "QR2") return acc::Acceleration::QR2FILTER;
    if (name == "QR3") return acc::Acceleration::QR3FILTER;
    throw std::invalid_argument(
        "unknown IQN-ILS filter '" + name + "': QR1, QR1-absolute, QR2 or QR3"
    );
}

acc::impl::PtrPreconditioner preconditionerOf(
    const std::string& name,
    std::size_t nData,
    int freezeAfter,
    bool updateOnThreshold
)
{
    if (name == "constant")
    {
        return std::make_shared<acc::impl::ConstantPreconditioner>(std::vector<double>(nData, 1.0));
    }
    if (name == "value") return std::make_shared<acc::impl::ValuePreconditioner>(freezeAfter);
    if (name == "residual")
    {
        return std::make_shared<acc::impl::ResidualPreconditioner>(freezeAfter);
    }
    if (name == "residual-sum")
    {
        return std::make_shared<acc::impl::ResidualSumPreconditioner>(
            freezeAfter,
            updateOnThreshold
        );
    }
    throw std::invalid_argument(
        "unknown IQN-ILS preconditioner '" + name + "': constant, value, residual or residual-sum"
    );
}

class IQNILS
{
public:

    IQNILS(
        const std::vector<int>& sizes,
        const std::vector<bool>& primary,
        double initialRelaxation,
        bool enforceInitialRelaxation,
        int maxUsedIterations,
        int timeWindowsReused,
        const std::string& filter,
        double filterLimit,
        const std::string& preconditioner,
        int freezeAfter,
        bool updateOnThreshold
    )
    {
        if (sizes.empty() || sizes.size() != primary.size())
        {
            throw std::invalid_argument("IQN-ILS needs a size and a primary flag per data");
        }
        std::vector<int> primaryIDs;
        for (std::size_t id = 0; id < sizes.size(); ++id)
        {
            if (primary[id]) primaryIDs.push_back(static_cast<int>(id));
        }
        if (primaryIDs.empty()) throw std::invalid_argument("IQN-ILS needs primary data");
        const std::lock_guard<std::mutex> lock(preciceMutex());
        acceleration_ = std::make_unique<acc::IQNILSAcceleration>(
            initialRelaxation,
            enforceInitialRelaxation,
            maxUsedIterations,
            timeWindowsReused,
            filterOf(filter),
            filterLimit,
            primaryIDs,
            acc::Acceleration::OnBoundViolation::Ignore,
            // preCICE scales the primary data only: a constant factor for each of them
            preconditionerOf(preconditioner, primaryIDs.size(), freezeAfter, updateOnThreshold),
            true
        );
        for (std::size_t id = 0; id < sizes.size(); ++id)
        {
            auto mesh = std::make_shared<precice::mesh::Mesh>(
                "iqn-ils-" + std::to_string(id),
                2,
                static_cast<int>(id)
            );
            for (int vertex = 0; vertex < sizes[id]; ++vertex)
            {
                mesh->createVertex(Eigen::Vector2d(vertex, 0.0));
            }
            auto data = std::make_shared<precice::mesh::Data>(
                "data-" + std::to_string(id),
                static_cast<int>(id),
                1
            );
            data_.push_back(data);
            sizes_.push_back(sizes[id]);
            coupling_[static_cast<int>(id)] = std::make_shared<precice::cplscheme::CouplingData>(
                data,
                mesh,
                false,
                false,
                precice::cplscheme::CouplingData::Direction::Send
            );
        }
    }

    // The first data: the start and the end of the first window, no iteration before it.
    void initialize(const Vectors& values)
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        check(values, "values");
        for (std::size_t id = 0; id < data_.size(); ++id)
        {
            data_[id]->setSampleAtTime(windowStart_, precice::time::Sample(1, values[id]));
            data_[id]->setSampleAtTime(windowEnd(), precice::time::Sample(1, values[id]));
            coupling_.at(static_cast<int>(id))->storeIteration();
        }
        acceleration_->initialize(coupling_);
        initialized_ = true;
    }

    // performAcceleration: the next iteration's data from what the last one took in and gave back.
    Vectors accelerate(const Vectors& previous, const Vectors& values)
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        iterate(previous, values);
        acceleration_->performAcceleration(coupling_, windowStart_, windowEnd());
        Vectors result;
        for (auto& [id, coupling] : coupling_)
        {
            result.push_back(coupling->values());
        }
        return result;
    }

    // iterationsConverged on the window's last iteration, then the next window starts from
    // ``values`` (constant extrapolation).
    void converged(const Vectors& previous, const Vectors& values)
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        iterate(previous, values);
        acceleration_->iterationsConverged(coupling_, windowStart_);
        windowStart_ += 1.0;
        for (std::size_t id = 0; id < data_.size(); ++id)
        {
            auto& coupling = coupling_.at(static_cast<int>(id));
            coupling->moveToNextWindow();
            data_[id]->setSampleAtTime(windowEnd(), precice::time::Sample(1, values[id]));
            coupling->storeIteration();
        }
    }

private:

    double windowEnd() const { return windowStart_ + 1.0; }

    void check(const Vectors& vectors, const char* what) const
    {
        if (vectors.size() != sizes_.size())
        {
            throw std::invalid_argument(
                std::string("IQN-ILS takes ") + std::to_string(sizes_.size()) + " " + what
                + " vectors, not " + std::to_string(vectors.size())
            );
        }
        for (std::size_t id = 0; id < sizes_.size(); ++id)
        {
            if (vectors[id].size() != sizes_[id])
            {
                throw std::invalid_argument(
                    std::string("IQN-ILS ") + what + " " + std::to_string(id) + " has "
                    + std::to_string(vectors[id].size()) + " values, not "
                    + std::to_string(sizes_[id])
                );
            }
        }
    }

    // previousIteration <- previous, values <- values at the window end
    void iterate(const Vectors& previous, const Vectors& values)
    {
        if (!initialized_) throw std::logic_error("IQN-ILS is not initialized");
        check(previous, "previous");
        check(values, "values");
        for (std::size_t id = 0; id < data_.size(); ++id)
        {
            auto& coupling = coupling_.at(static_cast<int>(id));
            coupling->setSampleAtTime(windowEnd(), precice::time::Sample(1, previous[id]));
            coupling->storeIteration();
            coupling->setSampleAtTime(windowEnd(), precice::time::Sample(1, values[id]));
        }
    }

    std::unique_ptr<acc::IQNILSAcceleration> acceleration_;
    std::vector<precice::mesh::PtrData> data_;
    std::vector<int> sizes_;
    std::map<int, precice::cplscheme::PtrCouplingData> coupling_;
    double windowStart_ = 0.0;
    bool initialized_ = false;
};

} // namespace

void registerAcceleration(nb::module_& m)
{
    nb::class_<IQNILS>(
        m,
        "IQNILS",
        "preCICE's IQNILSAcceleration over successive time windows; a vector per coupling data"
    )
        .def(
            nb::init<
                const std::vector<int>&,
                const std::vector<bool>&,
                double,
                bool,
                int,
                int,
                const std::string&,
                double,
                const std::string&,
                int,
                bool>(),
            "sizes"_a,
            "primary"_a,
            "initial_relaxation"_a,
            "enforce_initial_relaxation"_a,
            "max_used_iterations"_a,
            "time_windows_reused"_a,
            "filter"_a,
            "filter_limit"_a,
            "preconditioner"_a,
            "freeze_after"_a,
            "update_on_threshold"_a
        )
        .def("initialize", &IQNILS::initialize, "values"_a, "The first window's initial data.")
        .def(
            "accelerate",
            &IQNILS::accelerate,
            "previous"_a,
            "values"_a,
            "performAcceleration: the data of the next iteration."
        )
        .def(
            "converged",
            &IQNILS::converged,
            "previous"_a,
            "values"_a,
            "iterationsConverged on the window's last iteration; the next window starts."
        );
}

} // namespace NeoFOAM::precice_algorithms
