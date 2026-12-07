// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// preCICE's convergence measures (cplscheme/impl): absolute, relative, residual-relative and
// absolute-or-relative, measuring the change of one data between two iterations.

#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "cplscheme/impl/AbsoluteConvergenceMeasure.hpp"
#include "cplscheme/impl/AbsoluteOrRelativeConvergenceMeasure.hpp"
#include "cplscheme/impl/RelativeConvergenceMeasure.hpp"
#include "cplscheme/impl/ResidualRelativeConvergenceMeasure.hpp"

#include "precice_algorithms.hpp"

namespace nb = nanobind;
using namespace nb::literals;

namespace NeoFOAM::precice_algorithms
{

namespace
{

namespace impl = precice::cplscheme::impl;

class ConvergenceMeasure
{
public:

    // ``limit`` for absolute, relative and residual-relative; ``absLimit`` and ``relLimit`` for
    // absolute-or-relative
    ConvergenceMeasure(const std::string& type, double limit, double absLimit, double relLimit)
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        if (type == "absolute")
        {
            measure_ = std::make_unique<impl::AbsoluteConvergenceMeasure>(limit);
        }
        else if (type == "relative")
        {
            measure_ = std::make_unique<impl::RelativeConvergenceMeasure>(limit);
        }
        else if (type == "residual-relative")
        {
            measure_ = std::make_unique<impl::ResidualRelativeConvergenceMeasure>(limit);
        }
        else if (type == "absolute-or-relative")
        {
            measure_ =
                std::make_unique<impl::AbsoluteOrRelativeConvergenceMeasure>(absLimit, relLimit);
        }
        else
        {
            throw std::invalid_argument(
                "unknown convergence measure '" + type
                + "': absolute, relative, residual-relative or absolute-or-relative"
            );
        }
        measure_->newMeasurementSeries();
    }

    // A new time window: residual-relative measures against its first residual again.
    void newSeries()
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        measure_->newMeasurementSeries();
    }

    // Whether the change from ``previous`` to ``current`` converged.
    bool measure(const Eigen::VectorXd& previous, const Eigen::VectorXd& current)
    {
        if (previous.size() != current.size())
        {
            throw std::invalid_argument(
                "a convergence measure compares as many values: " + std::to_string(previous.size())
                + " previous, " + std::to_string(current.size()) + " current"
            );
        }
        const std::lock_guard<std::mutex> lock(preciceMutex());
        measure_->measure(previous, current);
        return measure_->isConvergence();
    }

    double normResidual()
    {
        const std::lock_guard<std::mutex> lock(preciceMutex());
        return measure_->getNormResidual();
    }

private:

    std::unique_ptr<impl::ConvergenceMeasure> measure_;
};

} // namespace

void registerConvergence(nb::module_& m)
{
    nb::class_<ConvergenceMeasure>(m, "ConvergenceMeasure", "A convergence measure of preCICE")
        .def(
            nb::init<const std::string&, double, double, double>(),
            "type"_a,
            "limit"_a = 0.0,
            "abs_limit"_a = 0.0,
            "rel_limit"_a = 0.0
        )
        .def("new_series", &ConvergenceMeasure::newSeries, "Start a new time window.")
        .def(
            "measure",
            &ConvergenceMeasure::measure,
            "previous"_a,
            "current"_a,
            "Whether the change from previous to current converged."
        )
        .def_prop_ro(
            "norm_residual",
            &ConvergenceMeasure::normResidual,
            "The measured residual norm (relative ones: relative)."
        );
}

} // namespace NeoFOAM::precice_algorithms
