// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

// neofoam.precice_algorithms: preCICE's IQN-ILS acceleration, convergence measures and Eigen RBF
// mappings for NeoFOAM's native coupling strategies, on numpy arrays.

#include <nanobind/nanobind.h>

#include "precice/impl/versions.hpp"
#include "profiling/EventUtils.hpp"
#include "utils/IntraComm.hpp"

#include "precice_algorithms.hpp"

namespace NeoFOAM::precice_algorithms
{

std::mutex& preciceMutex()
{
    static std::mutex mutex;
    return mutex;
}

} // namespace NeoFOAM::precice_algorithms

NB_MODULE(precice_algorithms, m)
{
    m.doc() = "preCICE's coupling algorithms (IQN-ILS, convergence measures, RBF mappings) "
              "for NeoFOAM's native coupling strategies";
    // no profiling: the registry would otherwise queue an entry per event and never write it
    precice::profiling::EventRegistry::instance().setMode(precice::profiling::Mode::Off);
    // one serial rank, as a serial participant configures it (unset, size is -1)
    precice::utils::IntraComm::configure(0, 1);
    m.attr("precice_version") = PRECICE_VERSION;

    NeoFOAM::precice_algorithms::registerAcceleration(m);
    NeoFOAM::precice_algorithms::registerConvergence(m);
    NeoFOAM::precice_algorithms::registerMapping(m);
}
