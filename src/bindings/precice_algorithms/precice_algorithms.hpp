// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <mutex>

#include <nanobind/nanobind.h>

namespace NeoFOAM::precice_algorithms
{

// preCICE's singletons (the profiling registry, logging) are not thread safe: every call into
// preCICE holds this lock, whichever thread (region) calls.
std::mutex& preciceMutex();

void registerAcceleration(nanobind::module_& m);
void registerConvergence(nanobind::module_& m);
void registerMapping(nanobind::module_& m);

} // namespace NeoFOAM::precice_algorithms
