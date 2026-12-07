// SPDX-FileCopyrightText: 2024-2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <nanobind/nanobind.h>

namespace NeoFOAM::bindings
{

void registerRuntime(nanobind::module_& m);
void registerFieldFactories(nanobind::module_& m);
void registerFieldWriters(nanobind::module_& m);
void registerPDESolver(nanobind::module_& m);
void registerPressureVelocityCoupling(nanobind::module_& m);
void registerUtility(nanobind::module_& m);
void registerExplicitOperators(nanobind::module_& m);
void registerTurbulenceModel(nanobind::module_& m);
void registerWallFunctions(nanobind::module_& m);
void registerRelaxation(nanobind::module_& m);
void registerMRF(nanobind::module_& m);
void registerPostProcess(nanobind::module_& m);
void registerBuoyancy(nanobind::module_& m);
void registerExplicitNamespace(nanobind::module_& m);
void registerVofOperators(nanobind::module_& m);
void registerOutput(nanobind::module_& m);
void registerJobInfo(nanobind::module_& m);
void registerVtkMesh(nanobind::module_& m);

} // namespace NeoFOAM::bindings
