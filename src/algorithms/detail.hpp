// SPDX-FileCopyrightText: 2026 NeoFOAM authors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <stdexcept>
#include <string>

#include "NeoN/mesh/unstructured/unstructuredMesh.hpp"

namespace NeoFOAM
{

namespace
{

// The kernels index every operand with the first one's face and cell numbers, so fields of
// another mesh (another region of a multi-region case) would be read out of bounds.
inline void requireSameMesh(
    const NeoN::UnstructuredMesh& mesh,
    const NeoN::UnstructuredMesh& other,
    const std::string& caller,
    const std::string& operand
)
{
    if (&mesh != &other)
    {
        throw std::invalid_argument(caller + ": " + operand + " lives on another mesh");
    }
}

} // namespace

} // namespace NeoFOAM
