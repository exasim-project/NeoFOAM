# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Linear-solver and preconditioner plugins, one module per backend.

Importing this package registers the Ginkgo and OpenFOAM plugins. The binding to
``system/fvSolution`` lives in :mod:`neofoam.foam.fv_configs`.
"""

from neofoam.linear_solvers.base import LinearSolver, Preconditioner
from neofoam.linear_solvers.ginkgo import GinkgoNative, GinkgoPreconditioner, GinkgoSolver
from neofoam.linear_solvers.openfoam import OpenFoamPreconditioner, OpenFoamSolver

__all__ = [
    "GinkgoNative",
    "GinkgoPreconditioner",
    "GinkgoSolver",
    "LinearSolver",
    "OpenFoamPreconditioner",
    "OpenFoamSolver",
    "Preconditioner",
]
