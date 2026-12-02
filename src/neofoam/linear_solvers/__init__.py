# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Linear-solver and preconditioner plugins, one subpackage per backend.

Importing this package registers the Ginkgo and OpenFOAM plugins in :data:`SOLVERS` and
:data:`PRECONDITIONERS`, keyed ``<backend>.<name>``. The binding to
``system/fvSolution`` lives in :mod:`neofoam.foam.fv_configs`.
"""

# Imported for their registration of the plugins.
from neofoam.linear_solvers import ginkgo, openfoam  # noqa: F401
from neofoam.linear_solvers.base import (
    OPEN,
    PRECONDITIONERS,
    SOLVERS,
    Keyed,
    LinearSolverPlugin,
    MaxIter,
    MinIter,
    PreconditionerPlugin,
    RelTol,
    RunsOnGinkgo,
    Tolerance,
    find_plugin,
    key_of,
    linear_solver,
    plugin_key,
    preconditioner,
)

__all__ = [
    "OPEN",
    "PRECONDITIONERS",
    "SOLVERS",
    "Keyed",
    "LinearSolverPlugin",
    "MaxIter",
    "MinIter",
    "PreconditionerPlugin",
    "RelTol",
    "RunsOnGinkgo",
    "Tolerance",
    "find_plugin",
    "key_of",
    "linear_solver",
    "plugin_key",
    "preconditioner",
]
