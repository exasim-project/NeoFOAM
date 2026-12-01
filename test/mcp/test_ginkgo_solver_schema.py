# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""An MCP client reads the Ginkgo solver plugins of a NeoN case's ``system/fvSolution``.

The schema is the one the server's ``config_schema`` tool returns, so a client sees the
Ginkgo short names and the multigrid options with the defaults NeoN runs when they are
unset. The Ginkgo plugins are the first arm of a block; the OpenFOAM ones follow.
"""

from typing import Any

import pytest

pytest.importorskip("fastmcp")

from neofoam.mcp.server import config_schema  # noqa: E402

_SOLVER = "incompressibleFluidNeoN"


def _fv_solution_schema() -> dict[str, Any]:
    """The schema of the PIMPLE slice of ``system/fvSolution``."""
    return config_schema("PimpleNeoN_fvSolution", solver=_SOLVER).json_schema  # type: ignore[no-any-return]


def test_config_schema_lists_the_solver_plugins_of_a_block() -> None:
    solvers = _fv_solution_schema()["properties"]["solvers"]["anyOf"][0]
    choices = solvers["additionalProperties"]["anyOf"][0]["discriminator"]["mapping"]
    assert set(choices) == {"Cg", "Bicg", "Bicgstab", "Gmres", "Ir", "Ginkgo"}


def test_config_schema_publishes_the_multigrid_options_with_their_defaults() -> None:
    options = _fv_solution_schema()["$defs"]["Multigrid"]["properties"]
    hints = {name: option.get("nfDefaultHint") for name, option in options.items()}
    assert hints == {
        "type": None,
        "nCellsInCoarsestLevel": 64,
        "max_levels": 10,
        "cycle": "v",
        "mid_case": "standalone",
        "default_initial_guess": "zero",
        "smoother": "Cg",
        "nPreSweeps": 1,
        "nPostSweeps": None,
        "smoother_iters": 1,
        "smoother_relax": 0.9,
        "coarsest_solver": "Cg",
        "nCoarsestSweeps": 8,
        "coarsening": None,
    }
