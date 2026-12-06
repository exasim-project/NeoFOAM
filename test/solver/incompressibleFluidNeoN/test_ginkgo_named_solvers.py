# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""How an ``fvSolution`` block under its Ginkgo names becomes what NeoN runs.

The typed ``fvSolution`` writes ``solver Cg; preconditioner { type Multigrid; ... }``;
``build_neon_solver_settings`` replaces such a block by its plugin's ``as_ginkgo_json`` and
lets the NeoN mapper finish it, as it maps the OpenFOAM-named blocks. The blocks are
built with the NeoN API, as the OpenFOAM conversion delivers them, and converted
in-process because the conversion is a pure function of a ``NeoN::Dictionary``. A plugin
registered here is removed again in its test, as the registry is global.

The switches are words, as the OpenFOAM conversion delivers them; a declared switch
reaches NeoN as a bool, which NeoN's Ginkgo parser passes on (NeoN #753).

The runs are on
``CASES["setup_pimple"]`` with its ``solvers`` replaced. Every entry maps to a different
pairing, so the residual report shows which entry each solve used; the OpenFOAM-named
``pFinal`` shows that both spellings run side by side. The pressure solves of
``_CONFIG_FILE_CASE`` read their solver from a ``configFile`` under ``system/``: the
OpenFOAM tokenizer splits its path at '/', so it reaches the conversion as a token list.
"""

import os
from functools import reduce
from pathlib import Path
from typing import Annotated, Any, Literal, Optional

import neon._neon as nn  # NeoN Python bindings
import pytest
from _cases.cpp import CASES
from _helpers import Run
from _helpers import run as run_case
from _solver_cases import solve_neon_case

from neofoam.linear_solvers import (
    OPEN,
    PRECONDITIONERS,
    SOLVERS,
    LinearSolverPlugin,
    PreconditionerPlugin,
    key_of,
    linear_solver,
    preconditioner,
)
from neofoam.linear_solvers.ginkgo.neon import (
    _read_block,
    build_neon_solver_settings,
)
from neofoam.linear_solvers.ginkgo.preconditioners import (
    GinkgoBackend,
    GinkgoPreconditionerField,
    PreconditionerType,
    ginkgo_config,
)
from neofoam.linear_solvers.ginkgo.solvers import solver_config
from neofoam.tooling.casebuild import block_mesh, patch, write

_CONTROLS = {"tolerance": 1e-06, "relTol": 0.05, "maxIter": 250}


def _dictionary(values: dict[str, Any]) -> Any:
    """A NeoN dictionary holding ``values``, nested dictionaries included."""
    node = nn.Dictionary()
    inserters = {str: node.insert_string, int: node.insert_int, float: node.insert_double}
    for key, value in values.items():
        if isinstance(value, dict):
            node.insert_dict(key, _dictionary(value))
        else:
            inserters[type(value)](key, value)
    return node


def _converted(solvers: dict[str, Any], fields: tuple[str, ...] = ("p",)) -> dict[str, Any]:
    """A ``solvers`` dictionary after the run-start conversion, as plain values."""
    neon_solvers = _dictionary(solvers)
    build_neon_solver_settings(neon_solvers, fields)
    return _read_block(neon_solvers)


def _at(settings: dict[str, Any], path: str) -> Any:
    """The value at a dotted ``path``, ``None`` when it is absent."""
    return reduce(lambda node, key: node.get(key) if node else None, path.split("."), settings)


class _Sor(PreconditionerPlugin):
    """A preconditioner plugin of this test module."""

    model_config = OPEN

    type: Annotated[Literal["Sor"], PreconditionerType] = "Sor"
    backend: GinkgoBackend = "ginkgo"
    relaxation_factor: Optional[float] = None

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        return ginkgo_config(self, distributed)


class _Fcg(LinearSolverPlugin):
    """A solver plugin of this test module."""

    model_config = OPEN

    solver: Literal["Fcg"] = "Fcg"
    backend: GinkgoBackend = "ginkgo"
    preconditioner: GinkgoPreconditionerField = "none"

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        return solver_config(self, distributed)


@pytest.mark.parametrize(
    ("block", "path", "expected"),
    [
        ({"solver": "Cg", "preconditioner": "Ic"}, "type", "solver::Cg"),
        ({"solver": "Cg", "preconditioner": "Ic"}, "preconditioner.type", "preconditioner::Ic"),
        ({"solver": "Cg", "preconditioner": "Multigrid"}, "reportName", "Multigrid+Cg"),
        ({"solver": "Bicg", "preconditioner": "Ilu"}, "reportName", "Ilu+Bicg"),
        ({"solver": "Bicgstab", "preconditioner": "Jacobi"}, "reportName", "Jacobi+Bicgstab"),
        ({"solver": "Gmres", "preconditioner": "Ic"}, "type", "solver::Gmres"),
        ({"solver": "Ir", "preconditioner": "Jacobi"}, "type", "solver::Ir"),
        ({"solver": "Cg", "preconditioner": "none"}, "preconditioner", None),
        ({"solver": "Cg", "preconditioner": "Ic"}, "criteria.absolute_residual_norm", 1e-06),
        ({"solver": "Cg", "preconditioner": "Ic"}, "criteria.initial_residual_norm", 0.05),
        ({"solver": "Cg", "preconditioner": "Ic"}, "criteria.iteration", 250),
        ({"solver": "Cg", "preconditioner": "Ic"}, "l1ScaledResidual", True),
        (
            {"solver": "Cg", "preconditioner": {"type": "Multigrid", "nCellsInCoarsestLevel": 17}},
            "preconditioner.min_coarse_rows",
            17,
        ),
        (
            {"solver": "Cg", "preconditioner": {"type": "Multigrid", "max_levels": 8}},
            "preconditioner.max_levels",
            8,
        ),
        (
            {"solver": "Bicgstab", "preconditioner": {"type": "Jacobi", "max_block_size": 4}},
            "preconditioner.max_block_size",
            4,
        ),
        ({"solver": "Gmres", "preconditioner": "Ic", "krylov_dim": 40}, "krylov_dim", 40),
        ({"solver": "Gmres", "preconditioner": "Ic", "notModelled": 3}, "notModelled", 3),
        (
            {"solver": "Ir", "preconditioner": "Jacobi", "relaxation_factor": 0.8},
            "relaxation_factor",
            0.8,
        ),
        (
            {"solver": "Ir", "preconditioner": "Jacobi", "relaxation_factor": 1},
            "relaxation_factor",
            1.0,
        ),
        # A word no Ginkgo plugin holds is left to the mapper, which knows DIC.
        ({"solver": "Cg", "preconditioner": "DIC"}, "reportName", "Ic+Cg"),
        (
            {"solver": "Ginkgo", "type": "solver::Bicgstab", "preconditioner": "DILU"},
            "reportName",
            "Ilu+Bicgstab",
        ),
        (
            {
                "solver": "Ginkgo",
                "type": "solver::Cg",
                "preconditioner": {"type": "preconditioner::Jacobi", "max_block_size": 2},
            },
            "preconditioner.max_block_size",
            2,
        ),
    ],
)
def test_block_reaches_neon_as_its_ginkgo_setting(
    block: dict[str, Any], path: str, expected: Any
) -> None:
    settings = _converted({"p": {**_CONTROLS, **block}})
    value = _at(settings["p"], path)
    assert (value, type(value)) == (expected, type(expected))


# NeoN holds literal keys: the fill writes the block a pattern key ("p.*") covers
# under the field's own name (pFinal), so every field is looked up literally.
@pytest.mark.parametrize("field", ["U", "p", "pFinal"])
def test_openfoam_block_keeps_dic_on_any_field(field: str) -> None:
    settings = _converted(
        {field: {**_CONTROLS, "solver": "PCG", "preconditioner": "DIC"}}, (field,)
    )
    assert settings[field]["reportName"] == "Ic+Cg"


@pytest.mark.parametrize(
    ("block", "fields", "path", "expected"),
    [
        ({"solver": "PCG", "preconditioner": "DIC"}, ("p", "U"), "reportName", "Ic+Cg"),
        ({"solver": "Bicgstab", "preconditioner": "Ilu"}, ("U", "k"), "criteria.iteration", 250),
    ],
)
def test_pattern_key_shared_by_fields_is_converted_once(
    block: dict[str, Any], fields: tuple[str, ...], path: str, expected: Any
) -> None:
    # The fill gives every field the pattern key "(a|b)" covers its own copy of the block.
    settings = _converted({field: {**_CONTROLS, **block} for field in fields}, fields)
    assert [_at(settings[field], path) for field in fields] == [expected] * len(fields)


def test_named_multigrid_equals_its_openfoam_spelling() -> None:
    named = _converted({"p": {**_CONTROLS, "solver": "Cg", "preconditioner": "Multigrid"}})
    assert named == _converted({"p": {**_CONTROLS, "solver": "PCG", "preconditioner": "GAMG"}})


@pytest.mark.parametrize(
    ("block", "path"),
    [
        ({"solver": "Gmres", "preconditioner": "Ic", "flexible": "yes"}, "flexible"),
        (
            {
                "solver": "Cg",
                "preconditioner": {"type": "Multigrid", "coarsening": {"deterministic": "true"}},
            },
            "preconditioner.mg_level.deterministic",
        ),
        (
            {
                "solver": "Cg",
                "preconditioner": {
                    "type": "Ic",
                    "factorization": {"type": "ParIc", "skip_sorting": "true"},
                },
            },
            "preconditioner.factorization.skip_sorting",
        ),
        (
            {"solver": "Cg", "preconditioner": {"type": "Jacobi", "skip_sorting": "true"}},
            "preconditioner.skip_sorting",
        ),
    ],
)
def test_switch_reaches_neon_as_a_bool(block: dict[str, Any], path: str) -> None:
    """At the solver level as in a preconditioner: no part of the config goes to a file."""
    settings = _converted({"p": {**_CONTROLS, **block}})
    assert _at(settings["p"], path) is True


def test_switch_keeps_the_preconditioner_in_the_report() -> None:
    jacobi = {"type": "Jacobi", "skip_sorting": "true"}
    settings = _converted({"p": {**_CONTROLS, "solver": "Bicgstab", "preconditioner": jacobi}})
    assert settings["p"]["reportName"] == "Jacobi+Bicgstab"


@pytest.mark.parametrize(
    "block",
    [
        {"solver": "GAMG", "configFile": "p.json"},
        {"solver": "Cg", "preconditioner": "Ic", "configFile": "p.json"},
        {"solver": "Ginkgo", "type": "solver::Cg", "configFile": "p.json"},
    ],
)
def test_block_reading_a_config_file_it_does_not_run_is_refused(block: dict[str, Any]) -> None:
    """The mapper would run the file in place of the solver the block names."""
    with pytest.raises(ValueError, match="configFile"):
        _converted({"p": {**_CONTROLS, **block}})


def test_plugins_of_another_module_reach_the_neon_dictionary() -> None:
    preconditioner(_Sor)
    linear_solver(_Fcg)
    try:
        sor = {"type": "Sor", "relaxation_factor": 0.5}
        settings = _converted({"p": {**_CONTROLS, "solver": "Fcg", "preconditioner": sor}})
    finally:
        del SOLVERS[key_of(_Fcg, "solver")]
        del PRECONDITIONERS[key_of(_Sor, "type")]
    assert (settings["p"]["type"], settings["p"]["preconditioner"]) == (
        "solver::Fcg",
        {"type": "preconditioner::Sor", "relaxation_factor": 0.5},
    )


_RUN_CONTROLS = {"tolerance": 1e-08, "relTol": 0.01}


@pytest.mark.slow
def solve_named_pairing() -> Run:
    # Preserve the Ic pairing under test. Reference Ginkgo traps in ParIc setup.
    os.environ["FOAM_SIGFPE"] = "false"
    return solve_neon_case()


@pytest.mark.parametrize(
    ("solvers", "reports"),
    [
        pytest.param(
            {
                "p": {
                    "solver": "Cg",
                    "preconditioner": {"type": "Multigrid", "nCellsInCoarsestLevel": 20},
                },
                "pFinal": {"solver": "PCG", "preconditioner": "DIC"},
                "U": {"solver": "Bicgstab", "preconditioner": "Ilu"},
                "UFinal": {"solver": "Ir", "preconditioner": "Jacobi"},
            },
            (
                "Multigrid+Cg:  Solving for p",
                "Ic+Cg:  Solving for p",
                "Ilu+Bicgstab:  Solving for Ux",
                "Jacobi+Ir:  Solving for Ux",
            ),
            id="named",
        ),
        # Every entry sets a switch, ``U`` one of the solver itself: NeoN passes each to Ginkgo.
        pytest.param(
            {
                "p": {
                    "solver": "Cg",
                    "preconditioner": {
                        "type": "Multigrid",
                        "nPostSweeps": 2,
                        "coarsening": {"deterministic": "yes"},
                    },
                },
                "pFinal": {
                    "solver": "Cg",
                    "preconditioner": {
                        "type": "Ic",
                        "factorization": {"type": "ParIc", "skip_sorting": "no"},
                    },
                },
                "U": {
                    "solver": "Gmres",
                    "flexible": "yes",
                    "preconditioner": {"type": "Jacobi", "aggregate_l1": "yes"},
                },
                "UFinal": {
                    "solver": "Bicgstab",
                    "preconditioner": {
                        "type": "Ilu",
                        "factorization": {"type": "ParIlu", "skip_sorting": "no"},
                    },
                },
            },
            (
                "Multigrid+Cg:  Solving for p",
                "Ic+Cg:  Solving for p",
                "Jacobi+Gmres:  Solving for Ux",
                "Ilu+Bicgstab:  Solving for Ux",
            ),
            id="switches",
        ),
    ],
)
def test_named_solvers_run_with_their_ginkgo_pairing(
    solvers: dict[str, dict[str, Any]], reports: tuple[str, ...], tmp_path: Path
) -> None:
    blocks = {field: {**block, **_RUN_CONTROLS} for field, block in solvers.items()}
    case = (
        CASES["setup_pimple"]
        | patch("system/fvSolution", remove=["solvers"])
        | patch("system/fvSolution", solvers=blocks)
        | patch("system/controlDict", endTime=0.01)
        | block_mesh()
    ).build_at(tmp_path / "case")

    neon = run_case(case, solve_named_pairing)

    for report in reports:
        assert report in neon.log()


#: The pressure solves' Ginkgo solver, read from ``system/pressure.json``.
_CONFIG_FILE_SOLVER = {
    "solver": "Ginkgo",
    "configFile": "system/pressure.json",
    "tolerance": 1e-13,
    "relTol": 1e-13,
    "maxIter": 5000,
    "l1ScaledResidual": True,
}
_CONFIG_FILE_CASE = (
    CASES["setup_pimple"]
    | patch(
        "system/fvSolution",
        {"solvers.p": _CONFIG_FILE_SOLVER, "solvers.pFinal": _CONFIG_FILE_SOLVER},
    )
    | write(
        "system/pressure.json",
        {
            "type": "solver::Cg",
            "preconditioner": {"type": "preconditioner::Jacobi", "max_block_size": 1},
            "criteria": {"initial_residual_norm": 1e-05},
        },
    )
)


@pytest.mark.slow
def test_config_file_under_system_runs_the_pressure_solves(tmp_path: Path) -> None:
    """``configFile system/pressure.json;`` reaches NeoN as a token list split at '/'."""
    case = (_CONFIG_FILE_CASE | patch("system/controlDict", endTime=0.01) | block_mesh()).build_at(
        tmp_path / "case"
    )

    neon = run_case(case, solve_neon_case)

    assert "configFile:  Solving for p" in neon.log()
