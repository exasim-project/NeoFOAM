# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the Ginkgo plugins: a ``solver Ginkgo`` block and Ginkgo's short names.

``as_ginkgo_json`` is checked at a few Ginkgo keys per block, and in full for one serial and
one distributed block. The controls stay as written: the NeoN mapper turns them into
Ginkgo's criteria, which ``test/solver/incompressibleFluidNeoN`` checks. A file value is
a word until a declared field types it, so an undeclared key reaches Ginkgo as the word
it was read as.
"""

from functools import reduce
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from linear_solvers._helpers import _blocks, _case_with_p, _saved_p, _slice, _solvers_of
from neofoam.linear_solvers.ginkgo.preconditioners import Multigrid
from neofoam.linear_solvers.ginkgo.solvers import Ginkgo

_NATIVE_BLOCKS = ["ConfigFile", "ConfigFileControls", "NativeCg", "NativeCriteria"]

_NAMED_BLOCKS = [
    ("CgIc", "Cg"),
    ("CgNone", "Cg"),
    ("CgMultigrid", "Cg"),
    ("CgMultigridTuned", "Cg"),
    ("CgIcExact", "Cg"),
    ("BicgIlu", "Bicg"),
    ("BicgstabJacobiBlocks", "Bicgstab"),
    ("GmresKrylov", "Gmres"),
    ("IrRelaxed", "Ir"),
    ("UnknownKeys", "Cg"),
]


def _to_ginkgo(name: str, distributed: bool = False) -> dict[str, Any]:
    """The Ginkgo config of one fixture block."""
    block = _solvers_of("ginkgo").validate_python(_blocks("ginkgoBlocks")[name])
    return block.as_ginkgo_json(distributed)  # type: ignore[no-any-return]


@pytest.mark.parametrize("name", _NATIVE_BLOCKS)
def test_native_block_selects_the_native_plugin(name: str) -> None:
    block = _solvers_of("ginkgo").validate_python(_blocks("ginkgoBlocks")[name])
    assert type(block) is Ginkgo


@pytest.mark.parametrize("name", ["GinkgoConfigFileAndType", "GinkgoConfigFileAndPreconditioner"])
def test_native_block_refuses_a_solver_beside_its_config_file(name: str) -> None:
    with pytest.raises(ValidationError, match="configFile defines the whole solver"):
        _solvers_of("ginkgo").validate_python(_blocks("misplacedConfigFiles")[name])


@pytest.mark.parametrize(("name", "plugin"), _NAMED_BLOCKS)
def test_named_block_selects_its_plugin(name: str, plugin: str) -> None:
    block = _solvers_of("ginkgo").validate_python(_blocks("ginkgoBlocks")[name])
    assert type(block).__name__ == plugin


@pytest.mark.parametrize("name", _NATIVE_BLOCKS)
def test_native_block_is_saved_as_it_was_read(name: str, tmp_path: Path) -> None:
    block = _blocks("ginkgoBlocks")[name]
    case = _case_with_p(tmp_path, block)
    assert _saved_p(_slice(f"RoundTrip{name}"), case) == block


@pytest.mark.parametrize(("name", "_plugin"), _NAMED_BLOCKS)
def test_named_block_is_saved_as_it_was_read(name: str, _plugin: str, tmp_path: Path) -> None:
    block = _blocks("ginkgoBlocks")[name]
    case = _case_with_p(tmp_path, block)
    assert _saved_p(_slice(f"RoundTrip{name}"), case) == block


@pytest.mark.parametrize(
    ("name", "distributed", "path", "expected"),
    [
        ("CgIc", False, "type", "solver::Cg"),
        ("CgIc", False, "solver", "Ginkgo"),
        ("CgIc", False, "relTol", 0.05),
        ("CgNone", False, "preconditioner", "none"),
        ("CgMultigrid", False, "preconditioner.type", "solver::Multigrid"),
        ("CgMultigrid", False, "preconditioner.min_coarse_rows", 64),
        ("CgMultigridTuned", False, "preconditioner.min_coarse_rows", 50),
        ("CgMultigridTuned", False, "preconditioner.max_levels", 8),
        ("CgMultigridTuned", False, "preconditioner.cycle", "f"),
        ("CgMultigridTuned", False, "preconditioner.pre_smoother.criteria.max_iters", 2),
        ("CgMultigridTuned", False, "preconditioner.coarsest_solver.criteria.max_iters", 12),
        ("CgMultigridTuned", False, "preconditioner.mg_level.max_iterations", 20),
        ("CgMultigridTuned", False, "preconditioner.mg_level.deterministic", True),
        ("CgIcExact", False, "preconditioner.factorization.type", "factorization::Ic"),
        ("CgIcExact", False, "preconditioner.factorization.algorithm", "syncfree"),
        ("BicgstabJacobiBlocks", False, "preconditioner.max_block_size", 4),
        ("BicgstabJacobiBlocks", True, "preconditioner.type", "preconditioner::Schwarz"),
        ("BicgstabJacobiBlocks", True, "preconditioner.local_solver.max_block_size", 4),
        ("CgMultigrid", True, "preconditioner.type", "solver::Multigrid"),
        (
            "CgMultigrid",
            True,
            "preconditioner.pre_smoother.preconditioner.type",
            "preconditioner::Schwarz",
        ),
        ("GmresKrylov", False, "krylov_dim", 40),
        ("GmresKrylov", False, "ortho_method", "cgs2"),
        ("IrRelaxed", False, "relaxation_factor", 0.8),
        ("IrRelaxed", False, "preconditioner.max_block_size", 1),
        ("UnknownKeys", False, "notModelled", "3"),
        ("UnknownKeys", False, "preconditioner.notAKey", "1"),
    ],
)
def test_option_lands_at_its_ginkgo_key(
    name: str, distributed: bool, path: str, expected: Any
) -> None:
    config = _to_ginkgo(name, distributed)
    assert reduce(lambda node, key: node[key], path.split("."), config) == expected


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("min_coarse_rows", 20),
        ("mg_level", {"type": "multigrid::Pgm", "max_iterations": 5}),
        ("pre_smoother", {"type": "solver::Ir"}),
        ("post_smoother", {"type": "solver::Ir"}),
    ],
)
def test_multigrid_option_under_its_ginkgo_name_wins(option: str, value: Any) -> None:
    """An option written under Ginkgo's name replaces the one derived for it."""
    assert Multigrid(**{option: value}).as_ginkgo_json(False)[option] == value


def test_ic_block_becomes_its_full_ginkgo_config() -> None:
    assert _to_ginkgo("CgIc") == {
        "solver": "Ginkgo",
        "type": "solver::Cg",
        "preconditioner": {
            "type": "preconditioner::Ic",
            "factorization": {"type": "factorization::ParIc"},
        },
        "tolerance": 1e-06,
        "relTol": 0.05,
        "maxIter": 1000,
    }


def test_distributed_ilu_block_becomes_its_full_ginkgo_config() -> None:
    assert _to_ginkgo("BicgIlu", distributed=True) == {
        "solver": "Ginkgo",
        "type": "solver::Bicg",
        "preconditioner": {
            "type": "preconditioner::Schwarz",
            "local_solver": {
                "type": "preconditioner::Ilu",
                "factorization": {"type": "factorization::ParIlu"},
            },
        },
        "tolerance": 1e-07,
    }


@pytest.mark.parametrize(
    ("solver", "default"),
    [("Cg", "none"), ("Bicg", "none"), ("Bicgstab", "none"), ("Gmres", "none"), ("Ir", "Jacobi")],
)
def test_missing_preconditioner_is_written_explicitly(solver: str, default: str) -> None:
    block = _solvers_of("ginkgo").validate_python({"solver": solver})
    assert block.model_dump(exclude_none=True) == {"solver": solver, "preconditioner": default}


@pytest.mark.parametrize(
    ("preconditioner", "plugin"),
    [("Ic", "str"), ("Sor", "str"), ({"type": "Ic"}, "Ic"), ({"type": "Multigrid"}, "Multigrid")],
)
def test_preconditioner_is_a_word_or_its_plugin(preconditioner: Any, plugin: str) -> None:
    block = {"solver": "Cg", "preconditioner": preconditioner}
    chosen = _solvers_of("ginkgo").validate_python(block).preconditioner
    assert type(chosen).__name__ == plugin


def test_native_block_is_the_last_arm_of_the_form() -> None:
    arms = _solvers_of("ginkgo").json_schema()["oneOf"]
    assert [arm["$ref"] for arm in arms][-1] == "#/$defs/Ginkgo"


@pytest.mark.parametrize(
    ("block", "pairing"),
    [
        ({"solver": "GAMG"}, ("Cg", "Multigrid")),
        ({"solver": "GAMG", "preconditioner": "DIC"}, ("Cg", "Ic")),
        ({"solver": "PCG", "preconditioner": "DIC"}, ("Cg", "Ic")),
        ({"solver": "PBiCGStab", "preconditioner": "DILU"}, ("Bicgstab", "Ilu")),
        ({"solver": "PBiCG", "preconditioner": "DILU"}, ("Bicg", "Ilu")),
        ({"solver": "smoothSolver", "smoother": "GaussSeidel"}, ("Ir", "Jacobi")),
        ({"solver": "PBiCGStab"}, ("Bicgstab", "none")),
        ({"solver": "PBiCG"}, ("Bicg", "none")),
    ],
)
def test_written_preconditioner_beats_the_default_of_an_equivalent_name(
    block: dict[str, Any], pairing: tuple[str, str]
) -> None:
    typed = _solvers_of("ginkgo").validate_python(block)
    # A default is the preconditioner's bare name; a written one is its plugin.
    chosen = getattr(typed.preconditioner, "type", typed.preconditioner)
    assert (type(typed).__name__, chosen) == pairing
