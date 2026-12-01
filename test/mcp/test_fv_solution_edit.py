# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""An MCP client edits the linear solvers of a NeoN case's ``system/fvSolution``.

The steps are the ones a client takes through the server's own tools: read the config
schema, load the case, change one block of ``solvers``, save. ``test/setup_pimple`` uses
OpenFOAM names and ``tutorials/pitzDaily`` groups its fields under pattern keys, so the
load also proves an existing file is accepted as written. The saved file is read back
with pybFoam, which returns every leaf as text, and with OpenFOAM's ``foamDictionary``,
which aborts on a file it cannot parse and resolves a field through a pattern key.

A pattern key is no key of ``solvers``: a declared field it matches loads from it
(``solvers.U`` of ``"(U|k|epsilon)"``), and the pattern key stays in the file on save.

A case that names both ``Final`` entries loads as the PIMPLE and as the SIMPLE slice. A
slice saved unedited changes nothing, so the client may send every slice back; two slices
that change ``solvers.p`` to different values are refused, not merged.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Any

import pybFoam as pyf
import pytest

pytest.importorskip("fastmcp")

from neofoam.io.strategies.openfoam_strategy import _to_python  # noqa: E402
from neofoam.mcp.server import config_schema, load_case, save_case  # noqa: E402

_SOLVER = "incompressibleFluidNeoN"
_SLICE = "pimple_neo_n_fv_solution"
_SOURCE_CASE = Path(__file__).parents[1] / "setup_pimple"
_PATTERN_KEYS_CASE = Path(__file__).parents[2] / "tutorials" / "pitzDaily"
_COUPLED_CASE = Path(__file__).parents[1] / "io" / "cases" / "coupled_velocity_solver"


def _on_disk(case: Path) -> dict[str, Any]:
    """``solvers`` of ``case`` as pybFoam reads the file."""
    return _to_python(pyf.dictionary.read(str(case / "system/fvSolution")))["solvers"]


def _solver_keys(case: Path) -> list[str]:
    """Every key of ``solvers`` in ``case`` as stored, pattern keys included."""
    solvers = pyf.dictionary.read(str(case / "system/fvSolution")).subDict("solvers")
    return [str(key) for key in solvers.keys()]


def _saved_solvers(case: Path, edits: dict[str, Any]) -> dict[str, Any]:
    """``solvers`` of ``case`` on disk after an MCP load, ``edits`` to one slice and its save."""
    fv_solution = load_case(str(case), solver=_SOLVER).values[_SLICE]
    fv_solution["solvers"].update(edits)
    save_case({_SLICE: fv_solution}, str(case), solver=_SOLVER)
    return _on_disk(case)


def _solver_schema() -> dict[str, Any]:
    """The schema of the ``solvers`` dictionary of the PIMPLE slice."""
    schema = config_schema("PimpleNeoN_fvSolution", solver=_SOLVER).json_schema
    return schema["properties"]["solvers"]["anyOf"][0]


@pytest.fixture
def case(tmp_path: Path) -> Path:
    return Path(shutil.copytree(_SOURCE_CASE, tmp_path / "case"))


@pytest.fixture
def pattern_keys_case(tmp_path: Path) -> Path:
    return Path(shutil.copytree(_PATTERN_KEYS_CASE, tmp_path / "case"))


def test_config_schema_requires_a_block_for_each_declared_field() -> None:
    assert sorted(_solver_schema()["required"]) == ["U", "UFinal", "p", "pFinal"]


def test_load_case_returns_the_existing_solver_blocks_as_written(case: Path) -> None:
    loaded = load_case(str(case), solver=_SOLVER)
    block = loaded.values[_SLICE]["solvers"]["p"]
    assert (block["solver"], block["preconditioner"], block["l1ScaledResidual"]) == (
        "PCG",
        "diagonal",
        "true",
    )
    assert loaded.warnings == []


@pytest.mark.parametrize(
    ("field", "edit", "written"),
    [
        (
            "p",
            {
                "solver": "Cg",
                "preconditioner": {"type": "Multigrid", "nCellsInCoarsestLevel": 20},
                "tolerance": 1e-08,
                "relTol": 0.01,
            },
            {
                "solver": "Cg",
                "preconditioner": {"type": "Multigrid", "nCellsInCoarsestLevel": "20"},
                "tolerance": "1e-08",
                "relTol": "0.01",
            },
        ),
        (
            "U",
            {"solver": "Bicgstab", "preconditioner": "Ilu", "relTol": 0.1},
            {"solver": "Bicgstab", "preconditioner": "Ilu", "relTol": "0.1"},
        ),
    ],
)
def test_save_case_writes_an_edited_solver_block(
    case: Path, field: str, edit: dict[str, Any], written: dict[str, Any]
) -> None:
    assert _saved_solvers(case, {field: edit})[field] == written


def test_save_case_leaves_the_unedited_solver_blocks_alone(case: Path) -> None:
    before = _on_disk(case)
    after = _saved_solvers(case, {"p": {"solver": "Cg", "preconditioner": {"type": "Ic"}}})
    assert {key: after[key] for key in ("pFinal", "U", "UFinal")} == {
        key: before[key] for key in ("pFinal", "U", "UFinal")
    }


def test_save_case_refuses_two_slices_that_disagree_on_a_block(case: Path) -> None:
    """The PIMPLE and the SIMPLE slice both edit ``solvers.p``: neither may win silently."""
    values = load_case(str(case), solver=_SOLVER).values
    values[_SLICE]["solvers"]["p"] = {"solver": "Cg", "preconditioner": {"type": "Ic"}}
    values["simple_neo_n_fv_solution"]["solvers"]["p"] = {"solver": "Bicgstab"}
    with pytest.raises(ValueError, match=r"change solvers\.p\.solver to different values"):
        save_case(values, str(case), solver=_SOLVER)


def test_load_case_reads_a_field_through_a_pattern_key(pattern_keys_case: Path) -> None:
    loaded = load_case(str(pattern_keys_case), solver=_SOLVER)
    block = loaded.values[_SLICE]["solvers"]["U"]
    assert (block["solver"], block["smoother"], loaded.warnings) == (
        "smoothSolver",
        "symGaussSeidel",
        [],
    )


_PATTERN_CASE_EDIT = {
    "solver": "Cg",
    "preconditioner": "Ic",
    "tolerance": 1e-07,
    "relTol": 0.01,
}


def test_save_case_keeps_the_pattern_keys_of_an_edited_case(pattern_keys_case: Path) -> None:
    before = _on_disk(pattern_keys_case)
    after = _saved_solvers(pattern_keys_case, {"p": _PATTERN_CASE_EDIT})
    assert _solver_keys(pattern_keys_case) == ["p", "pFinal", "(U|k|epsilon)", "(U|k|epsilon)Final"]
    assert after == {
        **before,
        "p": {"solver": "Cg", "preconditioner": "Ic", "tolerance": "1e-07", "relTol": "0.01"},
    }


@pytest.mark.parametrize(
    ("entry", "value"),
    [
        ("solvers/p/solver", "Cg"),
        ("solvers/U/solver", "smoothSolver"),
        ("solvers/epsilonFinal/relTol", "0"),
    ],
)
def test_openfoam_reads_an_edited_case_with_pattern_keys(
    pattern_keys_case: Path, entry: str, value: str
) -> None:
    """``foamDictionary`` resolves ``U`` and ``epsilonFinal`` through the quoted pattern keys."""
    _saved_solvers(pattern_keys_case, {"p": _PATTERN_CASE_EDIT})
    read = subprocess.run(
        ["foamDictionary", "system/fvSolution", "-entry", entry, "-value"],
        cwd=pattern_keys_case,
        capture_output=True,
        text=True,
        check=True,
    )
    assert read.stdout.strip() == value


def test_save_case_rejects_a_control_that_is_no_number_naming_the_field(case: Path) -> None:
    before = (case / "system/fvSolution").read_text()
    with pytest.raises(ValueError, match=r"(?s)solvers\.p\b.*tolerance"):
        _saved_solvers(case, {"p": {"solver": "Cg", "tolerance": "loose"}})
    assert (case / "system/fvSolution").read_text() == before


@pytest.mark.parametrize(
    ("field", "edit"),
    [
        ("p", {"solver": "Bicg", "preconditioner": "Multigrid"}),
        ("U", {"solver": "Gmres", "preconditioner": "Jacobi"}),
        ("U", {"solver": "Fgmres", "preconditioner": "Sor"}),
    ],
)
def test_save_case_writes_any_solver_choice(case: Path, field: str, edit: dict[str, Any]) -> None:
    """The slice does not judge a choice by field or pairing: the backend does when it runs."""
    assert _saved_solvers(case, {field: edit})[field] == edit


def test_save_case_leaves_a_coupled_block_alone_when_another_is_edited(tmp_path: Path) -> None:
    """A pybFoam solver keeps the component controls of a coupled ``U`` as the file has them."""
    case = Path(shutil.copytree(_COUPLED_CASE, tmp_path / "case"))
    before = _on_disk(case)
    fv_solution = load_case(str(case), solver="incompressibleFluid").values["pimple_fv_solution"]
    fv_solution["solvers"]["p"]["relTol"] = 0.01

    save_case({"pimple_fv_solution": fv_solution}, str(case), solver="incompressibleFluid")

    after = _on_disk(case)
    assert (after["p"]["relTol"], after["U"], after["UFinal"]) == (
        "0.01",
        before["U"],
        before["UFinal"],
    )
