# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the OpenFOAM solver and preconditioner plugins."""

from pathlib import Path
from typing import Any

import pytest

from linear_solvers._helpers import _blocks, _case_with_p, _family_union, _saved_p, _slice
from neofoam.foam import openfoamFvSolution
from neofoam.linear_solvers import OpenFoamSolver


def _definition(name: str) -> dict[str, Any]:
    """The schema of one plugin as a solver block publishes it."""
    definitions: dict[str, Any] = _family_union(OpenFoamSolver).json_schema()["$defs"]
    if name in definitions:
        return definitions[name]
    # The only preconditioner with options is published inside each Krylov solver.
    arms = definitions["FoamPCG"]["properties"]["preconditioner"]["anyOf"]
    return next(arm for arm in arms if arm.get("type") != "string")


@pytest.mark.parametrize(
    ("name", "plugin"),
    [
        ("PcgDic", "FoamPCG"),
        ("PcgNestedGamg", "FoamPCG"),
        ("GamgUnmodelledKey", "FoamGAMG"),
        ("SmoothSolver", "FoamSmoothSolver"),
    ],
)
def test_block_selects_its_plugin(name: str, plugin: str) -> None:
    block = _family_union(OpenFoamSolver).validate_python(_blocks("openfoamBlocks")[name])
    assert type(block).__name__ == plugin


@pytest.mark.parametrize(
    "name",
    [
        "PcgDic",
        "PcgNestedGamg",
        "GamgUnmodelledKey",
        "SmoothSolver",
        "LibrarySolver",
        "UnknownPreconditioner",
        "SmootherDictionary",
        "MismatchedPreconditioner",
    ],
)
def test_block_is_saved_as_it_was_read(name: str, tmp_path: Path) -> None:
    block = _blocks("openfoamBlocks")[name]
    case = _case_with_p(tmp_path, block)
    assert _saved_p(_slice(f"FoamRoundTrip{name}", openfoamFvSolution), case) == block


@pytest.mark.parametrize(
    ("solver", "preconditioner"),
    [("PBiCG", "DIC"), ("PCG", "DILU"), ("PPCR", "distributedDILU"), ("PCG", "mine")],
)
def test_any_preconditioner_name_is_kept_as_written(solver: str, preconditioner: str) -> None:
    """OpenFOAM is the judge of the pairing and of a name from a library."""
    block = {"solver": solver, "preconditioner": preconditioner}
    assert _family_union(OpenFoamSolver).validate_python(block).preconditioner == preconditioner


def test_gamg_preconditioner_dictionary_is_its_plugin() -> None:
    block = _blocks("openfoamBlocks")["PcgNestedGamg"]
    preconditioner = _family_union(OpenFoamSolver).validate_python(block).preconditioner
    assert type(preconditioner).__name__ == "FoamGAMGPreconditioner"


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("nCellsInCoarsestLevel", {"nfGroup": "Agglomeration", "nfDefaultHint": 10}),
        ("agglomerator", {"nfGroup": "Agglomeration", "nfDefaultHint": "faceAreaPair"}),
        ("mergeLevels", {"nfGroup": "Agglomeration", "nfDefaultHint": 1}),
        ("cacheAgglomeration", {"nfGroup": "Agglomeration", "nfDefaultHint": "true"}),
        ("nPreSweeps", {"nfGroup": "Sweeps", "nfDefaultHint": 0}),
        ("preSweepsLevelMultiplier", {"nfGroup": "Sweeps", "nfDefaultHint": 1}),
        ("maxPreSweeps", {"nfGroup": "Sweeps", "nfDefaultHint": 4}),
        ("nPostSweeps", {"nfGroup": "Sweeps", "nfDefaultHint": 2}),
        ("postSweepsLevelMultiplier", {"nfGroup": "Sweeps", "nfDefaultHint": 1}),
        ("maxPostSweeps", {"nfGroup": "Sweeps", "nfDefaultHint": 4}),
        ("nFinestSweeps", {"nfGroup": "Sweeps", "nfDefaultHint": 2}),
        ("interpolateCorrection", {"nfGroup": "Correction", "nfDefaultHint": "false"}),
        ("scaleCorrection", {"nfGroup": "Correction"}),
        ("directSolveCoarsest", {"nfGroup": "Correction", "nfDefaultHint": "false"}),
    ],
)
@pytest.mark.parametrize("definition", ["FoamGAMG", "FoamGAMGPreconditioner"])
def test_gamg_option_is_advanced_with_its_openfoam_default(
    definition: str, option: str, expected: dict[str, Any]
) -> None:
    prop = _definition(definition)["properties"][option]
    assert {key: value for key, value in prop.items() if key.startswith("nf")} == {
        "nfLevel": "advanced",
        **expected,
    }


@pytest.mark.parametrize(
    ("control", "default"),
    [("tolerance", 1e-06), ("relTol", 0), ("maxIter", 1000), ("minIter", 0)],
)
@pytest.mark.parametrize("definition", ["FoamPCG", "FoamSmoothSolver", "FoamGAMG"])
def test_solver_control_names_its_openfoam_default(
    definition: str, control: str, default: float
) -> None:
    """The values ``lduMatrix::solver::readControls`` uses for an absent key."""
    prop = _family_union(OpenFoamSolver).json_schema()["$defs"][definition]["properties"][control]
    assert prop["nfDefaultHint"] == default


@pytest.mark.parametrize(
    ("option", "expected"),
    [
        ("smoother", {"nfGroup": "Smoothing"}),
        ("tolerance", {"nfGroup": "Convergence"}),
        ("relTol", {"nfGroup": "Convergence"}),
        ("maxIter", {"nfGroup": "Convergence"}),
        ("minIter", {"nfGroup": "Convergence"}),
        ("nVcycles", {"nfGroup": "Convergence", "nfDefaultHint": 2}),
    ],
)
def test_gamg_preconditioner_option_is_advanced(option: str, expected: dict[str, Any]) -> None:
    prop = _definition("FoamGAMGPreconditioner")["properties"][option]
    assert {key: value for key, value in prop.items() if key.startswith("nf")} == {
        "nfLevel": "advanced",
        **expected,
    }


def _as_ginkgo(file: str, name: str) -> Any:
    """The Ginkgo plugin NeoN runs one fixture block as."""
    return _family_union(OpenFoamSolver).validate_python(_blocks(file)[name]).as_ginkgo()


@pytest.mark.parametrize(
    ("file", "name", "pairing"),
    [
        ("legacyBlocks", "PCG", ("Cg", "Ic")),
        ("legacyBlocks", "PCGL1On", ("Cg", "Jacobi")),
        ("legacyBlocks", "PCGNone", ("Cg", "none")),
        ("legacyBlocks", "PCGWithGAMG", ("Cg", "Multigrid")),
        ("legacyBlocks", "PBiCG", ("Bicg", "Ilu")),
        ("legacyBlocks", "PBiCGStab", ("Bicgstab", "Jacobi")),
        ("legacyBlocks", "PBiCGStabWithGAMG", ("Bicgstab", "Multigrid")),
        ("legacyBlocks", "smoothSolver", ("Ir", "Jacobi")),
        ("legacyBlocks", "smoothSolverDILU", ("Ir", "Ilu")),
        ("legacyBlocks", "GAMG", ("Cg", "Multigrid")),
        ("openfoamBlocks", "GamgUnmodelledKey", ("Cg", "Multigrid")),
    ],
)
def test_block_runs_on_neon_as_its_ginkgo_plugin(
    file: str, name: str, pairing: tuple[str, str]
) -> None:
    block = _as_ginkgo(file, name)
    preconditioner = getattr(block.preconditioner, "type", block.preconditioner)
    assert (type(block).__name__, preconditioner) == pairing


@pytest.mark.parametrize(
    ("file", "name"),
    [
        ("openfoamBlocks", "PcgNestedGamg"),
        ("openfoamBlocks", "UnknownPreconditioner"),
        ("unjudgedBlocks", "PCGFdic"),
        ("unjudgedBlocks", "UnmappedSolver"),
    ],
)
def test_block_without_a_ginkgo_counterpart_is_left_to_the_mapper(file: str, name: str) -> None:
    assert _as_ginkgo(file, name) is None


@pytest.mark.parametrize(
    ("name", "option", "expected"),
    [
        ("GAMG", "nCellsInCoarsestLevel", 10),
        ("GAMG", "nPreSweeps", 2),
        ("GAMGAdvancedKeys", "max_levels", None),
        ("GAMGAdvancedKeys", "cycle", None),
    ],
)
def test_gamg_option_reaches_the_multigrid(name: str, option: str, expected: Any) -> None:
    """Only the options the mapper reads; it drops the other keys of a GAMG block."""
    assert getattr(_as_ginkgo("legacyBlocks", name).preconditioner, option) == expected


def test_gamg_block_becomes_the_full_ginkgo_multigrid() -> None:
    jacobi = {"type": "preconditioner::Jacobi", "max_block_size": 1}
    assert _as_ginkgo("legacyBlocks", "GAMG").to_ginkgo(False) == {
        "solver": "Ginkgo",
        "type": "solver::Cg",
        "preconditioner": {
            "type": "solver::Multigrid",
            "min_coarse_rows": 10,
            "max_levels": 10,
            "cycle": "v",
            "default_initial_guess": "zero",
            "mg_level": {"type": "multigrid::Pgm"},
            "pre_smoother": {
                "type": "solver::Cg",
                "preconditioner": jacobi,
                "criteria": {"type": "Iteration", "max_iters": 2},
            },
            "coarsest_solver": {
                "type": "solver::Cg",
                "preconditioner": jacobi,
                "criteria": {"type": "Iteration", "max_iters": 8},
            },
            "criteria": {"type": "Iteration", "max_iters": 1},
        },
        "tolerance": 1e-06,
    }
