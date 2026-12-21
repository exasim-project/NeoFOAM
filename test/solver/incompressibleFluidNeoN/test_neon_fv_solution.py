# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The NeoN ``fvSolution`` fill on the regex-keyed case: literal keys only.

NeoN looks a field up by its literal name, so the fill writes every entry the
selected slices declare under that name, resolved through pybFoam as OpenFOAM
resolves it. The case is ``_regex_case.regex_solver_keys_case``, where every
entry but the ``p`` solver is regex-keyed; the PIMPLE slice plus the kEpsilon slice
stand for a turbulent run. The fill and ``nfb.PimpleControl`` are pure functions of
dictionaries, so everything runs in-process without a mesh.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import neon._neon as nn  # NeoN Python bindings
import pytest

from neofoam import neofoam_bindings as nfb
from neofoam.foam import fvSolution
from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig
from neofoam.framework.model import Model
from neofoam.io import to_neon
from neofoam.solver.incompressibleFluidNeoN.models.boussinesq import BoussinesqFvSolution
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.neon_fv_solution import (
    declared_solvers,
    fill_fv_solution,
)
from neofoam.tooling.casebuild import patch
from neofoam.turbulence.models.kEpsilon import KEpsilonFvSolution
from solver.incompressibleFluidNeoN._regex_case import regex_solver_keys_case
from solver.incompressibleFluidNeoN.hotroom_cases import hotroom

_SLICES = [PimpleFvSolution, KEpsilonFvSolution]
_BUOYANT_SLICES = [PimpleFvSolution, BoussinesqFvSolution]
_UNSOLVED = ("p", "pFinal")


@pytest.fixture
def case_dir(tmp_path: Path) -> Path:
    """The regex-keyed cavity, built into ``tmp_path``."""
    return regex_solver_keys_case().build_at(tmp_path / "regexSolverKeys").path


def _keys(dictionary: Any) -> list[str]:
    """Every key of a NeoN dictionary, its sub-dictionaries' keys included."""
    keys = list(dictionary.keys())
    for key in dictionary.keys():
        if dictionary.isDict(key):
            keys.extend(_keys(dictionary.subDict(key)))
    return keys


def test_fill_writes_every_declared_solver_under_its_own_name(case_dir: Path) -> None:
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, _SLICES, case_dir)

    solvers = fv_solution.subDict("solvers")
    expected = ["U", "UFinal", "p", "pFinal", "epsilon", "epsilonFinal", "k", "kFinal"]
    assert declared_solvers(_SLICES) == expected
    assert all(solvers.contains(name) for name in expected), sorted(solvers.keys())
    # "(U|k|epsilon)" is PBiCGStab, ".*Final" PCG: each field got the block it matches.
    assert solvers.subDict("k").get_string("solver") == "PBiCGStab"
    assert solvers.subDict("kFinal").get_string("solver") == "PCG"


def test_fill_writes_no_quoted_key(case_dir: Path) -> None:
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, _SLICES, case_dir)

    assert not [key for key in _keys(fv_solution) if key.startswith('"')]


def test_fill_skips_a_field_no_slice_declares(case_dir: Path) -> None:
    """``"(U|k|epsilon)"`` covers k, but a laminar run declares no k: NeoN gets none.

    A C++ solve of such a field then fails with ``FvSolutionKeyNotFound``
    (``test/compatibility.cpp``), not with settings guessed from a pattern.
    """
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, [PimpleFvSolution], case_dir)

    assert not fv_solution.subDict("solvers").contains("k")


def test_fill_resolves_the_regex_relaxation_factors(case_dir: Path) -> None:
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, _SLICES, case_dir)

    equations = fv_solution.subDict("relaxationFactors").subDict("equations")
    # "(U|k|epsilon)" 0.7 gives k; the literal "UFinal 1" stays an int, as on disk.
    assert equations.get_double("k") == 0.7
    assert equations.get_int("UFinal") == 1
    fields = fv_solution.subDict("relaxationFactors").subDict("fields")
    assert fields.get_double("p") == 0.3


def test_regex_residual_control_ends_the_outer_loop_early(case_dir: Path) -> None:
    """``"(p|U)" { tolerance 1e-6; }`` converges the loop before ``nOuterCorrectors 3``.

    Residuals far below the tolerance converge on the second pass, which then runs
    as the final one; without the residuals the loop would run all three passes.
    """
    controls = PimpleAlgorithmConfig.load(case_dir=case_dir)
    fv_solution = to_neon(
        {"PIMPLE": {"nOuterCorrectors": controls.nOuterCorrectors}}, nn.Dictionary()
    )
    fill_fv_solution(fv_solution, [PimpleFvSolution], case_dir)
    control = nfb.PimpleControl(fv_solution)
    converged = {"U": (1e-3, 1e-9), "p": (1e-3, 1e-9)}

    passes = 0
    while control.loop(converged):
        passes += 1

    assert passes == 2


def test_fill_writes_an_open_solver_label_as_a_neon_int() -> None:
    """``nSweeps 2;`` reaches NeoN as the int pybFoam reads, not a guessed-back text."""
    case = Path(__file__).parent / "cases" / "typedSolverEntries"
    sub = Model("TypedSolverEntries").config(fvSolution)
    sub.add("U")
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, [sub], case)

    assert fv_solution.subDict("solvers").subDict("U").get_int("nSweeps") == 2


@pytest.fixture
def buoyant_case_dir(tmp_path: Path) -> Path:
    """The laminar hotRoom with regex keys for the factors and residuals of T and p_rgh.

    Its ``solvers`` hold ``p_rgh`` and ``"(U|T|k|epsilon|R)"``, and no ``p``.
    """
    case = hotroom("hotRoomLaminar") | patch(
        "system/fvSolution",
        {
            'relaxationFactors.equations."(U|T|k|epsilon|R)"': 0.9,
            "relaxationFactors.fields": {'"p_rgh.*"': 0.7},
            "PIMPLE.residualControl": {'"(T|p_rgh)"': {"tolerance": 1e-6, "relTol": 0}},
        },
    )
    return case.build_at(tmp_path / "hotRoom").path


def test_fill_resolves_the_regex_keys_of_a_buoyant_run(buoyant_case_dir: Path) -> None:
    """The energy and ``p_rgh`` equations find every setting under their own name."""
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, _BUOYANT_SLICES, buoyant_case_dir, _UNSOLVED)

    solvers = fv_solution.subDict("solvers")
    assert solvers.subDict("T").get_string("solver") == "PBiCGStab"
    assert solvers.subDict("p_rgh").get_string("solver") == "PCG"
    factors = fv_solution.subDict("relaxationFactors")
    assert factors.subDict("equations").get_double("T") == 0.9
    assert factors.subDict("fields").get_double("p_rghFinal") == 0.7
    residuals = fv_solution.subDict("PIMPLE").subDict("residualControl")
    assert residuals.contains("T")
    assert residuals.contains("p_rgh")


def test_fill_requires_the_solver_of_a_field_the_run_solves(buoyant_case_dir: Path) -> None:
    """Only a buoyant run may leave ``p`` out: without ``unsolved`` the fill names it."""
    with pytest.raises(nfb.FvSolutionKeyNotFound, match="No entry for field 'p'"):
        fill_fv_solution(nn.Dictionary(), _BUOYANT_SLICES, buoyant_case_dir)


def test_field_without_solver_entry_reports_field_and_available_keys(tmp_path: Path) -> None:
    case = (
        regex_solver_keys_case() | patch("system/fvSolution", remove=['solvers."(U|k|epsilon)"'])
    ).build_at(tmp_path / "missingSolverKey")

    with pytest.raises(nfb.FvSolutionKeyNotFound) as error:
        fill_fv_solution(nn.Dictionary(), _SLICES, case.path)

    assert str(error.value) == (
        "No entry for field 'U' in system/fvSolution/solvers; available keys: \".*Final\", p"
    )


def test_fill_ignores_a_relaxationfactors_that_is_no_dictionary(tmp_path: Path) -> None:
    """``relaxationFactors 0.7;`` relaxes nothing, as in OpenFOAM, and does not stop the run."""
    case = (
        regex_solver_keys_case()
        | patch("system/fvSolution", remove=["relaxationFactors"])
        | patch("system/fvSolution", relaxationFactors=0.7)
    )
    fv_solution = nn.Dictionary()

    fill_fv_solution(fv_solution, _SLICES, case.build_at(tmp_path / "malformed").path)

    assert fv_solution.contains("solvers")
    assert not fv_solution.contains("relaxationFactors")
