# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""How a field name is resolved against ``system/fvSolution`` entries.

NeoN holds literal keys only: an OpenFOAM regex keyword is resolved by the fill
(``neon_fv_solution.fill_fv_solution``), which writes the block a regex key covers
under each declared field's own name. ``build_neon_solver_settings`` then converts
each field's entry into its Ginkgo form in place — a block the regex shares must
come out converted once per field (the conversion consumes ``maxIter``).
``lookup_field_relaxation`` reads the pressure under-relaxation factor from
``relaxationFactors.fields`` only.

All are pure functions of dictionaries, so they run in-process. The regex tests
fill from ``cases/regexSolverKeys`` (its on-disk behaviour
``test_regex_fvsolution_keys`` covers with a real run); the others build the
dictionary with the NeoN API.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import neon._neon as nn  # NeoN Python bindings
import pytest

from neofoam import neofoam_bindings as nfb  # NeoFOAM Python bindings
from neofoam.linear_solvers.ginkgo.neon import build_neon_solver_settings
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleNeoNFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.neon_fv_solution import fill_fv_solution
from neofoam.tooling.casebuild import patch
from neofoam.turbulence.models.kEpsilon import KEpsilonFvSolution
from solver.incompressibleFluidNeoN._regex_case import regex_solver_keys_case

# The committed case's ``maxIter 1000`` is also the count the conversion inserts by
# default, so a re-converted entry would be indistinguishable; 250 keeps it visible.
_REGEX_MAX_ITER = 250

_REGEX_FIELDS = ("U", "k", "epsilon")


@pytest.fixture
def regex_solvers(tmp_path: Path) -> Any:
    """The NeoN ``solvers`` of ``cases/regexSolverKeys``, filled for a kEpsilon PIMPLE run.

    The regex block's ``maxIter`` is set to ``_REGEX_MAX_ITER`` through the case's own
    writer, so a re-converted entry stays visible.
    """
    case = (
        regex_solver_keys_case()
        | patch("system/fvSolution", {'solvers."(U|k|epsilon)".maxIter': _REGEX_MAX_ITER})
    ).build_at(tmp_path / "regexSolverKeys")
    fv_solution = nn.Dictionary()
    fill_fv_solution(fv_solution, [PimpleNeoNFvSolution, KEpsilonFvSolution], case.path)
    return fv_solution.subDict("solvers")


def _solver_entry(solver: str, preconditioner: str, max_iter: int) -> Any:
    """One ``solvers`` sub-entry as the OpenFOAM->NeoN conversion delivers it."""
    entry = nn.Dictionary()
    entry.insert_string("solver", solver)
    entry.insert_string("preconditioner", preconditioner)
    entry.insert_double("tolerance", 1e-13)
    entry.insert_double("relTol", 1e-13)
    entry.insert_int("maxIter", max_iter)
    return entry


def _fv_solution_with_relaxation() -> Any:
    """``relaxationFactors`` of ``cases/regexSolverKeys``: equations and fields."""
    equations = nn.Dictionary()
    equations.insert_double("U", 0.7)
    equations.insert_int("UFinal", 1)

    fields = nn.Dictionary()
    fields.insert_double("p", 0.3)
    fields.insert_int("pFinal", 1)

    relaxation_factors = nn.Dictionary()
    relaxation_factors.insert_dict("equations", equations)
    relaxation_factors.insert_dict("fields", fields)

    fv_solution = nn.Dictionary()
    fv_solution.insert_dict("relaxationFactors", relaxation_factors)
    return fv_solution


@pytest.mark.parametrize("field", _REGEX_FIELDS)
def test_regex_solver_key_resolves_for_every_field_it_covers(
    field: str, regex_solvers: Any
) -> None:
    """Each field the pattern names gets that entry, converted; ``reportName`` says which."""
    build_neon_solver_settings(regex_solvers, _REGEX_FIELDS)

    assert regex_solvers.subDict(field).get_string("reportName") == "Ilu+Bicgstab"


def test_literal_solver_entry_is_untouched_by_a_regex_field(regex_solvers: Any) -> None:
    """Converting the entry U resolves to leaves the literal p entry alone."""
    build_neon_solver_settings(regex_solvers, ("U",))

    assert regex_solvers.subDict("p").get_string("solver") == "PCG"
    assert not regex_solvers.subDict("p").contains("reportName")


def _smooth_solver_entry(**extra: object) -> Any:
    """A tutorial ``smoothSolver`` entry: a smoother, no explicit preconditioner."""
    entry = nn.Dictionary()
    entry.insert_string("solver", "smoothSolver")
    entry.insert_string("smoother", "GaussSeidel")
    entry.insert_double("tolerance", 1e-8)
    entry.insert_double("relTol", 0.1)
    for key, value in extra.items():
        entry.insert_int(key, int(value))  # type: ignore[call-overload]
    return entry


def test_smoothsolver_sweep_count_is_dropped_with_its_smoother() -> None:
    """``nSweeps`` rides along with ``smoother``; Ginkgo aborts on any key it does not know."""
    solvers = nn.Dictionary()
    solvers.insert_dict("U", _smooth_solver_entry(nSweeps=2))

    nfb.map_solver_settings(solvers, "U")

    assert not solvers.subDict("U").contains("nSweeps")
    assert not solvers.subDict("U").contains("smoother")


def _gamg_entry() -> Any:
    """A stock tutorial ``GAMG`` pressure entry, tuning keys and all."""
    entry = nn.Dictionary()
    entry.insert_string("solver", "GAMG")
    entry.insert_string("smoother", "GaussSeidel")
    entry.insert_double("tolerance", 1e-6)
    entry.insert_double("relTol", 0.1)
    return entry


def test_gamg_maps_to_cg_preconditioned_by_pgm_multigrid() -> None:
    """GAMG becomes Ginkgo algebraic multigrid, CG-accelerated.

    GAMG is picked for the SPD pressure Laplacian, so the multigrid is the *preconditioner*
    of an outer CG rather than the solver — a bare multigrid solve is far less robust.
    """
    solvers = nn.Dictionary()
    solvers.insert_dict("p", _gamg_entry())

    nfb.map_solver_settings(solvers, "p")

    entry = solvers.subDict("p")
    assert entry.get_string("solver") == "Ginkgo"
    assert entry.get_string("type") == "solver::Cg"
    multigrid = entry.subDict("preconditioner")
    assert multigrid.get_string("type") == "solver::Multigrid"
    assert multigrid.subDict("mg_level").get_string("type") == "multigrid::Pgm"
    assert entry.get_string("reportName") == "Multigrid+Cg"


def test_gamg_as_a_preconditioner_leaves_the_outer_solver_alone() -> None:
    """``preconditioner GAMG`` only replaces the preconditioner; PCG stays the solver."""
    solvers = nn.Dictionary()
    entry = nn.Dictionary()
    entry.insert_string("solver", "PCG")
    entry.insert_string("preconditioner", "GAMG")
    entry.insert_double("tolerance", 1e-6)
    entry.insert_double("relTol", 0.1)
    solvers.insert_dict("p", entry)

    nfb.map_solver_settings(solvers, "p")

    mapped = solvers.subDict("p")
    assert mapped.get_string("type") == "solver::Cg"
    assert mapped.subDict("preconditioner").get_string("type") == "solver::Multigrid"


def test_ncells_in_coarsest_level_becomes_min_coarse_rows() -> None:
    """OpenFOAM stops coarsening at nCellsInCoarsestLevel; Ginkgo at min_coarse_rows."""
    solvers = nn.Dictionary()
    entry = _gamg_entry()
    entry.insert_int("nCellsInCoarsestLevel", 500)
    solvers.insert_dict("p", entry)

    nfb.map_solver_settings(solvers, "p")

    mapped = solvers.subDict("p")
    assert mapped.subDict("preconditioner").get_int("min_coarse_rows") == 500
    assert not mapped.contains("nCellsInCoarsestLevel")


def test_gamg_only_tuning_keys_are_dropped_from_the_entry() -> None:
    """Ginkgo's config check aborts on any key it does not know — none may survive."""
    solvers = nn.Dictionary()
    entry = _gamg_entry()
    entry.insert_string("agglomerator", "faceAreaPair")
    entry.insert_int("mergeLevels", 1)
    entry.insert_bool("cacheAgglomeration", True)
    solvers.insert_dict("p", entry)

    nfb.map_solver_settings(solvers, "p")

    mapped = solvers.subDict("p")
    for key in ("agglomerator", "mergeLevels", "cacheAgglomeration"):
        assert not mapped.contains(key)


def test_one_entry_reached_by_several_fields_is_converted_once(regex_solvers: Any) -> None:
    """U, k and epsilon share an entry; each comes out converted exactly once.

    The conversion moves ``maxIter`` into ``criteria.iteration`` and removes it, so
    a second pass would silently reset the limit to the default 1000.
    """
    build_neon_solver_settings(regex_solvers, _REGEX_FIELDS)

    for field in _REGEX_FIELDS:
        criteria = regex_solvers.subDict(field).subDict("criteria")
        assert criteria.get_int("iteration") == _REGEX_MAX_ITER, field


def test_field_relaxation_reads_the_fields_entry() -> None:
    """Off the final iteration, p relaxes by its ``relaxationFactors.fields`` value."""
    fv_solution = _fv_solution_with_relaxation()

    assert nfb.lookup_field_relaxation(fv_solution, "p", False) == 0.3


def test_field_relaxation_prefers_the_int_valued_final_entry() -> None:
    """On the final iteration ``pFinal`` wins; cases write it as an int the lookup coerces."""
    fv_solution = _fv_solution_with_relaxation()

    assert nfb.lookup_field_relaxation(fv_solution, "p", True) == 1.0


@pytest.mark.parametrize("final_iter", [False, True])
def test_field_relaxation_ignores_the_equations_entry(final_iter: bool) -> None:
    """U is relaxed as an *equation*, never as a field; reading both would relax it twice."""
    fv_solution = _fv_solution_with_relaxation()

    assert nfb.lookup_field_relaxation(fv_solution, "U", final_iter) == 1.0


def test_field_relaxation_without_an_entry_is_a_no_op() -> None:
    """A field nothing covers relaxes by 1.0 — OpenFOAM's "no entry, no relax"."""
    fv_solution = _fv_solution_with_relaxation()

    assert nfb.lookup_field_relaxation(fv_solution, "k", False) == 1.0


def test_field_relaxation_with_a_malformed_relaxationfactors_is_a_no_op() -> None:
    """A ``relaxationFactors`` that is not a dictionary degrades, it does not throw.

    Without the isDict guard a typo in fvSolution kills the run mid-solve, where
    OpenFOAM would only ignore it.
    """
    fv_solution = nn.Dictionary()
    fv_solution.insert_string("relaxationFactors", "0.3")

    assert nfb.lookup_field_relaxation(fv_solution, "p", False) == 1.0
