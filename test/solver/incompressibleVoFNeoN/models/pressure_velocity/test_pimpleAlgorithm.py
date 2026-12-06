# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case settings incompressibleVoFNeoN's PIMPLE refuses at build, and the counts it reads.

The base case is ``tutorials/damBreak`` (laminar, Euler, ``momentumPredictor no``, one outer
and three pressure correctors, no field relaxation), which the solver runs. Each refused
variant changes one entry of a copy through ``DictFile``, OpenFOAM's own reader/writer, and
must fail naming the setting. Only dictionaries are read, so no mesh or NeoN runtime is
needed; the refusal that needs the mesh (a pressure reference) is
``test_closed_domain_is_refused``'s.

The p_rgh relaxation factor is resolved once at build for the only, final, outer pass, on
damBreak's ``system/fvSolution`` staged alone with its ``relaxationFactors`` edited. Only
what the VoF slice adds is covered here, the ``p_rgh`` name and its regex key; that
``default`` and the flat layout relax nothing and a case without the section has factor 1
is ``test/foam/test_fv_configs.py``'s.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.io import DictFile
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
    PimpleVoFControls,
    _read_controls,
)

_CASE = Path(__file__).parents[5] / "tutorials" / "damBreak"

# (file under the case, entry, value) edits per variant.
_Edits = list[tuple[str, tuple[str, ...], Any]]

REFUSED: dict[str, tuple[_Edits, str]] = {
    "momentumPredictor": (
        [("system/fvSolution", ("PIMPLE", "momentumPredictor"), "yes")],
        "momentumPredictor",
    ),
    "nOuterCorrectors": (
        [("system/fvSolution", ("PIMPLE", "nOuterCorrectors"), 2)],
        "nOuterCorrectors",
    ),
    "RAS": (
        [("constant/turbulenceProperties", ("simulationType",), "RAS")],
        "laminar only \\(simulationType RAS\\)",
    ),
    "CrankNicolson_momentum": (
        [("system/fvSchemes", ("ddtSchemes", "ddt(rho,U)"), "CrankNicolson 0.9")],
        "ddt\\(rho,U\\)",
    ),
    "backward_default": (
        [("system/fvSchemes", ("ddtSchemes", "default"), "backward")],
        "ddtSchemes/default",
    ),
}

ACCEPTED: dict[str, tuple[_Edits, PimpleVoFControls]] = {
    "damBreak": ([], PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0)),
    "Euler_momentum_over_another_default": (
        [
            ("system/fvSchemes", ("ddtSchemes", "default"), "backward"),
            ("system/fvSchemes", ("ddtSchemes", "ddt(rho,U)"), "Euler"),
        ],
        PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0),
    ),
}


def _case_with(edits: _Edits, tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    for file_name, entry, value in edits:
        dict_file = DictFile(case / file_name)
        dict_file.set(entry, value)
        dict_file.write()
    return case


@pytest.mark.parametrize("name", list(REFUSED))
def test_read_controls_refuses_what_the_solver_does_not_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, setting = REFUSED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))

    with pytest.raises(NotImplementedError, match=setting):
        _read_controls()


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_controls_returns_the_corrector_counts(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, expected = ACCEPTED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))

    assert _read_controls() == expected


# relaxationFactors/fields entries of damBreak's fvSolution per variant, and the factor.
P_RGH_FACTORS: dict[str, tuple[dict[str, float], float]] = {
    "p_rghFinal": ({"p_rghFinal": 0.7}, 0.7),
    # On the final pass only p_rghFinal counts, with no fallback to p_rgh.
    "p_rgh_without_Final": ({"p_rgh": 0.3}, 1.0),
    "p_rghFinal_1": ({"p_rgh": 0.3, "p_rghFinal": 1.0}, 1.0),
    '"p_rgh.*"': ({'"p_rgh.*"': 0.7}, 0.7),
}


@pytest.mark.parametrize("name", list(P_RGH_FACTORS))
def test_p_rgh_relaxation_factor_is_the_p_rghFinal_entry(name: str, tmp_path: Path) -> None:
    entries, expected = P_RGH_FACTORS[name]
    (tmp_path / "system").mkdir()
    shutil.copy(_CASE / "system" / "fvSolution", tmp_path / "system" / "fvSolution")
    solution = DictFile(tmp_path / "system" / "fvSolution")
    for key, value in entries.items():
        solution.set(("relaxationFactors", "fields", key), value)
    solution.write()

    factors = PimpleFvSolution.load_relaxation_factors(tmp_path)

    assert factors.field_factor("p_rgh", True) == expected
