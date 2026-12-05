# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""setAlphaField tool: parity with the OpenFOAM utility, restart skip, script errors.

**Case.** ``test/preprocess/cases/box`` overlaid with ``cases/set_alpha_field`` and built
with casebuild: the unit box cut into 16x16x1 cells and a cylinder along z, of
radius 0.3 about (0.5, 0.1), so the interface also crosses the wall y = 0. The walls are
``fixedValue`` because that type stores its face values in the field file, which makes
the wetted fractions comparable from disk; a ``zeroGradient`` patch writes none.

**Oracle.** The real ``setAlphaField`` utility, run on a second copy of the case with the
equivalent ``system/setAlphaFieldDict``. Both sides write 18 digits and run the same cut,
but compute the level set in different code (numpy, ``implicitFunction``), so they agree
to round-off of the geometry rather than bit for bit: ``atol = 1e-12`` on fractions in
[0, 1].

**Script errors** go through the real ``neofoam preprocess`` pipeline of the staged case,
with its script replaced or removed.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from neofoam.fields.bc import EmptyBC, FixedValueBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    CaseDir,
    Dim,
    box,
    copy,
    empty,
    field,
    from_template,
    patch,
    write,
)
from neofoam.tools import available_tools
from neofoam.tools.run import run_preprocess
from neofoam.tools.set_alpha_field import setAlphaFieldTool

BOX = Path(__file__).parents[1] / "preprocess" / "cases" / "box"
CASES = Path(__file__).parent / "cases"
OVERLAY = CASES / "set_alpha_field"
NO_FUNCTION = CASES / "set_alpha_field_no_function"

#: The unit box at 16x16x1 cells, so the cut crosses many cells and faces; its
#: ``0/alpha.water`` has ``fixedValue`` walls, whose face values the field file stores.
#: Not meshed: ``system/preprocess.yaml`` runs ``blockMesh`` first.
_CASE = (
    from_template(BOX)
    | copy(OVERLAY, ".")
    | write("system/blockMeshDict", box(n=(16, 16, 1), dims=(1.0, 1.0, 1.0)))
    | field(
        "alpha.water",
        dimensions=Dim.NONE,
        internal=0.5,
        bc={"walls": FixedValueBC(value=0.0), "frontAndBack": EmptyBC()},
    )
)

#: What the earlier run left behind at :data:`_RESTART_TIME`.
_RESTART_ALPHA = 0.75
_RESTART_TIME = "0.1"
_N_CELLS = 256

#: The ``alpha.water`` an earlier run wrote at :data:`_RESTART_TIME`.
_RESTART_FIELDS = empty() | field(
    "alpha.water",
    dimensions=Dim.NONE,
    internal=_RESTART_ALPHA,
    bc={"walls": ZeroGradientBC(), "frontAndBack": EmptyBC()},
    time=float(_RESTART_TIME),
)

_NONUNIFORM_VALUE = re.compile(
    r"\bwalls\s*\{.*?value\s+nonuniform\s+List<scalar>\s*\d+\s*\((.*?)\)", re.DOTALL
)


def _stage(dest: Path) -> Path:
    return _CASE.build_at(dest).path


def _openfoam_reference(dest: Path) -> Path:
    """A copy of the case initialised by the real OpenFOAM utility."""
    case = _stage(dest)
    for utility in ("blockMesh", "setAlphaField"):
        subprocess.run([utility, "-case", str(case)], check=True, capture_output=True)
    return case


def _cell_values(case: Path) -> np.ndarray[Any, Any]:
    """The cell values of ``0/alpha.water``."""
    return CaseDir(case).read_field("alpha.water", time="0")


def _wall_values(case: Path) -> np.ndarray[Any, Any]:
    """The ``walls`` face values of ``0/alpha.water``, as OpenFOAM wrote them."""
    match = _NONUNIFORM_VALUE.search((case / "0" / "alpha.water").read_text())
    assert match is not None, f"{case}: walls hold no nonuniform value list"
    return np.array(match.group(1).split(), dtype=float)


def _script_without_set_alpha(case: Path) -> None:
    shutil.copytree(NO_FUNCTION, case, dirs_exist_ok=True)


def _no_script(case: Path) -> None:
    (case / "system" / "setAlphaField.py").unlink()


def test_set_alpha_field_is_registered() -> None:
    by_name = {tool.name: tool for tool in available_tools()}

    assert by_name["setAlphaField"] is setAlphaFieldTool


@pytest.mark.parametrize(
    ("values", "what"),
    [
        pytest.param(_cell_values, "cell volume fractions", id="cells"),
        pytest.param(_wall_values, "wetted area fractions of walls", id="walls"),
    ],
)
def test_preprocess_matches_the_openfoam_utility(
    tmp_path: Path, values: Callable[[Path], np.ndarray[Any, Any]], what: str
) -> None:
    reference = _openfoam_reference(tmp_path / "reference")
    case = _stage(tmp_path / "case")

    run_preprocess(["preprocess", "-case", str(case)])

    assert_allclose(
        values(case),
        values(reference),
        rtol=0,
        atol=1e-12,
        err_msg=f"cases/set_alpha_field: {what}",
    )


def test_preprocess_leaves_a_restarted_runs_alpha_alone(tmp_path: Path) -> None:
    case = (_CASE | _RESTART_FIELDS).build_at(tmp_path / "case")
    patch("system/controlDict", startTime=float(_RESTART_TIME))(case)

    run_preprocess(["preprocess", "-case", str(case.path)])

    # read_field stages the requested time as 0/, so the start time has to point back.
    patch("system/controlDict", startTime=0.0)(case)
    assert_allclose(
        case.read_field("alpha.water", time=_RESTART_TIME),
        np.full(_N_CELLS, _RESTART_ALPHA),
        rtol=0,
        atol=0,
        err_msg=f"restart at {_RESTART_TIME}: alpha.water must not be re-initialised",
    )


@pytest.mark.parametrize(
    ("break_script", "message"),
    [
        pytest.param(
            _script_without_set_alpha,
            r"must define a function set_alpha\(mesh\)",
            id="no_set_alpha_function",
        ),
        pytest.param(_no_script, r"no system/setAlphaField\.py", id="no_script"),
    ],
)
def test_preprocess_names_a_broken_script(
    tmp_path: Path, break_script: Callable[[Path], None], message: str
) -> None:
    case = _stage(tmp_path / "case")
    break_script(case)

    with pytest.raises(ValueError, match=message):
        run_preprocess(["preprocess", "-case", str(case)])
