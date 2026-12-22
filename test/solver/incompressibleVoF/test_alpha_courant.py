# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for ``compute_alpha_courant_number`` — the interface (alpha) Courant
number of ``incompressibleVoF``, a pure-Python transcription of OpenFOAM's
``alphaCourantNo.H``.

The reference is native ``interFoam`` itself, taken through its own log. No C++
oracle is bound for this: ``alphaCourantNo.H`` is a solver include, not a
library call, and the project rule is that composite algorithms live in Python
composed from pybFoam primitives — so adding a binding just to check a
transcription would invert that. Instead the ``interFoam`` fixture runs the
damBreak tutorial for five fixed time steps, parses the ``Interface Courant
Number mean: ... max: ...`` line the solver prints at the top of every step, and
re-evaluates the Python function on exactly the state that line was computed
from (``alpha.water`` + ``phi`` read back from the matching time directory, the
run's fixed ``deltaT`` re-imposed). The log prints 16 digits (``writePrecision``)
and the fields are written ``binary`` and read back unchanged, so ``rtol=1e-5``
is far above round-off.

That reference is sharp about the thing worth pinning: the mask is
``interfaceProperties::nearInterface()`` on **cell** values, applied outside the
face sum. At ``t = 0.001`` the MULES-advected interface is still sharp, no cell
lies in ``[0.01, 0.99]`` and interFoam reports exactly 0 — while a mask built on
``interpolate(alpha1)`` would see 0.5 on every interface face and report 0.075.

The remaining scenarios need no reference at all: on the ``row4`` mesh every
expected number is a hand-derived literal. ``row4`` is a unit cube cut into 4
cells along x — cell volume exactly 0.25, x-face area exactly 1 — so with
``U = (1 0 0)`` every face flux is exactly +-1 on the x-faces and 0 elsewhere,
``surfaceSum(mag(phi))`` is exactly 2 for every cell (interior cells from their
two internal x-faces, end cells from one internal and one boundary x-face), and
with ``deltaT = 0.25`` the expectations ``0.5*max(sumPhi/V)*deltaT`` and
``0.5*(sum(sumPhi)/sum(V))*deltaT`` are exact decimals; the 1e-12 tolerance only
covers OpenFOAM's geometric cell-volume computation.

Each synthetic mesh evaluates all its scenarios in one callable. Each written
interFoam time uses a separate invocation because its start time is set in
``controlDict`` before constructing ``Foam::Time``.

End-to-end, the consequence of this number — the adaptive-dt sequence it drives
— is already covered by ``test_damBreak_comparison.py``, which requires field
agreement with interFoam/interIsoFoam to 1e-8 and would diverge on the first
differing step.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pybFoam as pyf
import pytest
from _helpers import run, solver, tool
from _templates.meshes import ONE_WALL
from numpy.testing import assert_allclose
from pybFoam import fvc, surfaceScalarField, volScalarField, volVectorField

from neofoam.solver.incompressibleVoF.incompressibleVoF import compute_alpha_courant_number
from neofoam.tooling.casebuild import CaseDir, block_mesh, box, empty, from_template, write

from .conftest import ALPHA_COURANT_COMMON, ROW4

_HERE = Path(__file__).parent
_TUTORIAL = _HERE.parents[2] / "tutorials" / "damBreak"

# Uniform U = (1 0 0) on the row4 mesh: |phi| = 1 on every x-face, 0 elsewhere.
_UNIT_X = [1.0, 0.0, 0.0]

# alpha.water per cell, along the 4-cell row. Only the band
# 0.01 <= alpha <= 0.99 (pos0 is ">= 0") marks a cell as near-interface.
ROW4_SCENARIOS: dict[str, dict[str, Any]] = {
    "uniform_dry": {"alpha": [0.0, 0.0, 0.0, 0.0], "U": _UNIT_X},
    "uniform_wet": {"alpha": [1.0, 1.0, 1.0, 1.0], "U": _UNIT_X},
    "sharp_step": {"alpha": [0.0, 1.0, 1.0, 1.0], "U": _UNIT_X},
    "band_edges": {"alpha": [0.01, 0.99, 0.009, 0.991], "U": _UNIT_X},
    "graded_interface": {"alpha": [0.0, 0.5, 0.5, 1.0], "U": _UNIT_X},
    "lone_interface_cell": {"alpha": [0.0, 0.5, 1.0, 1.0], "U": _UNIT_X},
}

SINGLE_CELL_SCENARIOS: dict[str, dict[str, Any]] = {
    # alpha = 0.5 is squarely inside the band, so only the nInternalFaces()
    # early return can make this zero.
    "interface_cell": {"alpha": [0.5], "U": _UNIT_X},
}

# The interFoam run control (_INTERFOAM_CONTROL): fixed dt, every step
# written. The state behind the line printed before "Time = t + deltaT" is the
# time directory t, so the last written time (0.005) has no printed counterpart
# and time 0 has no phi on disk (interFoam creates it from U at startup).
NATIVE_DELTA_T = 0.001
NATIVE_TIMES = ["0.001", "0.002", "0.003", "0.004"]

_INTERFACE_COURANT = re.compile(r"^Interface Courant Number mean: (\S+)\s+max: (\S+)\s*$")


# The meshes laid over cases/alphaCourant/common, by name.
_ROW4 = write("system/blockMeshDict", ROW4)
_MESHES = {
    "row4": _ROW4,
    # One single cell: 6 boundary faces, nInternalFaces() == 0. Exercises the
    # early return of compute_alpha_courant_number -- a surfaceSum over the
    # boundary faces alone would be non-zero here.
    "single_cell": empty()
    | write("system/blockMeshDict", box(n=(1, 1, 1), dims=(1.0, 1.0, 1.0), patches=ONE_WALL)),
}

# Run control for the native-interFoam oracle: it replaces the tutorial's
# controlDict, everything else in the case (mesh, 0.orig, schemes, setFieldsDict)
# is the tutorial as checked in. adjustTimeStep is off so that the deltaT
# alphaCourantNo.H multiplies with is the fixed value at *every* step -- the test
# re-imposes exactly this number before calling the Python function, so there is
# nothing to infer from the log. writeControl/writeInterval write every step, so
# each printed "Interface Courant Number" line has the time directory it was
# computed from sitting on disk. writeFormat is binary: the fields are then read
# back unchanged from the state interFoam used. The log prints with writePrecision.
_INTERFOAM_CONTROL = write(
    "system/controlDict",
    {
        "application": "interFoam",
        "startFrom": "startTime",
        "startTime": 0,
        "stopAt": "endTime",
        "endTime": 0.005,
        "deltaT": NATIVE_DELTA_T,
        "writeControl": "timeStep",
        "writeInterval": 1,
        "purgeWrite": 0,
        "writeFormat": "binary",
        "writePrecision": 16,
        "writeCompression": False,
        "timeFormat": "general",
        "timePrecision": 6,
        "runTimeModifiable": False,
        "adjustTimeStep": False,
        "maxCo": 1,
        "maxAlphaCo": 1,
        "maxDeltaT": 1,
    },
)


def _stage(mesh: str, dest: Path) -> Path:
    """Compose the checked-in case inputs for ``mesh`` and mesh them."""
    pipeline = ALPHA_COURANT_COMMON | _MESHES[mesh] | block_mesh()
    return pipeline.build_at(dest).path


def sample_alpha_courant(*, scenarios: dict[str, Any]) -> dict[str, list[float]]:
    """Evaluate every scenario on this case's mesh; keep the frame alive."""
    arg_list = pyf.argList(["alphaCourant"])
    runtime = pyf.Time(arg_list)
    mesh = pyf.fvMesh(runtime)

    u = volVectorField.read_field(mesh, "U")
    phi = pyf.createPhi(u)
    alpha1 = volScalarField.read_field(mesh, "alpha.water")
    n_cells = np.asarray(alpha1.internalField()).shape[0]

    results: dict[str, list[float]] = {}
    for name, spec in scenarios.items():
        u_view = np.asarray(u.internalField())
        u_view[:] = np.tile(np.asarray(spec["U"], dtype=float), (n_cells, 1))
        u.correctBoundaryConditions()
        phi.assign(fvc.flux(u))

        alpha_view = np.asarray(alpha1.internalField())
        alpha_view[:] = np.asarray(spec["alpha"], dtype=float)
        alpha1.correctBoundaryConditions()

        results[name] = list(compute_alpha_courant_number(phi, alpha1))
    return results


def _evaluate(mesh: str, scenarios: dict[str, Any], tmp_path: Path) -> dict[str, Any]:
    """Run every scenario of ``mesh`` in one process; return its results."""
    case = _stage(mesh, tmp_path / "case")
    return run(CaseDir(case), sample_alpha_courant, scenarios=scenarios)


def _run_interfoam(case: Path) -> Path:
    """Stage the damBreak tutorial with our controlDict and run it natively."""
    built = (from_template(_TUTORIAL) | _INTERFOAM_CONTROL | block_mesh()).build_at(case)
    run(built, tool("setFields"))
    run(built, solver("interFoam"))
    return case


def _parse_interface_courant(log: str) -> dict[str, list[float]]:
    """Map each time directory to the (max, mean) interFoam printed *from* it.

    ``alphaCourantNo.H`` runs at the top of the step, before ``++runTime``, so a
    printed line belongs to the time named by the *previous* ``Time =`` line —
    the run's start time for the first one.
    """
    printed: dict[str, list[float]] = {}
    state_time = "0"
    for line in log.splitlines():
        match = _INTERFACE_COURANT.match(line)
        if match:
            printed[state_time] = [float(match[2]), float(match[1])]
        elif line.startswith("Time = "):
            state_time = line.split("=", 1)[1].strip()
    return printed


def _open_at(case_dir: Path, time_name: str) -> tuple[pyf.argList, pyf.Time]:
    """Point ``system/controlDict`` at ``time_name`` and construct the Time."""
    control_dict_path = case_dir / "system" / "controlDict"
    control_dict = pyf.dictionary.read(str(control_dict_path))
    control_dict.set("startFrom", "startTime")
    control_dict.set("startTime", float(time_name))
    control_dict.write(str(control_dict_path))

    arg_list = pyf.argList(["nativeAlphaCourant"])
    runtime = pyf.Time(arg_list)
    assert runtime.timeName() == time_name, f"opened {runtime.timeName()!r}, expected {time_name!r}"
    return arg_list, runtime


def sample_native_alpha_courant(*, time_name: str, delta_t: float) -> list[float]:
    """Return ``[alphaCoNum, meanAlphaCo]`` for the state written at ``time_name``."""
    _arg_list, runtime = _open_at(Path.cwd(), time_name)
    mesh = pyf.fvMesh(runtime)

    alpha1 = volScalarField.read_field(mesh, "alpha.water")
    phi = surfaceScalarField.read_field(mesh, "phi")
    runtime.setDeltaT(delta_t)

    return list(compute_alpha_courant_number(phi, alpha1))


def _evaluate_native(case: Path, time_name: str) -> list[float]:
    return run(
        CaseDir(case), sample_native_alpha_courant, time_name=time_name, delta_t=NATIVE_DELTA_T
    )


@pytest.fixture(scope="module")
def row4(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _evaluate("row4", ROW4_SCENARIOS, tmp_path_factory.mktemp("row4"))


@pytest.fixture(scope="module")
def single_cell(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return _evaluate("single_cell", SINGLE_CELL_SCENARIOS, tmp_path_factory.mktemp("single_cell"))


@pytest.fixture(scope="module")
def interfoam(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, tuple[list[float], list[float]]]:
    """Per written time: what interFoam printed, and what Python computes."""
    case = _run_interfoam(tmp_path_factory.mktemp("interFoam") / "case")
    printed = _parse_interface_courant(CaseDir(case).log("interFoam"))
    return {t: (printed[t], _evaluate_native(case, t)) for t in NATIVE_TIMES}


@pytest.mark.parametrize(
    "scenario, expected",
    [
        # No cell is inside [0.01, 0.99], so no face contributes at all — the two
        # numbers are structurally zero, not merely small.
        pytest.param("uniform_dry", [0.0, 0.0], id="uniform_dry"),
        pytest.param("uniform_wet", [0.0, 0.0], id="uniform_wet"),
        # alpha = [0, 1, 1, 1]: the interface sits on a face, but no *cell* value
        # is inside the band, so alphaCourantNo.H reports nothing.
        pytest.param("sharp_step", [0.0, 0.0], id="sharp_step"),
        # alpha = [0.01, 0.99, 0.009, 0.991]: pos0 is ">= 0", so the two cells
        # exactly on the edges count and the two just outside do not.
        # max: 0.5*(2/0.25)*0.25 = 1.0; mean: 0.5*((2+2)/1.0)*0.25 = 0.5.
        pytest.param("band_edges", [1.0, 0.5], id="band_edges"),
        # alpha = [0, 0.5, 0.5, 1]: cells 1 and 2 are near-interface, each
        # summing |phi| = 1 over two x-faces. max: 0.5*(2/0.25)*0.25 = 1.0;
        # mean: 0.5*((0+2+2+0)/1.0)*0.25 = 0.5.
        pytest.param("graded_interface", [1.0, 0.5], id="graded_interface"),
        # alpha = [0, 0.5, 1, 1]: cell 1 alone is inside the band and contributes
        # its full sumPhi = 2. max: 0.5*(2/0.25)*0.25 = 1.0;
        # mean: 0.5*((0+2+0+0)/1.0)*0.25 = 0.25. A band on interpolate(alpha1)
        # instead would light up the faces 0|1 (alphaf = 0.25) and 1|2
        # (alphaf = 0.75), handing cells 0 and 2 a share each and doubling the
        # mean to 0.5 — so this is what pins nearInterface() to *cells*.
        pytest.param("lone_interface_cell", [1.0, 0.25], id="lone_interface_cell"),
    ],
)
def test_the_hand_derived_alpha_courant_number_on_the_four_cell_row(
    row4: dict[str, Any], scenario: str, expected: list[float]
) -> None:
    assert_allclose(
        row4[scenario],
        expected,
        rtol=1e-12,
        err_msg=f"row4/{scenario}: hand-computed [0.5*max(sumPhi/V)*deltaT, mean]",
    )


def test_mesh_without_internal_faces_yields_zero(single_cell: dict[str, Any]) -> None:
    # One cell, six boundary faces: surfaceSum over the boundary alone would
    # give 0.5*(2/1.0)*0.25 = 0.25, so this pins the early return.
    assert single_cell["interface_cell"] == [0.0, 0.0]


def test_interfoam_reference_is_not_vacuous(
    interfoam: dict[str, tuple[list[float], list[float]]],
) -> None:
    # Guards the comparison below against passing on all-zero data: the damBreak
    # column really does put cells inside the band within these five steps.
    assert max(printed[0] for printed, _ in interfoam.values()) > 0.0


@pytest.mark.parametrize("time_name", NATIVE_TIMES)
def test_matches_interfoam_on_damBreak(
    interfoam: dict[str, tuple[list[float], list[float]]], time_name: str
) -> None:
    printed, computed = interfoam[time_name]
    assert_allclose(
        computed,
        printed,
        rtol=1e-5,
        err_msg=f"damBreak t={time_name}: must reproduce alphaCourantNo.H",
    )
