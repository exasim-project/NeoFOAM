# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The VoF templates, their variants as casebuild steps, and one executed pipeline.

**The templates.** Three full cases, every entry written out (no regex keys, no
macros), each carrying the interFoam damBreak physical properties (``rho1 =
1000``, ``rho2 = 1``, ``g = (0 -9.81 0)``) so every field a test builds has an
exact, hand-derivable value:

* :data:`VOF_FOUR_CELL_CHANNEL` (``cases/vof_four_cell_channel/common``) — a closed unit cube cut
  into 4 cells along x (cell volume 0.25, x-face area 1). Most VoF tests run on it,
  through :func:`build_case`. Its ``system/decomposeParDict`` is read only by
  the parallel pressure-reference test;
* :data:`VOF_FOUR_CELL_CHANNEL_DUCT` (``cases/vof_four_cell_channel/duct``) — the same row re-cut
  as an open duct (an ``outlet`` with a fixed pressure, so no pressure reference) whose
  first two cells form the ``source`` cellZone (``test_fv_options.py``);
* :data:`DAM_BREAK_BOX` (``cases/damBreakBox``) — a closed 4x4x1 box holding a
  water column in its two left-hand columns (``test_post_process.py``).

A variant is a :data:`~neofoam.tooling.casebuild.Step`, or an ``empty() | …``
pipeline of them, composed onto a template:

* :data:`HREF` — a non-default ``constant/hRef`` (0.3), for the one test that
  needs ``hRef`` actually read from disk rather than defaulted
  (``test_create_fields.py``);
* :func:`moving` — a ``constant/dynamicMeshDict`` (solid-body oscillation along
  gravity) so the mesh *selection* goes through ``dynamicFvMesh::New``
  (``test_dynamic_mesh.py``), with the ``correctPhi`` switch the moving tests
  fork on;
* :data:`DIVERGENT` — an inlet that feeds half of what the interior carries, so
  ``createPhi(U)`` is *not* divergence-free and ``initCorrectPhi.H`` has
  something to do (``test_flux_correction.py``);
* :data:`POROUS` — ``constant/porosityProperties`` + ``0/porosity``, so
  ``Foam::isoAdvection`` finds a porosity field in the registry
  (``models/alpha_advection/models/test_iso_advector.py``); combined with
  :func:`iso_advector`, the only scheme that reads it;
* :data:`OPEN_DOMAIN` and :data:`CLOSED_BOX` — the open and closed rows of the
  pressure-reference tests (``models/pressure_velocity``);
* :func:`alpha_controls` and :func:`iso_advector` — entries of the alpha solver
  dicts.

:data:`PIMPLE_CASE` is a different, deliberately bare case: a ``system/fvSolution``
carrying nothing but a ``PIMPLE`` dict, which the control-factory and
turbulence-schedule tests read by chdir'ing into a variant of it
(:func:`pimple_case`).

**The pipeline.** ``create_init(...).run()`` needs a ``Foam::Time`` and a mesh,
and a process may own exactly one of each — so the pipeline runs once, in
``_create_fields_worker.py``, and dumps everything the tests assert on to JSON.
Both ``test_create_fields.py`` and ``models/alpha_advection/test_shared.py``
read that single dump.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from pathlib import Path
from typing import Any, Union

import pybFoam as pyf
import pytest

from neofoam.io import DictFile
from neofoam.tooling.casebuild import CaseDir, Pipeline, Step, empty, from_template, patch, write
from neofoam.tooling.casebuild.pipeline import pipe

_HERE = Path(__file__).parent
_CASES = _HERE / "cases"
_WORKER = _HERE / "_create_fields_worker.py"

#: The closed 4-cell row (see the module docstring).
VOF_FOUR_CELL_CHANNEL = from_template(_CASES / "vof_four_cell_channel" / "common")

#: The 4-cell row as an open duct with a ``source`` cellZone on its first two cells.
VOF_FOUR_CELL_CHANNEL_DUCT = from_template(_CASES / "vof_four_cell_channel" / "duct")

#: The closed 4x4x1 box with a water column in its two left-hand columns.
DAM_BREAK_BOX = from_template(_CASES / "damBreakBox")

#: The bare PIMPLE-dict case the control-factory tests fork (see :func:`pimple_case`).
PIMPLE_CASE = empty() | write(
    "system/fvSolution",
    {
        "PIMPLE": {
            "momentumPredictor": False,
            "nOuterCorrectors": 3,
            "nCorrectors": 1,
            "nNonOrthogonalCorrectors": 0,
        }
    },
)

#: The alpha solver dicts of ``system/fvSolution``: the controls are read from the
#: first, the linear solver of the final outer corrector from the second.
_ALPHA_DICTS = ("alpha.water", "alpha.waterFinal")

#: ``0/p_rgh``'s internal field in the pressure-reference rows: one value per cell.
_P_RGH_RAMP = "nonuniform List<scalar> 4(100 200 300 400)"

#: The ``fixedFluxPressure`` wall both pressure-reference rows share.
_FIXED_FLUX_WALLS = {"type": "fixedFluxPressure", "value": "uniform 0"}


def _set_alpha_controls(dict_file: DictFile, entries: dict[str, object]) -> None:
    for solver in _ALPHA_DICTS:
        for key, value in entries.items():
            dict_file.set(("solvers", solver, key), value)


def alpha_controls(**entries: object) -> Step:
    """Set entries of ``system/fvSolution``'s ``alpha.water`` and ``alpha.waterFinal`` dicts."""

    def step(case: CaseDir) -> None:
        dict_file = DictFile(case.path / "system" / "fvSolution")
        _set_alpha_controls(dict_file, entries)
        dict_file.write()

    return step


def iso_advector(*, n_alpha_sub_cycles: int = 1) -> Step:
    """Switch the case to geometric VoF (interIsoFoam), with isoAdvector's controls.

    ``Foam::isoAdvection`` reads them at construction via
    ``mesh.solverDict("alpha.water")``; ``cAlpha`` is unused by it but
    ``interfaceProperties`` reads it at mixture construction, so the base case's
    entry is left in place.
    """
    controls: dict[str, object] = {
        "isoFaceTol": 1e-6,
        "surfCellTol": 1e-6,
        "nAlphaBounds": 3,
        "snapTol": 1e-12,
        "clip": True,
        "reconstructionScheme": "isoAlpha",
        "nAlphaSubCycles": n_alpha_sub_cycles,
    }

    def step(case: CaseDir) -> None:
        dict_file = DictFile(case.path / "system" / "fvSolution")
        dict_file.set("advectionScheme", "isoAdvector")
        _set_alpha_controls(dict_file, controls)
        dict_file.write()

    return step


def moving(*, correct_phi: bool = False) -> Pipeline:
    """The oscillating mesh plus ``createDyMControls.H``'s correctPhi switch.

    ``correctPhi no`` is the default here because the start-up/post-move flux
    projection is a separate concern (9 of the 17 moving tutorials switch it off
    too); the ``correct_phi=True`` fork is the twin that asks for it.
    """
    return (
        empty()
        # Starts at rest: the mesh motion and gravity are what drive the flow, and a
        # zero initial flux keeps the start-up flux projection of initCorrectPhi.H a
        # no-op, as it is in the moving tutorials.
        | patch(
            "0/U",
            internalField="uniform (0 0 0)",
            **{"boundaryField.inlet.value": "uniform (0 0 0)"},
        )
        # The whole mesh oscillates along gravity: the cheapest motion that makes the
        # buoyancy head gh, the mesh flux meshPhi and the face velocity Uf all
        # non-trivial. omega is a quarter period at the endTime of 1 s, so the mesh
        # sits at its full offset when it is written.
        | write(
            "constant/dynamicMeshDict",
            {
                "dynamicFvMesh": "dynamicMotionSolverFvMesh",
                "motionSolver": "solidBody",
                "solidBodyMotionFunction": "oscillatingLinearMotion",
                "oscillatingLinearMotionCoeffs": {"amplitude": "(0 0.05 0)", "omega": 1.5708},
            },
        )
        # interFoam's readTimeControls.H/alphaCourantNo.H look these up
        # unconditionally; with adjustTimeStep off they never change deltaT.
        | patch("system/controlDict", maxCo=1, maxAlphaCo=1, maxDeltaT=1)
        | patch("system/fvSolution", **{"PIMPLE.correctPhi": correct_phi})
    )


#: A non-default ``constant/hRef``, so ``hRef`` is read from disk rather than defaulted.
HREF = write(
    "constant/hRef",
    {
        "FoamFile": {
            "version": "2.0",
            "format": "ascii",
            "class": "uniformDimensionedScalarField",
            "object": "hRef",
        },
        "dimensions": "[0 1 0 0 0 0 0]",
        "value": 0.3,
    },
)

#: The inlet supplies half of what the interior carries, so the flux createPhi(U)
#: builds does not close cell-wise: div(phi) is 4 1/s in the first cell and the
#: row carries twice the mass it is fed. This is what initCorrectPhi.H exists to fix.
DIVERGENT = patch("0/U", **{"boundaryField.inlet.value": "uniform (1 0 0)"})

#: A per-cell porosity, all within (0, 1] (isoAdvection's constructor rejects a
#: porosity outside that range), switched on by ``porosityEnabled``.
POROUS = (
    empty()
    | write(
        "0/porosity",
        {
            "FoamFile": {
                "version": "2.0",
                "format": "ascii",
                "class": "volScalarField",
                "object": "porosity",
            },
            "dimensions": "[0 0 0 0 0 0 0]",
            "internalField": "nonuniform List<scalar> 4(1 0.75 0.5 0.25)",
            "boundaryField": {
                "inlet": {"type": "zeroGradient"},
                "walls": {"type": "zeroGradient"},
            },
        },
    )
    | write("constant/porosityProperties", {"porosityEnabled": True})
)

#: The row with the interFoam damBreak ``atmosphere`` arrangement at its inlet: a
#: ``totalPressure`` patch fixes the pressure level, so the domain is open.
OPEN_DOMAIN = (
    empty()
    | patch(
        "0/U",
        internalField="uniform (0 0 0)",
        boundaryField={
            "inlet": {"type": "pressureInletOutletVelocity", "value": "uniform (0 0 0)"},
            "walls": {"type": "noSlip"},
        },
    )
    | patch(
        "0/alpha.water",
        **{"boundaryField.inlet.inletValue": "uniform 0", "boundaryField.inlet.value": "uniform 0"},
    )
    | patch(
        "0/p_rgh",
        internalField=_P_RGH_RAMP,
        boundaryField={
            "inlet": {"type": "totalPressure", "p0": "uniform 0"},
            "walls": _FIXED_FLUX_WALLS,
        },
    )
)

#: The row with its inlet turned into wall: one ``fixedFluxPressure`` patch, which
#: fixes a gradient only, so the domain is closed.
CLOSED_BOX = (
    empty()
    | patch("0/U", internalField="uniform (0 0 0)", boundaryField={"walls": {"type": "noSlip"}})
    | patch("0/alpha.water", boundaryField={"walls": {"type": "zeroGradient"}})
    | patch("0/p_rgh", internalField=_P_RGH_RAMP, boundaryField={"walls": _FIXED_FLUX_WALLS})
    | patch(
        "system/blockMeshDict",
        boundary=(
            "( walls { type wall; faces ( (0 4 7 3) (0 3 2 1) (4 5 6 7) (3 7 6 2) (2 6 5 1)"
            " (1 5 4 0) ); } )"
        ),
    )
)


def build_case(dest: Path, *steps: Union[Step, Pipeline]) -> Path:
    """Materialize :data:`VOF_FOUR_CELL_CHANNEL` plus *steps* at *dest*.

    Use it instead of ``shutil.copytree`` of the checked-in case (TEST_STYLE
    rule 4: never mutate the checked-in files)::

        case = build_case(tmp_path / "case", moving(), alpha_controls(cAlpha=0))
    """
    return pipe(VOF_FOUR_CELL_CHANNEL, *steps).build_at(dest).path


@dataclass
class BuiltCase:
    """The worker's dump of one executed pipeline, plus the case it ran in."""

    result: dict[str, Any]
    case: Path
    # Parsed written-field dictionaries, kept alive on purpose: pybFoam hands
    # back views into the parent dictionary, so reading off a temporary
    # (``dictionary.read(path).subDict(...)``) yields a dangling view that
    # silently reads as empty.
    _dicts: dict[str, Any] = dataclass_field(default_factory=dict, repr=False)

    def internal(self, field: str) -> Any:
        """Internal-field values of ``ctx.fields[field]``."""
        return self.result["internal"][field]

    def _written(self, field: str) -> Any:
        """The field OpenFOAM wrote after init, read back as a dictionary."""
        if field not in self._dicts:
            path = self.case / self.result["written_time"] / field
            self._dicts[field] = pyf.dictionary.read(str(path))
        return self._dicts[field]

    def written_dimensions(self, field: str) -> list[int]:
        """Dimension exponents of the written field (e.g. ``[1, -3, 0, ...]``)."""
        entry = str(self._written(field).getOrDefault[str]("dimensions", ""))
        return [int(token) for token in entry.strip("[] ").split()]

    def written_boundary(self, field: str, patch_name: str) -> Any:
        """The written ``boundaryField/<patch>`` sub-dictionary."""
        return self._written(field).subDict("boundaryField").subDict(patch_name)


def _run_pipeline(
    tmp_path_factory: pytest.TempPathFactory, name: str, *steps: Union[Step, Pipeline]
) -> BuiltCase:
    """Compose :data:`VOF_FOUR_CELL_CHANNEL` (+ *steps*), mesh it and run the staged init."""
    case = build_case(tmp_path_factory.mktemp(name) / "case", *steps)
    subprocess.run(
        ["blockMesh", "-case", str(case)],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    subprocess.run(
        [sys.executable, str(_WORKER), str(case)],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,
    )
    return BuiltCase(json.loads((case / "create_fields.json").read_text()), case)


@pytest.fixture(scope="session")
def vof_four_cell_channel(tmp_path_factory: pytest.TempPathFactory) -> BuiltCase:
    """Mesh the plain :data:`VOF_FOUR_CELL_CHANNEL` case and run the staged init, once."""
    return _run_pipeline(tmp_path_factory, "vof_four_cell_channel")


@pytest.fixture(scope="session")
def vof_four_cell_channel_href(tmp_path_factory: pytest.TempPathFactory) -> BuiltCase:
    """The :data:`HREF` variant (``constant/hRef`` = 0.3), through the pipeline."""
    return _run_pipeline(tmp_path_factory, "vofFourCellChannelHref", HREF)


@pytest.fixture(scope="session")
def vof_four_cell_channel_moving(tmp_path_factory: pytest.TempPathFactory) -> BuiltCase:
    """The moving case (has a ``constant/dynamicMeshDict``), through the pipeline."""
    return _run_pipeline(tmp_path_factory, "vofFourCellChannelMoving", moving())


@pytest.fixture(scope="session")
def vof_four_cell_channel_porous(tmp_path_factory: pytest.TempPathFactory) -> BuiltCase:
    """The :data:`POROUS` variant under isoAdvector, through the pipeline."""
    return _run_pipeline(tmp_path_factory, "vofFourCellChannelPorous", POROUS, iso_advector())


@pytest.fixture(scope="session")
def vof_four_cell_channel_divergent(tmp_path_factory: pytest.TempPathFactory) -> BuiltCase:
    """The :data:`DIVERGENT` variant (non-solenoidal ``0/U``), through the pipeline."""
    return _run_pipeline(tmp_path_factory, "vofFourCellChannelDivergent", DIVERGENT)


#: The PIMPLE dicts the control-factory / turbulence-schedule tests read, each a
#: diff of :data:`PIMPLE_CASE` (nOuterCorrectors 3, nCorrectors 1,
#: nNonOrthogonalCorrectors 0, momentumPredictor no, turbOnFinalIterOnly absent
#: — interFoam/RAS/damBreakPorousBaffle's shape) as (entries to set, keys to
#: remove).
PIMPLE_VARIANTS: dict[str, tuple[dict[str, object], list[str]]] = {
    # The base itself: every interFoam tutorial leaves turbOnFinalIterOnly out,
    # so pimpleControl::read()'s ``true`` default applies.
    "outer3": ({}, []),
    # The same case with the one key that puts the turbulence correction back
    # into every outer corrector.
    "turb_every_outer": ({"turbOnFinalIterOnly": False}, []),
    # No nCorrectors: the factory must default to 2 (the PISO pressure
    # correction needs at least two corrector iterations).
    "defaults": ({"nOuterCorrectors": 1}, ["nCorrectors"]),
    # All PIMPLE control keys set explicitly (damBreak-style values).
    "full": (
        {
            "nOuterCorrectors": 2,
            "nCorrectors": 3,
            "nNonOrthogonalCorrectors": 1,
            "turbCorr": False,
        },
        [],
    ),
    # Deliberate misconfiguration: the negative corrector counts are the
    # frozenFlow idiom, but frozenFlow is NOT set (defaults to no). The factory
    # must still build a PimpleControl and let its ge=1/ge=0 bounds reject the
    # -1s, so a genuine typo is surfaced rather than silently swallowed.
    "negative_correctors": (
        {"nCorrectors": -1, "nNonOrthogonalCorrectors": -1},
        ["nOuterCorrectors"],
    ),
}


@pytest.fixture(scope="session")
def pimple_case(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], Path]:
    """Build a named :data:`PIMPLE_VARIANTS` fork of :data:`PIMPLE_CASE`; return its path."""

    def build(name: str) -> Path:
        entries, removals = PIMPLE_VARIANTS[name]
        return (
            (
                PIMPLE_CASE
                | patch(
                    "system/fvSolution",
                    {f"PIMPLE.{key}": value for key, value in entries.items()},
                    remove=[f"PIMPLE.{key}" for key in removals],
                )
            )
            .build_at(tmp_path_factory.mktemp(f"pimple_{name}") / "case")
            .path
        )

    return build
