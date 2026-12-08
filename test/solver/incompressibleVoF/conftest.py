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
* :data:`VOF_FOUR_CELL_CHANNEL_DUCT` (its mesh: ``cases/vof_four_cell_channel/duct``) — the
  same row re-cut as an open duct (an ``outlet`` with a fixed pressure, so no pressure
  reference) whose first two cells form the ``source`` cellZone (``test_fv_options.py``);
* :data:`DAM_BREAK_BOX` — the four-cell channel's dictionaries on a closed, meshed
  4x4x1 :func:`~neofoam.tooling.casebuild.box` holding a water column in its two
  left-hand columns (``test_post_process.py``).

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
* :data:`POROUS` — ``constant/porosityProperties`` + ``0/porosity`` (it meshes the
  case: the porosity is one value per cell), so
  ``Foam::isoAdvection`` finds a porosity field in the registry
  (``models/alpha_advection/models/test_iso_advector.py``); combined with
  :func:`iso_advector`, the only scheme that reads it;
* :data:`OPEN_DOMAIN` and :data:`CLOSED_BOX` — the open and closed rows of the
  pressure-reference tests (``models/pressure_velocity``), meshed, since their
  ``p_rgh`` holds one value per cell;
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

import numpy as np
import pybFoam as pyf
import pytest
from _templates.control import CONTROL
from _templates.meshes import ONE_WALL, UNIT_SQUARE_4X4
from _templates.physics import LAMINAR

from neofoam.fields.bc import (
    FixedFluxPressureBC,
    FixedValueBC,
    GenericBC,
    InletOutletBC,
    NoSlipBC,
    PressureInletOutletVelocityBC,
    ZeroGradientBC,
)
from neofoam.io import DictFile
from neofoam.postprocess import Box
from neofoam.tooling.casebuild import (
    ALL_PATCHES,
    CaseDir,
    Dim,
    Patch,
    Pipeline,
    Step,
    block_mesh,
    box,
    copy,
    empty,
    field,
    from_template,
    patch,
    set_regions,
    write,
)
from neofoam.tooling.casebuild.pipeline import pipe

_HERE = Path(__file__).parent
_CASES = _HERE / "cases"
_WORKER = _HERE / "_create_fields_worker.py"

#: The 4-cell row's mesh: a unit cube cut into 4 cells along x, ``inlet`` at x = 0.
VOF_ROW = box(
    n=(4, 1, 1),
    dims=(1.0, 1.0, 1.0),
    patches={
        "inlet": Patch("xMin"),
        "walls": Patch("zMin", "zMax", "yMax", "xMax", "yMin", type="wall"),
    },
)

#: The closed row the alphaCourant and setTimeStep tests run on: the unit cube in 4 cells
#: along x, one ``walls`` patch.
ROW4 = box(n=(4, 1, 1), dims=(1.0, 1.0, 1.0), patches=ONE_WALL)

#: The closed 4-cell row (see the module docstring): water enters at ``inlet`` and the
#: alpha ramp (0, 0.25, 0.75, 1) is one value per cell, written before the case is meshed.
VOF_FOUR_CELL_CHANNEL = (
    from_template(_CASES / "vof_four_cell_channel" / "common")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "interFoam",
            "endTime": 1,
            "deltaT": 0.25,
            "writeInterval": 1,
            "writePrecision": 17,
            "timePrecision": 16,
            "adjustTimeStep": False,
        },
    )
    | LAMINAR
    | write("system/blockMeshDict", VOF_ROW)
    | field(
        "alpha.water",
        dimensions=Dim.NONE,
        internal=np.array([0.0, 0.25, 0.75, 1.0]),
        bc={"inlet": InletOutletBC(inletValue=1.0, value=1.0), "walls": ZeroGradientBC()},
    )
    | field(
        "p_rgh",
        dimensions=Dim(mass=1, length=-1, time=-2),
        internal=100.0,
        bc={"inlet": ZeroGradientBC(), "walls": ZeroGradientBC()},
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(2.0, 0.0, 0.0),
        bc={"inlet": FixedValueBC(value=(2.0, 0.0, 0.0)), "walls": ZeroGradientBC()},
    )
)

#: The 4-cell row as an open duct with a ``source`` cellZone on its first two cells.
VOF_FOUR_CELL_CHANNEL_DUCT = (
    VOF_FOUR_CELL_CHANNEL
    | copy(_CASES / "vof_four_cell_channel" / "duct" / "blockMeshDict", "system/blockMeshDict")
    # The fixed-pressure outlet sets the pressure level: no reference cell.
    | patch("system/fvSolution", remove=["PIMPLE.pRefCell", "PIMPLE.pRefValue"])
    | field("U", bc={"outlet": ZeroGradientBC()})
    | field("alpha.water", bc={"outlet": ZeroGradientBC()})
    | field("p_rgh", bc={"outlet": FixedValueBC(value=0.0)})
)

#: The two left-hand cell columns of the 4x4x1 unit box, over its full height.
_WATER_COLUMN = Box(min=(0.0, 0.0, -1.0), max=(0.5, 1.0, 1.0))

#: The closed 4x4x1 box with a water column in its two left-hand columns, meshed.
DAM_BREAK_BOX = (
    VOF_FOUR_CELL_CHANNEL
    | block_mesh(UNIT_SQUARE_4X4)
    | field(
        "alpha.water",
        internal=set_regions(0.0, (_WATER_COLUMN, 1.0)),
        bc={ALL_PATCHES: ZeroGradientBC()},
    )
    | field("U", internal=(0.0, 0.0, 0.0), bc={ALL_PATCHES: NoSlipBC()})
    | field("p_rgh", internal=0.0, bc={ALL_PATCHES: FixedFluxPressureBC(value=0.0)})
)

#: ``cases/alphaCourant/common`` (no mesh) with placeholder ``alpha.water`` / ``U``, which the
#: alphaCourant and setTimeStep workers seed per scenario.
ALPHA_COURANT_COMMON = (
    from_template(_CASES / "alphaCourant" / "common")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "none",
            "endTime": 1,
            # deltaT enters the alpha-Courant number linearly; 0.25 makes the hand
            # computed expectations on the row4 mesh come out at exactly 1.0 / 0.5.
            "deltaT": 0.25,
            "writeControl": "runTime",
            "writeInterval": 1,
            "writePrecision": 17,
            "timePrecision": 16,
        },
    )
    | patch("system/controlDict", remove=["purgeWrite", "writeCompression"])
    | field("alpha.water", dimensions=Dim.NONE, internal=0.0, bc={"walls": ZeroGradientBC()})
    | field("U", dimensions=Dim.VELOCITY, internal=(0.0, 0.0, 0.0), bc={"walls": ZeroGradientBC()})
)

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
_P_RGH_RAMP = np.array([100.0, 200.0, 300.0, 400.0])

#: The ``fixedFluxPressure`` wall both pressure-reference rows share.
_FIXED_FLUX_WALL = FixedFluxPressureBC(value=0.0)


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
        | field("U", internal=(0.0, 0.0, 0.0), bc={"inlet": FixedValueBC(value=(0.0, 0.0, 0.0))})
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
DIVERGENT = field("U", bc={"inlet": FixedValueBC(value=(1.0, 0.0, 0.0))})

#: A per-cell porosity, all within (0, 1] (isoAdvection's constructor rejects a
#: porosity outside that range), switched on by ``porosityEnabled``.
POROUS = (
    empty()
    | block_mesh()
    | field(
        "porosity",
        dimensions=Dim.NONE,
        internal=np.array([1.0, 0.75, 0.5, 0.25]),
        bc={ALL_PATCHES: ZeroGradientBC()},
    )
    | write("constant/porosityProperties", {"porosityEnabled": True})
)

#: The row with the interFoam damBreak ``atmosphere`` arrangement at its inlet: a
#: ``totalPressure`` patch fixes the pressure level, so the domain is open.
OPEN_DOMAIN = (
    empty()
    | block_mesh()
    | field(
        "U",
        internal=(0.0, 0.0, 0.0),
        bc={"inlet": PressureInletOutletVelocityBC(value=[0.0, 0.0, 0.0]), "walls": NoSlipBC()},
    )
    | field("alpha.water", bc={"inlet": InletOutletBC(inletValue=0.0, value=0.0)})
    | field(
        "p_rgh",
        internal=_P_RGH_RAMP,
        bc={"inlet": GenericBC(type="totalPressure", p0=0.0), "walls": _FIXED_FLUX_WALL},
    )
)

#: The row with its inlet turned into wall: one ``fixedFluxPressure`` patch, which
#: fixes a gradient only, so the domain is closed.
CLOSED_BOX = (
    empty()
    | block_mesh(
        box(
            n=(4, 1, 1),
            dims=(1.0, 1.0, 1.0),
            patches={"walls": Patch("xMin", "zMin", "zMax", "yMax", "xMax", "yMin", type="wall")},
        )
    )
    | field("U", internal=(0.0, 0.0, 0.0), bc={"walls": NoSlipBC()})
    | field("alpha.water", bc={"walls": ZeroGradientBC()})
    | field("p_rgh", internal=_P_RGH_RAMP, bc={"walls": _FIXED_FLUX_WALL})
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
