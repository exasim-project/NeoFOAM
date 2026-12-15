# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Which MRF cases the NeoN rotating-frame model runs, and which it refuses.

The NeoN MRF spec supports a subset of the cases native MRF supports,
and every gap is a *quiet* one. ``pEqn.H`` wraps the ddt flux correction of
``phiHbyA`` in ``MRF.zeroFilter(...)`` and the NeoN pressure extension declares
no hook for that, so a transient (PIMPLE / PISO) run would carry the
absolute-frame correction into the rotating zone; NeoN has no
``constrainPressure`` to set a ``fixedFluxPressure`` refGrad, so such a patch
would behave as ``zeroGradient``; and the frame quantities are probed out of the
zone list once at construction, with no mesh-change hook to rebuild them, so on a
moving mesh they would go on describing the mesh at ``t=0``. Each gives
wrong-but-plausible fields with nothing raised, so ``@mrf.build`` rejects them
up front — which is what these tests pin.

The BUILD stage alone is the subject: it raises before any InitStep runs, so no
mesh, no ``Foam::Time`` and no solve are needed. Its guards read case files
relative to the working directory the way the solver does, so each case is
built into ``tmp_path`` and entered there.

Each unsupported case is the ``cases/mrf_rotor_box`` template plus the few patches in
``UNSUPPORTED``: the transient case changes the algorithm block (and the
matching ``controlDict``), the restart case only ``startFrom`` plus the ``1/p``
a restart actually reads, the moving-mesh case only writes the
``constant/dynamicMeshDict`` whose mere presence selects a moving mesh — so the
patches *are* the statement of what each rejection turns on. In particular the
restart case keeps ``mrf_rotor_box``'s clean ``0/p``: a guard that inspected ``0/p``
rather than the start-time field would pass it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from neofoam.fields.bc import FixedFluxPressureBC, ZeroGradientBC
from neofoam.solver.incompressibleFluidNeoN.models.mrf import mrf
from neofoam.tooling.casebuild import (
    SIDES,
    Dim,
    Pipeline,
    empty,
    field,
    patch,
    write,
)

from ._mrf_rotor_box import MRF_ROTOR_BOX

_SOLVER = {"solver": "PCG", "preconditioner": "diagonal", "tolerance": 1e-12, "relTol": 0}

#: The patches that make ``MRF_ROTOR_BOX`` unsupported, each with the rejection it must raise.
UNSUPPORTED: dict[str, tuple[Pipeline, str]] = {
    "transient": (
        empty()
        | patch(
            "system/controlDict",
            application="pimpleFoam",
            endTime=0.1,
            deltaT=0.01,
            writeInterval=10,
        )
        | patch(
            "system/fvSolution",
            {
                "solvers.pFinal": _SOLVER,
                "PIMPLE": {
                    "nOuterCorrectors": 1,
                    "nCorrectors": 2,
                    "nNonOrthogonalCorrectors": 0,
                    "pRefCell": 0,
                    "pRefValue": 0,
                },
            },
            remove=["SIMPLE", "relaxationFactors"],
        ),
        "only for the steady SIMPLE algorithm",
    ),
    "restart": (
        empty()
        | patch("system/controlDict", startFrom="latestTime", endTime=2)
        | field(
            "p",
            dimensions=Dim.PRESSURE_KINEMATIC,
            internal=0.0,
            bc={**dict.fromkeys(SIDES, ZeroGradientBC()), "yMin": FixedFluxPressureBC(value=0.0)},
            time=1,
        ),
        "1/p patch(es) yMin use fixedFluxPressure",
    ),
    "restartRegexPatch": (
        empty()
        | patch("system/controlDict", startFrom="latestTime", endTime=2)
        | field(
            "p",
            dimensions=Dim.PRESSURE_KINEMATIC,
            internal=0.0,
            bc=dict.fromkeys(SIDES, ZeroGradientBC()),
            time=1,
        )
        | patch("1/p", {'boundaryField."yM.*"': {"type": "fixedFluxPressure"}}),
        '1/p patch(es) "yM.*" use fixedFluxPressure',
    ),
    # Without the entry, startTime's default 0 must not select 0/p.
    "startTimeMissing": (
        empty() | patch("system/controlDict", startFrom="startTime", remove=["startTime"]),
        "cannot locate the 'p' field this case starts from",
    ),
    "dynamicMesh": (
        empty()
        | write(
            "constant/dynamicMeshDict",
            {
                "dynamicFvMesh": "dynamicMotionSolverFvMesh",
                "motionSolver": "solidBody",
                "solidBodyMotionFunction": "linearMotion",
                "linearMotionCoeffs": {"velocity": "(0.25 0 0)"},
            },
        ),
        "does not support rotating zones on a moving mesh",
    ),
}


def build_mrf(case: Path) -> list[Any]:
    """The MRF model's BUILD stage for *case*, as the solver's init graph runs it."""
    return mrf.instantiate(case_dir=case).run_build()


def test_the_steady_case_builds_the_rotating_frame_handle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = MRF_ROTOR_BOX.build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)

    steps = build_mrf(case.path)

    assert [step.name for step in steps] == ["models.mrf_neon"]


@pytest.mark.parametrize("variant", list(UNSUPPORTED))
def test_an_unsupported_case_is_rejected_before_anything_is_built(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patches, message = UNSUPPORTED[variant]
    case = (MRF_ROTOR_BOX | patches).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)

    with pytest.raises(ValueError, match=re.escape(message)):
        build_mrf(case.path)
