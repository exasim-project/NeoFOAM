# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``cases/four_cell_channel`` family: one full case plus per-variant build steps.

``cases/four_cell_channel/common`` plus :data:`FOUR_CELL_CHANNEL_FIELDS` is the whole case —
four unit cells in a row along x, the first two in a ``modelZone`` cellZone, run steady
(``simpleFoam``/``SIMPLE``, ``momentumPredictor no``). Unit cells make the cell volume
exactly 1, so an ``fvMatrix`` source contribution equals the field value it came from and
every expectation the tests assert is derivable by hand.

A *variant* is a named ``empty() | ...`` pipeline of :mod:`neofoam.tooling.casebuild`
steps composed onto that base with ``|`` (:func:`four_cell_channel`):

* ``transient``      — the same case driven by ``pimpleFoam``/``PIMPLE`` with an
  ``Euler`` ddt, for the algorithm that owns its own copy of a momentum hook.
* ``fvOptions``      — ``system/fvOptions``: a ``vectorSemiImplicitSource`` on
  the zone (see ``test_fv_options.py``).
* ``fvOptionsLimit`` — ``constant/fvOptions`` (the *other* location
  ``fv::options`` searches) with a ``limitVelocity`` correction, plus the
  stronger ``0/U`` and the momentum solve that correction needs.
* ``mrf``            — ``constant/MRFProperties``: the zone as a rotating frame
  (see ``test_mrf.py``).

A variant that edits base dictionaries says so as ``patch`` steps; one that
adds a dictionary (the ``fv::options`` / MRF ones) says so as a ``write`` step,
whose path also pins *which* of the two locations ``fv::options`` searches the
file sits in.

``cases/moving_four_cell_channel`` is deliberately *not* part of this family: it is a
different mesh (one block, no cell zone, ``slip`` side walls) with its own
numerics, and shares only its physics (laminar, ``nu`` 0.01).
"""

from __future__ import annotations

from pathlib import Path

from _templates.control import CONTROL
from _templates.physics import LAMINAR

from neofoam.fields.bc import EmptyBC, FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import (
    Dim,
    Pipeline,
    configs,
    empty,
    field,
    from_template,
    patch,
    write,
)
from neofoam.viscosity.config import TransportPropertiesConfig

_FOUR_CELL_CHANNEL = Path(__file__).parent / "cases" / "four_cell_channel"

#: The channel's ``0/``: a uniform (1 0 0) flow from ``inlet`` to the fixed-pressure ``outlet``.
FOUR_CELL_CHANNEL_FIELDS = (
    empty()
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
            "walls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(1.0, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            "walls": NoSlipBC(),
            "frontAndBack": EmptyBC(),
        },
    )
)


# ``pFinal``/``UFinal`` are the base ``solvers`` ``p``/``U`` entries at
# ``relTol 0`` — what a running pressure corrector looks up on the final outer
# iteration (see ``cases/four_cell_channel/common/system/fvSolution``).
_P_FINAL = {
    "solver": "GAMG",
    "tolerance": 1e-07,
    "relTol": 0,
    "smoother": "DICGaussSeidel",
}
_U_FINAL = {
    "solver": "smoothSolver",
    "smoother": "symGaussSeidel",
    "tolerance": 1e-05,
    "relTol": 0,
}

_VARIANTS: dict[str, Pipeline] = {
    "transient": (
        empty()
        | patch("system/controlDict", application="pimpleFoam", endTime=0.01, deltaT=0.01)
        | patch(
            "system/fvSchemes",
            **{
                "ddtSchemes.default": "Euler",
                # the steady base bounds the convection term; a transient run does not
                "divSchemes.div(phi,U)": "Gauss linearUpwind grad(U)",
            },
        )
        | patch(
            "system/fvSolution",
            remove=["SIMPLE"],
            **{
                "solvers.pFinal": _P_FINAL,
                "solvers.UFinal": _U_FINAL,
                "PIMPLE": {
                    "nOuterCorrectors": 1,
                    "nCorrectors": 2,
                    "nNonOrthogonalCorrectors": 0,
                    "momentumPredictor": False,
                },
            },
        )
    ),
    # A constant explicit momentum source on the ``modelZone`` cellZone (the two
    # cells at x < 2). ``volumeMode specific`` means the value is the source per
    # unit volume, so SemiImplicitSource adds it to the equation as ``eqn += Su``,
    # i.e. shifts the matrix source by +V*Su on those cells and by nothing elsewhere.
    "fvOptions": (
        empty()
        | write(
            "system/fvOptions",
            {
                "momentumSource": {
                    "type": "vectorSemiImplicitSource",
                    "selectionMode": "cellZone",
                    "cellZone": "modelZone",
                    "volumeMode": "specific",
                    "sources": {"U": "((0 5 0) 0)"},
                }
            },
        )
    ),
    "fvOptionsLimit": (
        empty()
        # ``limitVelocity`` is a *correction*: it contributes nothing to the momentum
        # matrix and acts only through ``fvOptions.correct(U)``, by scaling U down to
        # ``max`` in magnitude on the ``modelZone`` cellZone. That makes it the cleanest
        # probe for whether the correction is called at all, and whether it is called
        # *after* the momentum solve (before it, the solve would simply overwrite the
        # clamp). The file lives in constant/ on purpose: fv::options searches
        # constant/ first and system/ second, and the solver must find it in either place.
        | write(
            "constant/fvOptions",
            {
                "velocityLimit": {
                    "type": "limitVelocity",
                    "selectionMode": "cellZone",
                    "cellZone": "modelZone",
                    "max": 1,
                }
            },
        )
        # Well above the dictionary's ``max 1``, so every zone cell leaves the
        # momentum solve above the limit and the clamp has something to bite on.
        | field("U", internal=(3.0, 0.0, 0.0), bc={"inlet": FixedValueBC(value=(3.0, 0.0, 0.0))})
        # The clamp is applied by ``fvOptions.correct(U)``, which native calls right
        # after the momentum solve — so this case has to run that solve.
        | patch("system/fvSolution", **{"SIMPLE.momentumPredictor": True})
    ),
    # Spins the ``modelZone`` cellZone (the two cells at x < 2) about (0 0 1) through
    # the origin at omega 2 -- the frame terms UEqn.H carries as
    # MRF.correctBoundaryVelocity(U) and + MRF.DDt(U).
    "mrf": (
        empty()
        | write(
            "constant/MRFProperties",
            {
                "MRF1": {
                    "cellZone": "modelZone",
                    "active": True,
                    "nonRotatingPatches": "()",
                    "origin": "(0 0 0)",
                    "axis": "(0 0 1)",
                    "omega": 2,
                }
            },
        )
    ),
}


def four_cell_channel(*variants: str) -> Pipeline:
    """``cases/four_cell_channel/common`` composed with the named *variants*, in order."""
    pipeline = (
        from_template(_FOUR_CELL_CHANNEL / "common")
        | write(
            "system/controlDict",
            CONTROL
            | {
                "application": "simpleFoam",
                "endTime": 1,
                "deltaT": 1,
                "writeInterval": 1,
            },
        )
        | LAMINAR
        | configs(TransportPropertiesConfig(nu=0.01))
        | FOUR_CELL_CHANNEL_FIELDS
    )
    for name in variants:
        pipeline = pipeline | _VARIANTS[name]
    return pipeline
