# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case templates for tests, each named for the case it holds.

The scalar, RAS and LES boxes, which only ``test/_cases/cpp.py`` builds from, carry no
``system/controlDict``: CTest copies in the one CMake generates for each case.

Each template's box mesh is a value of ``meshes.py``, written as its ``system/blockMeshDict``
without meshing; ``block_mesh()`` meshes it. A template commits only ``system/`` and
``constant/``: its ``0/`` fields are written by ``field()`` steps, each boundary condition
named per patch, so no mesh is needed to build it.

A test starts from a template and patches what it needs::

    LAMINAR_BOX | patch("system/fvSchemes", **{"laplacianSchemes.default": "Gauss linear"})

Every entry is written out: no regex keys and no ``$``/``#`` macros
(``test/test_templates.py`` checks this), so ``patch`` can edit any file.
"""

from pathlib import Path

from _templates.meshes import CAVITY_20X20, LAMINAR_DUCT, RAS_CUBE, scalar_square
from neofoam.fields.bc import FixedValueBC, NoSlipBC, ZeroGradientBC
from neofoam.tooling.casebuild import Dim, field, from_template, write

_HERE = Path(__file__).parent

#: Laminar 1 x 0.5 x 0.5 duct (inlet, outlet, walls), 16 x 8 x 8 cells, pimpleFoam, two time
#: steps; the develop ``test/solver/incompressibleFluid/preprocess_case`` without its snappyHexMesh
#: input.
LAMINAR_BOX = (
    from_template(_HERE / "laminar_box")
    | write("system/blockMeshDict", LAMINAR_DUCT)
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
            "walls": ZeroGradientBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            "walls": NoSlipBC(),
        },
    )
)

#: Laplacian test box (``scale 1``, 3 x 3 x 1 cells) with T and U; from
#: develop's ``test/setup_compatibility``. The other operator setups in ``_cases/cpp.py`` patch it.
SCALAR_BOX_3X3 = from_template(_HERE / "scalar_box_3x3") | write(
    "system/blockMeshDict", scalar_square(3)
)

#: The Laplacian test box on a parallelogram mesh (non-orthogonal faces), 3 subdomains; from
#: develop's ``test/setup_snGrad``.
SCALAR_BOX_5X5 = from_template(_HERE / "scalar_box_5x5")

#: Laminar lid-driven cavity, 20 x 20 x 1 cells, neoPimpleFoam; from develop's
#: ``test/setup_pimple``.
LID_DRIVEN_CAVITY_20X20 = from_template(_HERE / "lid_driven_cavity_20x20") | write(
    "system/blockMeshDict", CAVITY_20X20
)

#: Turbulent k-epsilon box with wall functions, simpleFoam; from develop's
#: ``test/turbulence/setup_kEpsilon``. It also holds the ``0/omega`` the k-omega SST case uses.
RAS_BOX = from_template(_HERE / "ras_box") | write("system/blockMeshDict", RAS_CUBE)

#: The k-epsilon box mesh run with the Spalart-Allmaras DDES LES model (nuTilda, nut) and its
#: own schemes and solvers; from develop's ``test/setup_pressureVelocityCoupling``.
LES_BOX = from_template(_HERE / "les_box") | write("system/blockMeshDict", RAS_CUBE)

#: pitzDaily with the Spalart-Allmaras DDES LES model, pimpleFoam, and every turbulence field
#: (k, epsilon, omega, nut, nuTilda); replaces develop's ``test/setup_saddes``.
PITZ_DAILY = from_template(_HERE / "pitz_daily")
