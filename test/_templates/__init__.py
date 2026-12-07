# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case templates for tests, each named for the case it holds.

Pick one from the catalogue; ``used by`` names the folders under ``test/`` whose tests build
from it (``cpp``: ``_cases/cpp.py``, ``helpers``: ``test_helpers.py``):

=======================  =============  ============  =============  ===========  ================
template                 mesh (cells)   patches       ``0/``         controlDict  used by
=======================  =============  ============  =============  ===========  ================
LAMINAR_BOX              LAMINAR_DUCT   inlet,        p, U           yes          tools, cli,
                         16x8x8         outlet,                                   helpers,
                                        walls                                     casebuild, solver
LID_DRIVEN_CAVITY_20X20  CAVITY_20X20   movingWall,   p, U           yes          cpp
                         20x20x1        fixedWalls,
                                        frontAndBack
PITZ_DAILY               committed      inlet,        epsilon, k,    yes          solver
                         5 blocks       outlet,       nut, nuTilda,
                                        upperWall,    omega, p, U
                                        lowerWall,
                                        frontAndBack
RAS_BOX                  RAS_CUBE       fixedWalls,   epsilon, k,    no           cpp
                         3x3x3          inlet,        nut, omega,
                                        outlet        p, U
LES_BOX                  RAS_CUBE       fixedWalls,   nut, nuTilda,  no           cpp
                         3x3x3          inlet,        p, U
                                        outlet
SCALAR_BOX_3X3           scalar_square  fixedWalls,   T, U           no           cpp
                         3x3x1          frontAndBack
SCALAR_BOX_5X5           committed      fixedWalls,   T, U           no           cpp
                         5x5x1          frontAndBack
=======================  =============  ============  =============  ===========  ================

None is meshed: ``block_mesh()`` meshes the ``blockMeshDict`` it writes or commits.

The templates with a ``system/controlDict`` write it from ``control.CONTROL`` and the
entries they change. The scalar, RAS and LES boxes, which only ``test/_cases/cpp.py`` builds
from, get none: CTest copies in the one CMake generates for each case.

A template whose mesh is one box takes it from ``meshes.py`` and writes it as its
``system/blockMeshDict`` without meshing; the others commit their ``blockMeshDict``. A
template commits only ``system/`` and ``constant/``: its ``0/`` fields are written by
``field()`` steps, each boundary condition named per patch, so no mesh is needed to build it.

A test starts from a template and patches what it needs, dotted keys in the mapping::

    LAMINAR_BOX | patch("system/fvSchemes", {"laplacianSchemes.default": "Gauss linear"})

Every entry is written out: no regex keys and no ``$``/``#`` macros
(``test/test_templates.py`` checks this), so ``patch`` can edit any file.

The templates of one test area live in a module of their own, the files they commit in folders
named ``<module>_*``. Some names are not cases but steps or dictionaries a test builds its case
from:

=================  =============  ======================================  ========================
template           module         case                                    used by
=================  =============  ======================================  ========================
static_case()      fluid.py       a step: the controlDict                 bindings, tools
                                  (STATIC_CONTROL), fvSchemes
                                  (LAPLACIAN_SCHEMES) and fvSolution
                                  (T_SOLUTION) of a case no solver runs,
                                  per region
MESH_REGIONS                      two unmeshed regions that differ in     io, turbulence,
                                  every file, the second with a           framework
                                  controlDict of its own
FSI_WALL                          a box 4x4x1 fluid coupled to the        solver, foam
                                  wallMotion region (fsi_coupling()),
                                  multiRun
SPLIT_BLOCKS       regions.py     regions_split_blocks: two cellZones     tools, solver
                                  its preprocess.yaml meshes and splits
                                  into regions; T in 0.orig
participants()                    a case of one step whose                solver
                                  controlDict.yaml names the
                                  participants given
decompose()                       a step: a region's decomposeParDict     solver
COUPLED_BLOCKS     heat.py        the tutorial                            solver
                                  heatConductionNeoN/coupledBlocks: two
                                  blocks coupled, multiRun;
                                  UNCOUPLED_RIGHT its right block alone
BAR                               a bar 8x1x1, heatConductionNeoN         solver
coupled()                         an interface patch the coupling         solver
                                  sets; thermal_properties() a region's
                                  thermalProperties
BUOYANT_REGION     neon_fluid.py  two box regions, the second buoyant     solver
STILL_AIR_LAYER                   a box 1x10x1 of buoyant air             solver
BUOYANT_CHT                       buoyant air over the plate of           solver
                                  neon_fluid_buoyant_cht, multiRun
=================  =============  ======================================  ========================
"""

from pathlib import Path

from _templates.control import CONTROL
from _templates.meshes import CAVITY_20X20, LAMINAR_DUCT, RAS_CUBE, scalar_square
from _templates.turbulence import LAMINAR
from neofoam.fields.bc import (
    CalculatedBC,
    EmptyBC,
    FixedValueBC,
    GenericBC,
    NoSlipBC,
    WallFunctionBC,
    ZeroGradientBC,
)
from neofoam.tooling.casebuild import Dim, configs, field, from_template, write
from neofoam.viscosity.config import TransportPropertiesConfig

_HERE = Path(__file__).parent

#: The dimensions of the turbulence fields: nut and nuTilda, k, epsilon, omega.
_KINEMATIC_VISCOSITY = Dim(length=2, time=-1)
_TURBULENT_KINETIC_ENERGY = Dim(length=2, time=-2)
_DISSIPATION_RATE = Dim(length=2, time=-3)
_SPECIFIC_DISSIPATION_RATE = Dim(time=-1)

#: Laminar 1 x 0.5 x 0.5 duct (inlet, outlet, walls), 16 x 8 x 8 cells, pimpleFoam, two time
#: steps; the develop ``test/solver/incompressibleFluid/preprocess_case`` without its snappyHexMesh
#: input.
LAMINAR_BOX = (
    from_template(_HERE / "laminar_box")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "pimpleFoam",
            "endTime": 0.0002,
            "deltaT": 0.0001,
            "writeInterval": 100,
            "adjustTimeStep": False,
        },
    )
    | write("system/blockMeshDict", LAMINAR_DUCT)
    | LAMINAR
    | configs(TransportPropertiesConfig(nu=0.01))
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
SCALAR_BOX_3X3 = (
    from_template(_HERE / "scalar_box_3x3")
    | write("system/blockMeshDict", scalar_square(3))
    | field("T", dimensions=Dim.TEMPERATURE, internal=273.0, bc={"fixedWalls": ZeroGradientBC()})
    | field(
        "U", dimensions=Dim.VELOCITY, internal=(1.0, 1.0, 1.0), bc={"fixedWalls": ZeroGradientBC()}
    )
)

#: The Laplacian test box on a parallelogram mesh (non-orthogonal faces), 3 subdomains; from
#: develop's ``test/setup_snGrad``.
SCALAR_BOX_5X5 = (
    from_template(_HERE / "scalar_box_5x5")
    | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=0.0,
        bc={"fixedWalls": ZeroGradientBC(), "frontAndBack": EmptyBC()},
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={"fixedWalls": ZeroGradientBC(), "frontAndBack": EmptyBC()},
    )
)

#: Laminar lid-driven cavity, 20 x 20 x 1 cells, neoPimpleFoam; from develop's
#: ``test/setup_pimple``.
LID_DRIVEN_CAVITY_20X20 = (
    from_template(_HERE / "lid_driven_cavity_20x20")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "neoPimpleFoam",
            "executor": "Serial",
            "allocator": "default",
            "endTime": 2,
            "deltaT": 0.005,
            "writeInterval": 400,
        },
    )
    | write("system/blockMeshDict", CAVITY_20X20)
    | LAMINAR
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "movingWall": ZeroGradientBC(),
            "fixedWalls": ZeroGradientBC(),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            "movingWall": FixedValueBC(value=(1.0, 0.0, 0.0)),
            "fixedWalls": FixedValueBC(value=(0.0, 0.0, 0.0)),
            "frontAndBack": EmptyBC(),
        },
    )
)

#: Turbulent k-epsilon box with wall functions, simpleFoam; from develop's
#: ``test/turbulence/setup_kEpsilon``. It also holds the ``0/omega`` the k-omega SST case uses.
RAS_BOX = (
    from_template(_HERE / "ras_box")
    | write("system/blockMeshDict", RAS_CUBE)
    | configs(TransportPropertiesConfig(nu=1e-05))
    | field(
        "epsilon",
        dimensions=_DISSIPATION_RATE,
        internal=8.44e-3,
        bc={
            "fixedWalls": FixedValueBC(value=8.44e-3),
            "inlet": FixedValueBC(value=8.44e-3),
            "outlet": ZeroGradientBC(),
        },
    )
    | field(
        "k",
        dimensions=_TURBULENT_KINETIC_ENERGY,
        internal=9.375e-4,
        bc={
            "fixedWalls": WallFunctionBC(type="kqRWallFunction", value=9.375e-4),
            "inlet": FixedValueBC(value=9.375e-4),
            "outlet": ZeroGradientBC(),
        },
    )
    | field(
        "nut",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=9.375e-6,
        bc={
            "fixedWalls": WallFunctionBC(type="kqRWallFunction", value=9.375e-6),
            "inlet": CalculatedBC(value=9.375e-6),
            "outlet": CalculatedBC(value=9.375e-6),
        },
    )
    | field(
        "omega",
        dimensions=_SPECIFIC_DISSIPATION_RATE,
        internal=100.0,
        bc={
            "fixedWalls": WallFunctionBC(type="omegaWallFunction", value=100.0),
            "inlet": FixedValueBC(value=100.0),
            "outlet": ZeroGradientBC(),
        },
    )
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "fixedWalls": ZeroGradientBC(),
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.5, 0.1, 0.0),
        bc={
            "fixedWalls": NoSlipBC(),
            "inlet": FixedValueBC(value=(0.5, 0.1, 0.0)),
            "outlet": ZeroGradientBC(),
        },
    )
)

#: The k-epsilon box mesh run with the Spalart-Allmaras DDES LES model (nuTilda, nut) and its
#: own schemes and solvers; from develop's ``test/setup_pressureVelocityCoupling``.
LES_BOX = (
    from_template(_HERE / "les_box")
    | write("system/blockMeshDict", RAS_CUBE)
    | field(
        "nut",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=5e-5,
        bc={
            # No typed BC carries the Spalding law's tolerance. GenericBC writes a number as a
            # "uniform" literal, so the tolerance is given as its text.
            "fixedWalls": GenericBC(type="nutUSpaldingWallFunction", tolerance="1e-09", value=5e-5),
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.1),
        },
    )
    | field(
        "nuTilda",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=5e-5,
        bc={
            "fixedWalls": FixedValueBC(value=5e-5),
            "inlet": FixedValueBC(value=5e-5),
            "outlet": FixedValueBC(value=0.1),
        },
    )
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.1,
        bc={
            "fixedWalls": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.1),
            "inlet": ZeroGradientBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(1.0, 1.0, 1.0),
        bc={
            "fixedWalls": NoSlipBC(),
            "outlet": ZeroGradientBC(),
            "inlet": FixedValueBC(value=(1.0, 0.0, 0.0)),
        },
    )
)

#: pitzDaily's two walls.
_PITZ_DAILY_WALLS = ("upperWall", "lowerWall")

#: pitzDaily with the Spalart-Allmaras DDES LES model, pimpleFoam, and every turbulence field
#: (k, epsilon, omega, nut, nuTilda); replaces develop's ``test/setup_saddes``.
PITZ_DAILY = (
    from_template(_HERE / "pitz_daily")
    | write(
        "system/controlDict",
        CONTROL
        | {
            "application": "pimpleFoam",
            "startFrom": "latestTime",
            "endTime": 0.001,
            "deltaT": 5e-05,
            "writeInterval": 20,
            "adjustTimeStep": False,
            "maxCo": 5,
        },
    )
    | configs(TransportPropertiesConfig(nu=1e-05))
    | field(
        "epsilon",
        dimensions=_DISSIPATION_RATE,
        internal=14.855,
        bc={
            "inlet": FixedValueBC(value=14.855),
            "outlet": ZeroGradientBC(),
            **dict.fromkeys(
                _PITZ_DAILY_WALLS, WallFunctionBC(type="epsilonWallFunction", value=14.855)
            ),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "k",
        dimensions=_TURBULENT_KINETIC_ENERGY,
        internal=0.375,
        bc={
            "inlet": FixedValueBC(value=0.375),
            "outlet": ZeroGradientBC(),
            **dict.fromkeys(_PITZ_DAILY_WALLS, WallFunctionBC(type="kqRWallFunction", value=0.375)),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "nut",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=0.0,
        bc={
            "inlet": CalculatedBC(value=0.0),
            "outlet": CalculatedBC(value=0.0),
            **dict.fromkeys(
                _PITZ_DAILY_WALLS, WallFunctionBC(type="nutUSpaldingWallFunction", value=0.0)
            ),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "nuTilda",
        dimensions=_KINEMATIC_VISCOSITY,
        internal=4e-05,
        bc={
            "inlet": FixedValueBC(value=4e-05),
            "outlet": ZeroGradientBC(),
            **dict.fromkeys(_PITZ_DAILY_WALLS, ZeroGradientBC()),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "omega",
        dimensions=_SPECIFIC_DISSIPATION_RATE,
        internal=440.148,
        bc={
            "inlet": FixedValueBC(value=440.148),
            "outlet": ZeroGradientBC(),
            **dict.fromkeys(
                _PITZ_DAILY_WALLS, WallFunctionBC(type="omegaWallFunction", value=440.148)
            ),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "p",
        dimensions=Dim.PRESSURE_KINEMATIC,
        internal=0.0,
        bc={
            "inlet": ZeroGradientBC(),
            "outlet": FixedValueBC(value=0.0),
            **dict.fromkeys(_PITZ_DAILY_WALLS, ZeroGradientBC()),
            "frontAndBack": EmptyBC(),
        },
    )
    | field(
        "U",
        dimensions=Dim.VELOCITY,
        internal=(0.0, 0.0, 0.0),
        bc={
            "inlet": FixedValueBC(value=(10.0, 0.0, 0.0)),
            "outlet": ZeroGradientBC(),
            **dict.fromkeys(_PITZ_DAILY_WALLS, NoSlipBC()),
            "frontAndBack": EmptyBC(),
        },
    )
)
