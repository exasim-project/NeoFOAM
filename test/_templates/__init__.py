# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case templates for tests, each named after the develop case it was taken from.

A test starts from a template and patches what it needs::

    PREPROCESS_CASE | patch("system/fvSchemes", **{"laplacianSchemes.default": "Gauss linear"})

Every entry is written out: no regex keys and no ``$``/``#`` macros
(``test/test_templates.py`` checks this), so ``patch`` can edit any file.
"""

from pathlib import Path

from neofoam.tooling.casebuild import from_template

_HERE = Path(__file__).parent

#: Laminar 1 x 0.5 x 0.5 duct (inlet, outlet, walls), 16 x 8 x 8 cells, pimpleFoam, two time
#: steps; from ``test/solver/incompressibleFluid/preprocess_case`` without its snappyHexMesh input.
PREPROCESS_CASE = from_template(_HERE / "preprocess_case")

#: Laplacian test box (``scale 1``, 3 x 3 x 1 cells) with T, U, Gamma, mu and rho; from
#: ``test/setup_compatibility``. The other operator setups in ``_cases/cpp.py`` patch it.
SETUP_COMPATIBILITY = from_template(_HERE / "setup_compatibility")

#: The Laplacian test box on a parallelogram mesh (non-orthogonal faces), 3 subdomains; from
#: ``test/setup_snGrad``.
SETUP_SN_GRAD = from_template(_HERE / "setup_snGrad")

#: Laminar lid-driven cavity, 20 x 20 x 1 cells, neoPimpleFoam; from ``test/setup_pimple``.
SETUP_PIMPLE = from_template(_HERE / "setup_pimple")

#: Turbulent k-epsilon box with wall functions, simpleFoam; from
#: ``test/turbulence/setup_kEpsilon``. It also holds the ``0/omega`` the k-omega SST case uses.
SETUP_K_EPSILON = from_template(_HERE / "setup_kEpsilon")

#: The k-epsilon box run with the Spalart-Allmaras DDES LES model and its own schemes and
#: solvers; from ``test/setup_pressureVelocityCoupling``.
SETUP_PRESSURE_VELOCITY_COUPLING = from_template(_HERE / "setup_pressureVelocityCoupling")

#: pitzDaily with the Spalart-Allmaras DDES LES model, pimpleFoam; from ``test/setup_saddes``.
SETUP_SADDES = from_template(_HERE / "setup_saddes")

#: pitzDaily with the Spalart-Allmaras DDES LES model, pimpleFoam, and every turbulence field
#: (k, epsilon, omega, nut, nuTilda); from ``test/setup_saddes``.
PITZ_DAILY = from_template(_HERE / "pitz_daily")
