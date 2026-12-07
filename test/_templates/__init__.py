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
