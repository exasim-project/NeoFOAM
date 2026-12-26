# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The dictionaries the mesh and region cases of ``bindings``, ``io`` and ``tools`` share.

A case no solver runs needs a ``controlDict``, an ``fvSchemes`` and an ``fvSolution`` to open
its mesh and read its fields: :func:`static_case` writes the three, for the default region or
a named one::

    empty() | static_case() | static_case("solid") | block_mesh(...)
"""

from _templates.control import CONTROL
from neofoam.tooling.casebuild import Pipeline, empty, write

#: The ``controlDict`` of a case no solver runs: one step of 1 s, written with 12 digits.
STATIC_CONTROL: dict[str, object] = CONTROL | {
    "application": "none",
    "endTime": 1,
    "deltaT": 1,
    "writeInterval": 1,
    "writePrecision": 12,
}

#: ``fvSchemes`` for a transient Laplacian of a scalar: Euler, Gauss linear, corrected.
LAPLACIAN_SCHEMES: dict[str, object] = {
    "ddtSchemes": {"default": "Euler"},
    "gradSchemes": {"default": "Gauss linear"},
    "divSchemes": {"default": "none"},
    "laplacianSchemes": {"default": "Gauss linear corrected"},
    "interpolationSchemes": {"default": "linear"},
    "snGradSchemes": {"default": "corrected"},
}

#: ``fvSolution`` with one solver: T by PCG with DIC, to 1e-6.
T_SOLUTION: dict[str, object] = {
    "solvers": {"T": {"solver": "PCG", "preconditioner": "DIC", "tolerance": 1e-06, "relTol": 0}}
}


def static_case(region: str = "") -> Pipeline:
    """:data:`LAPLACIAN_SCHEMES` and :data:`T_SOLUTION` of *region* (the default region
    without), and the case's :data:`STATIC_CONTROL` with the default region."""
    system = f"system/{region}/" if region else "system/"
    pipeline = (
        empty()
        | write(f"{system}fvSchemes", LAPLACIAN_SCHEMES)
        | write(f"{system}fvSolution", T_SOLUTION)
    )
    return pipeline if region else pipeline | write("system/controlDict", STATIC_CONTROL)
