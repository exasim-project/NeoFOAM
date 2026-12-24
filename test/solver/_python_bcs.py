# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case steps that give patches OpenFOAM's boundary conditions, or the Python ones."""

from typing import Any

from neofoam.tooling.casebuild import Pipeline, empty, patch

#: The entries of each patch of each field.
Boundaries = dict[str, dict[str, dict[str, Any]]]


def boundary_conditions(boundaries: Boundaries, python: bool) -> Pipeline:
    """Write ``boundaries`` as OpenFOAM's conditions, or switched to the Python ones.

    The start values of a ``mixed`` patch are zero, so a solver that never evaluates the
    conditions fails its comparison.
    """
    case = empty()
    for field, patches in boundaries.items():
        zero = "(0 0 0)" if field == "U" else "0"
        start = {name: f"uniform {zero}" for name in ("refValue", "refGradient", "value")}
        for name, entries in patches.items():
            if python:
                kind = {"type": "mixed", "bc_type": entries["type"]}
                entries = start | {"valueFraction": "uniform 1"} | entries | kind
            elif entries["type"] in ("pressureInletVelocity", "inletOutlet"):
                entries = {"value": f"uniform {zero}"} | entries
            case = case | patch(f"0/{field}", {f"boundaryField.{name}": entries})
    return case
