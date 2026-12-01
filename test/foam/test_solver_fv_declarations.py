# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the ``fvSchemes`` / ``fvSolution`` entries the application solvers declare.

The declarations are what ``configurations(solver)`` and the MCP export, and what
``write_configs`` treats as owned: two slices of one file that declare the same entry
must agree on it, so a key is declared by one slice only.
"""

from typing import Any

import pytest
from pydantic import BaseModel

from neofoam.solver.incompressibleFluid.models.boussinesq import BoussinesqFvSchemes
from neofoam.solver.incompressibleFluid.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSchemes,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleNeoNFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.simpleAlgorithm import (
    SimpleNeoNFvSolution,
)


def _declared_scheme_keys(schemes: Any) -> set[tuple[str, str]]:
    """Every (section, key) a ``fvSchemes`` slice declares."""
    keys: set[tuple[str, str]] = set()
    for section, info in schemes.model_fields.items():
        if isinstance(info.annotation, type) and issubclass(info.annotation, BaseModel):
            keys |= {(section, entry.alias) for entry in info.annotation.model_fields.values()}
    return keys


@pytest.mark.parametrize(
    ("spec_slice", "section", "expected"),
    [
        (
            PimpleNeoNFvSolution,
            "PIMPLE",
            {
                "nOuterCorrectors",
                "nCorrectors",
                "nNonOrthogonalCorrectors",
                "pRefCell",
                "pRefValue",
            },
        ),
        (SimpleNeoNFvSolution, "SIMPLE", {"nNonOrthogonalCorrectors", "pRefCell", "pRefValue"}),
    ],
)
def test_neon_slice_declares_the_controls_its_loop_reads(
    spec_slice: Any, section: str, expected: set[str]
) -> None:
    schema = spec_slice.model_json_schema()
    ref = schema["properties"][section]["$ref"].rsplit("/", 1)[1]
    assert set(schema["$defs"][ref]["properties"]) == expected


def test_boussinesq_schemes_leave_the_pimple_keys_to_pimple() -> None:
    assert (
        _declared_scheme_keys(BoussinesqFvSchemes) & _declared_scheme_keys(PimpleFvSchemes) == set()
    )
