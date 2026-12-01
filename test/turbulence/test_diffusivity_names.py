# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The native NeoN diffusivities are named after the laplacian keys the operations declare.

NeoN's laplacian looks its scheme up as ``laplacian(<gamma.name>,<field.name>)``. An
unnamed ``interpolate`` result is called ``interpolated_<source>`` (``interpolated_tmp``
for an arithmetic source), a key no ``fvSchemes`` declares, so each model interpolates
through ``_interpolate_as`` with the declared name. A mismatch only shows on a case whose
``laplacianSchemes`` has no ``default``; this checks it without a NeoN runtime, by reading
the name literals from the model sources. The run under ``default none`` is
``test/solver/incompressibleFluidNeoN/test_laplacian_default_none.py``.
"""

import ast
import importlib
import inspect

import pytest

#: Each model's interpolation names; the laplacian key each feeds is
#: ``laplacian(<name>,<field>)``, e.g. ``laplacian(DkEff,k)``.
MODELS = {
    "laminar": {"nuEff"},
    "kEpsilon": {"nuEff", "DkEff", "DepsilonEff"},
    "kOmegaSST": {"nuEff", "DkEff", "DomegaEff"},
    "spalartAllmaras": {"nuEff", "DnuTildaEff"},
}


def _interpolation_names(module: str) -> set[str | None]:
    """The name of every interpolation in ``module``; ``None`` for an unnamed one."""
    source = inspect.getsource(importlib.import_module(f"neofoam.turbulence.models.{module}"))
    names: set[str | None] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Attribute) and node.func.attr == "interpolate":
            names.add(None)
        elif isinstance(node.func, ast.Name) and node.func.id == "_interpolate_as":
            name = node.args[2]
            names.add(name.value if isinstance(name, ast.Constant) else None)
    return names


@pytest.mark.parametrize(("module", "expected"), MODELS.items(), ids=list(MODELS))
def test_model_names_every_interpolation(module: str, expected: set[str]) -> None:
    assert _interpolation_names(module) == expected
