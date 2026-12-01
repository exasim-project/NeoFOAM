# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for what every linear-solver backend shares: the families and the preconditioner entry.

A late plugin is removed again in the test that registers it, as the registry is global.
"""

from typing import Any, Literal

import pytest
from pydantic import Field, ValidationError

from neofoam.core.field_metadata import advanced
from neofoam.core.plugin_system import PluginSystem, Registered
from neofoam.linear_solvers import (
    GinkgoNative,
    LinearSolver,
    OpenFoamPreconditioner,
    Preconditioner,
)
from neofoam.linear_solvers.openfoam import FoamPCG

# Built before any late plugin is registered, as a slice is.
_GINKGO = Registered(LinearSolver, backend="ginkgo").adapter()
_OPENFOAM = Registered(LinearSolver, backend="openfoam").adapter()


class _Late(OpenFoamPreconditioner):
    """A preconditioner with options registered after the solvers were defined."""

    type: Literal["late"] = Field("late", alias="preconditioner")
    sweeps: int = 1


class _SecondGamg(OpenFoamPreconditioner):
    """A second OpenFOAM preconditioner named ``GAMG``."""

    type: Literal["GAMG"] = Field("GAMG", alias="preconditioner")


def test_solvers_of_a_backend_are_discriminated_on_solver() -> None:
    mapping = _OPENFOAM.json_schema()["discriminator"]["mapping"]
    assert (mapping["PCG"], "Ginkgo" in mapping) == ("#/$defs/FoamPCG", False)


@pytest.mark.parametrize(
    ("union", "solver", "plugin"), [(_GINKGO, "Ginkgo", GinkgoNative), (_OPENFOAM, "PCG", FoamPCG)]
)
def test_a_backend_selects_the_plugin_by_its_name(union: Any, solver: str, plugin: type) -> None:
    assert type(union.validate_python({"solver": solver})) is plugin


@pytest.mark.parametrize(("union", "solver"), [(_GINKGO, "PCG"), (_OPENFOAM, "Ginkgo")])
def test_a_backend_holds_no_solver_of_another_backend(union: Any, solver: str) -> None:
    with pytest.raises(ValidationError, match="union_tag_invalid|does not match|literal_error"):
        union.validate_python({"solver": solver})


def test_a_second_preconditioner_of_the_same_backend_and_name_is_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        Preconditioner.register(_SecondGamg)


def test_unset_controls_stay_out_of_a_dump_without_none() -> None:
    assert FoamPCG(tolerance=1e-06).model_dump(exclude_none=True) == {
        "solver": "PCG",
        "preconditioner": "none",
        "tolerance": 1e-06,
    }


def test_late_preconditioner_reaches_the_solvers_of_its_backend() -> None:
    Preconditioner.register(_Late)
    try:
        block = _OPENFOAM.validate_python(
            {"solver": "PCG", "preconditioner": {"preconditioner": "late", "sweeps": 2}}
        )
    finally:
        PluginSystem.remove_plugin_model("Preconditioner", _Late)
    assert (type(block.preconditioner), block.preconditioner.sweeps) == (_Late, 2)


def test_removed_preconditioner_leaves_the_union() -> None:
    Preconditioner.register(_Late)
    PluginSystem.remove_plugin_model("Preconditioner", _Late)
    with pytest.raises(ValidationError):
        _OPENFOAM.validate_python({"solver": "PCG", "preconditioner": {"preconditioner": "late"}})


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, {"nfLevel": "advanced"}),
        ({"group": "Hierarchy"}, {"nfLevel": "advanced", "nfGroup": "Hierarchy"}),
        ({"default_hint": 64}, {"nfLevel": "advanced", "nfDefaultHint": 64}),
        ({"default_hint": False}, {"nfLevel": "advanced", "nfDefaultHint": False}),
    ],
)
def test_advanced_emits_only_schema_metadata(
    kwargs: dict[str, Any], expected: dict[str, Any]
) -> None:
    assert advanced(None, **kwargs).json_schema_extra == expected
