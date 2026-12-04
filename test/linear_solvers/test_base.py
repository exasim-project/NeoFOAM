# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for what every linear-solver backend shares: the keyed registries, the preconditioner entry.

A late plugin is removed again in the test that registers it, as the registries are global.
"""

from typing import Any, Literal

import pytest
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from linear_solvers._helpers import _solvers_of
from neofoam.core.field_metadata import advanced
from neofoam.linear_solvers import (
    PRECONDITIONERS,
    SOLVERS,
    PreconditionerPlugin,
    find_plugin,
    key_of,
    linear_solver,
    preconditioner,
)
from neofoam.linear_solvers.ginkgo.preconditioners import Ic, Jacobi, Multigrid
from neofoam.linear_solvers.ginkgo.solvers import Cg, Ginkgo, Ir
from neofoam.linear_solvers.openfoam import preconditioners, solvers
from neofoam.linear_solvers.openfoam.preconditioners import OpenFoamBackend
from neofoam.linear_solvers.openfoam.solvers import PCG

# Built before any late plugin is registered, as a slice is.
_GINKGO = _solvers_of("ginkgo")
_OPENFOAM = _solvers_of("openfoam")


class _Late(PreconditionerPlugin):
    """A preconditioner with options registered after the solvers were defined."""

    model_config = ConfigDict(populate_by_name=True)

    backend: OpenFoamBackend = "openfoam"
    type: Literal["late"] = Field("late", alias="preconditioner")
    sweeps: int = 1


class _SecondGamg(PreconditionerPlugin):
    """A second OpenFOAM preconditioner named ``GAMG``."""

    backend: OpenFoamBackend = "openfoam"
    type: Literal["GAMG"] = Field("GAMG", alias="preconditioner")


@pytest.mark.parametrize(
    ("registry", "key", "plugin"),
    [
        (SOLVERS, "openfoam.GAMG", solvers.GAMG),
        (PRECONDITIONERS, "openfoam.GAMG", preconditioners.GAMG),
        (SOLVERS, "openfoam.smoothSolver", solvers.smoothSolver),
        (SOLVERS, "ginkgo.Ginkgo", Ginkgo),
    ],
)
def test_a_plugin_is_registered_under_its_backend_and_name(
    registry: dict[str, type], key: str, plugin: type
) -> None:
    assert registry[key] is plugin


@pytest.mark.parametrize(
    ("registry", "name", "expected"),
    [
        (SOLVERS, "Cg", (Cg, {})),
        (SOLVERS, "PCG", (Cg, {})),
        (SOLVERS, "GAMG", (Cg, {"preconditioner": "Multigrid"})),
        (SOLVERS, "smoothSolver", (Ir, {})),
        (SOLVERS, "PPCG", None),
        (PRECONDITIONERS, "DIC", (Ic, {})),
        (PRECONDITIONERS, "diagonal", (Jacobi, {})),
        (PRECONDITIONERS, "GAMG", (Multigrid, {})),
        (PRECONDITIONERS, "FDIC", None),
    ],
)
def test_find_plugin_resolves_an_openfoam_name_to_its_ginkgo_equivalent(
    registry: dict[str, type], name: str, expected: Any
) -> None:
    assert find_plugin(registry, "ginkgo", name) == expected


def test_solvers_of_a_backend_are_discriminated_on_solver() -> None:
    mapping = _OPENFOAM.json_schema()["discriminator"]["mapping"]
    assert (mapping["PCG"], "Ginkgo" in mapping) == ("#/$defs/PCG", False)


@pytest.mark.parametrize(
    ("union", "solver", "plugin"), [(_GINKGO, "Ginkgo", Ginkgo), (_OPENFOAM, "PCG", PCG)]
)
def test_a_backend_selects_the_plugin_by_its_name(union: Any, solver: str, plugin: type) -> None:
    assert type(union.validate_python({"solver": solver})) is plugin


@pytest.mark.parametrize(("union", "solver"), [(_GINKGO, "PPCG"), (_OPENFOAM, "Ginkgo")])
def test_a_backend_holds_no_solver_of_another_backend(union: Any, solver: str) -> None:
    with pytest.raises(ValidationError, match="no .* plugin is registered"):
        union.validate_python({"solver": solver})


def test_a_second_preconditioner_of_the_same_backend_and_name_is_refused() -> None:
    with pytest.raises(ValueError, match="already registered"):
        preconditioner(_SecondGamg)
    assert PRECONDITIONERS["openfoam.GAMG"] is preconditioners.GAMG


class _PlainSolver(BaseModel):
    """A solver that cannot keep the input it was read from."""

    backend: OpenFoamBackend = "openfoam"
    solver: Literal["plain"] = "plain"


class _PlainPreconditioner(BaseModel):
    """A preconditioner that cannot keep the input it was read from."""

    backend: OpenFoamBackend = "openfoam"
    type: Literal["plain"] = Field("plain", alias="preconditioner")


@pytest.mark.parametrize(
    ("register", "plugin", "registry", "base"),
    [
        (linear_solver, _PlainSolver, SOLVERS, "LinearSolverPlugin"),
        (preconditioner, _PlainPreconditioner, PRECONDITIONERS, "PreconditionerPlugin"),
    ],
)
def test_a_plugin_that_cannot_keep_its_input_is_refused(
    register: Any, plugin: type, registry: dict[str, type], base: str
) -> None:
    """Read under an OpenFOAM name, it would dump under its own name, which OpenFOAM cannot read."""
    with pytest.raises(TypeError, match=f"must derive from {base}"):
        register(plugin)
    assert "openfoam.plain" not in registry


def test_unset_controls_stay_out_of_a_dump_without_none() -> None:
    assert PCG(tolerance=1e-06).model_dump(exclude_none=True) == {
        "solver": "PCG",
        "preconditioner": "none",
        "tolerance": 1e-06,
    }


def test_late_preconditioner_reaches_the_solvers_of_its_backend() -> None:
    preconditioner(_Late)
    try:
        block = _OPENFOAM.validate_python(
            {"solver": "PCG", "preconditioner": {"preconditioner": "late", "sweeps": 2}}
        )
    finally:
        del PRECONDITIONERS[key_of(_Late, "type")]
    assert (type(block.preconditioner), block.preconditioner.sweeps) == (_Late, 2)


def test_removed_preconditioner_leaves_the_union() -> None:
    preconditioner(_Late)
    del PRECONDITIONERS[key_of(_Late, "type")]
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
