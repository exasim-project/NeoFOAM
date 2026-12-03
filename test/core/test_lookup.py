# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The lookup steps over literal candidates: the keys of an ``fvSolution`` ``solvers`` dictionary
and classes carrying OpenFOAM aliases, as the lookup sees them after parsing."""

import copy
import pickle
from typing import Any, Callable, ClassVar, Optional

import pytest
from pydantic import BaseModel

from neofoam.core.lookup import (
    Hit,
    Lookup,
    Remembered,
    aliases,
    as_read,
    exact,
    fallback,
    remember_as_read,
)

_SOLVER_KEYS: dict[str, Any] = {"p": {}, "k": {}, "epsilon": {}, "default": {}}


class _Cg:
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {
        "PCG": {},
        "GAMG": {"preconditioner": "Multigrid"},
    }


class _Bicgstab:
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {"PBiCGStab": {}}


_PLUGINS = {"Cg": _Cg, "Bicgstab": _Bicgstab}


@pytest.mark.parametrize(
    ("name", "expected"),
    [("p", Hit("p")), ("U", None)],
)
def test_exact_finds_only_its_own_key(name: str, expected: Optional[Hit]) -> None:
    assert Lookup(_SOLVER_KEYS, (exact,))(name) == expected


def test_fallback_finds_its_key_for_any_name() -> None:
    assert Lookup(_SOLVER_KEYS, (exact, fallback("default")))("T") == Hit("default")


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("GAMG", Hit("Cg", {"preconditioner": "Multigrid"})),
        ("PBiCGStab", Hit("Bicgstab")),
        ("Cg", None),
    ],
)
def test_aliases_finds_the_candidate_listing_the_name(name: str, expected: Optional[Hit]) -> None:
    assert Lookup(_PLUGINS, (aliases("openfoam_aliases"),))(name) == expected


def test_lookup_sees_a_candidate_added_after_it_was_built() -> None:
    plugins: dict[str, Any] = {}
    lookup = Lookup(plugins, (exact, aliases("openfoam_aliases")))
    plugins["Cg"] = _Cg
    assert lookup("PCG") == Hit("Cg")


class _CgModel(Remembered):
    solver: str = "Cg"
    preconditioner: str = "none"


def test_as_read_gives_the_input_of_an_unchanged_model() -> None:
    read = {"solver": "GAMG"}
    model = remember_as_read(read, _CgModel(preconditioner="Multigrid"))
    assert as_read(model) == {"solver": "GAMG"}


def test_as_read_gives_a_changed_model_itself() -> None:
    model = remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid"))
    model.preconditioner = "Jacobi"
    assert as_read(model) is model


def test_as_read_ignores_a_later_change_to_the_input() -> None:
    read = {"solver": "GAMG"}
    model = remember_as_read(read, _CgModel(preconditioner="Multigrid"))
    read["solver"] = "PCG"
    assert as_read(model) == {"solver": "GAMG"}


def test_as_read_gives_a_copy_a_caller_may_change() -> None:
    model = remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid"))
    as_read(model)["solver"] = "PCG"
    assert as_read(model) == {"solver": "GAMG"}


def _pickled(model: _CgModel) -> _CgModel:
    """``model`` after a pickle round trip, as a worker process gets it."""
    copied: _CgModel = pickle.loads(pickle.dumps(model))
    return copied


_COPIES: list[Callable[[_CgModel], _CgModel]] = [
    _CgModel.model_copy,
    copy.deepcopy,
    _pickled,
]


@pytest.mark.parametrize("copied", _COPIES)
def test_as_read_gives_the_input_of_an_unchanged_copy(
    copied: Callable[[_CgModel], _CgModel],
) -> None:
    model = remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid"))
    assert as_read(copied(model)) == {"solver": "GAMG"}


@pytest.mark.parametrize("copied", _COPIES)
def test_as_read_gives_a_changed_copy_itself(copied: Callable[[_CgModel], _CgModel]) -> None:
    model = copied(remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid")))
    model.preconditioner = "Jacobi"
    assert as_read(model) is model


def test_as_read_keeps_the_input_of_the_original_when_a_copy_changes() -> None:
    model = remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid"))
    model.model_copy().preconditioner = "Jacobi"
    assert as_read(model) == {"solver": "GAMG"}


def test_remembered_model_equals_the_same_model_built_directly() -> None:
    model = remember_as_read({"solver": "GAMG"}, _CgModel(preconditioner="Multigrid"))
    assert model == _CgModel(preconditioner="Multigrid")


class _PlainCgModel(BaseModel):
    preconditioner: str = "none"


def test_remember_as_read_rejects_a_model_that_cannot_hold_its_input() -> None:
    with pytest.raises(TypeError, match="_PlainCgModel"):
        remember_as_read({"solver": "GAMG"}, _PlainCgModel())
