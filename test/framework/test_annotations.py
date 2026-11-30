# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Model[X]`` is the ``Annotated[X, "models"]`` injection marker under another spelling."""

from typing import Annotated, get_type_hints

from neofoam.framework.annotations import Model
from neofoam.framework.context import Context
from neofoam.framework.dependency_resolver import DependencyResolver


class _State:
    pass


def _takes_model(state: Model[_State]) -> _State:
    return state


def test_model_alias_is_annotated_models_marker() -> None:
    hints = get_type_hints(_takes_model, include_extras=True)

    assert hints["state"] == Annotated[_State, "models"]


def test_model_alias_injects_from_context_models() -> None:
    state = _State()
    ctx = Context(fields={}, models={"state": state}, mesh={})

    kwargs = DependencyResolver().resolve_arguments(_takes_model, ctx)

    assert kwargs == {"state": state}
