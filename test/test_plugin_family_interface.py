# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Tests every model plugin family shares: registration, natives, specs and the plugin model.

Parametrized over the families (viscosityModel, momentumTransportModel); the
family-specific checks (fallback and unregistered names, ``family_of``) stay in
``test/viscosity/test_interface.py`` and ``test/turbulence/test_interface.py``.
Expected members are derived from the *actually registered* names and from each
area's discovered cases, never from string literals: adding a native model (with
its case) extends these checks automatically.
"""

from typing import Any, Union, get_args, get_origin

import pytest
from pydantic import BaseModel
from turbulence.conftest import CASES as TURBULENCE_CASES
from viscosity.conftest import CASES as VISCOSITY_CASES

# Importing the packages registers the bundled natives (Newtonian, laminar).
import neofoam.turbulence  # noqa: F401
import neofoam.viscosity  # noqa: F401
from neofoam.core.plugin_system import PluginSystem
from neofoam.framework.model import ModelSpec
from neofoam.turbulence.momentumTransport import momentumTransportModel
from neofoam.viscosity.viscosityModel import viscosityModel

#: Per family name: the interface class and the area's discovered cases.
FAMILIES: dict[str, tuple[Any, list[Any]]] = {
    "viscosityModel": (viscosityModel, VISCOSITY_CASES),
    "momentumTransportModel": (momentumTransportModel, TURBULENCE_CASES),
}


def _native_names(cases: list[Any]) -> set[str]:
    """The model names of the cases that resolve to a native model."""
    return {c.selection["model_name"] for c in cases if c.selection["resolves_to"] == "native"}


@pytest.mark.parametrize("family", FAMILIES)
def test_family_registered_in_plugin_system(family: str) -> None:
    assert PluginSystem.get_registered(family) is not None


@pytest.mark.parametrize("family", FAMILIES)
def test_native_case_models_are_registered(family: str) -> None:
    interface, cases = FAMILIES[family]
    assert _native_names(cases) <= set(interface.registered_names())


@pytest.mark.parametrize("family", FAMILIES)
def test_all_specs_returns_model_spec_objects(family: str) -> None:
    interface, _ = FAMILIES[family]
    specs = interface.all_specs()
    assert specs, "expected at least one registered spec"
    assert all(isinstance(spec, ModelSpec) for spec in specs)


def _union_members(annotation: Any) -> tuple[Any, ...]:
    # A single-member Union collapses to the bare type, so normalize both forms.
    return get_args(annotation) if get_origin(annotation) is Union else (annotation,)


@pytest.mark.parametrize("family", FAMILIES)
def test_plugin_model_is_discriminated_union(family: str) -> None:
    """The interface exposes a pydantic model whose ``model`` field discriminates
    over every registered model of the family by ``model_type``."""
    interface, _ = FAMILIES[family]
    plugin_model = interface.plugin_model
    assert isinstance(plugin_model, type)
    assert issubclass(plugin_model, BaseModel)

    field = plugin_model.model_fields["model"]
    assert field.discriminator == "model_type"

    member_types = {
        get_args(member.model_fields["model_type"].annotation)[0]
        for member in _union_members(field.annotation)
    }
    assert set(interface.registered_names()) <= member_types


@pytest.mark.parametrize("family", FAMILIES)
def test_plugin_model_dispatches_by_discriminator(family: str) -> None:
    """Validation selects the right variant purely from the discriminator."""
    interface, _ = FAMILIES[family]
    name = interface.registered_names()[0]

    instance = interface.create(model={"model_type": name})

    assert instance.model.model_type == name
