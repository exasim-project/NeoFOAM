# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A plugin family whose discriminator value is resolved through lookup steps.

The families are registered here, under names no other test uses: the plugin registry is
global and keyed by the family's class name.
"""

from typing import Annotated, Any, ClassVar, Literal, Optional, Union

import pytest
from pydantic import BaseModel, Field, create_model

from neofoam.core.lookup import Hit, Lookup, Remembered, aliases, exact
from neofoam.core.plugin_system import PluginSystem


@PluginSystem.register(
    discriminator_variable="smoother",
    discriminator="smoother_type",
    lookup=(exact, aliases("openfoam_aliases")),
)
class AliasedSmoother(BaseModel):
    pass


@AliasedSmoother.register
class GaussSeidelConfig(Remembered):
    openfoam_aliases: ClassVar[dict[str, dict[str, Any]]] = {
        "symGaussSeidel": {"symmetric": True},
    }
    smoother_type: Literal["GaussSeidel"] = "GaussSeidel"
    symmetric: bool = False
    sweeps: int = 1


@AliasedSmoother.register
class JacobiConfig(Remembered):
    smoother_type: Literal["Jacobi"] = "Jacobi"


@PluginSystem.register(discriminator_variable="smoother", discriminator="smoother_type")
class ExactSmoother(BaseModel):
    pass


ExactSmoother.register(GaussSeidelConfig)
ExactSmoother.register(JacobiConfig)


def _plain_family(name: str) -> Any:
    """The extensible model ``name`` would have as a bare discriminated union of the plugins."""
    union: Any = Annotated[
        Union[GaussSeidelConfig, JacobiConfig], Field(discriminator="smoother_type")
    ]
    return create_model(f"{name}ExtensibleModel", smoother=(union, ...), __base__=BaseModel)


def test_lookup_validates_an_alias_with_its_defaults() -> None:
    model = AliasedSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]
    assert model.smoother == GaussSeidelConfig(symmetric=True)


def test_lookup_keeps_entries_written_over_the_alias_defaults() -> None:
    model = AliasedSmoother.create(  # type: ignore[attr-defined]
        smoother={"smoother_type": "symGaussSeidel", "symmetric": False}
    )
    assert model.smoother.symmetric is False


def test_lookup_dumps_an_unchanged_alias_as_read() -> None:
    model = AliasedSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]
    assert model.model_dump() == {"smoother": {"smoother_type": "symGaussSeidel"}}


def test_lookup_dumps_a_changed_alias_under_the_plugin_name() -> None:
    model = AliasedSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]
    model.smoother.sweeps = 2
    assert model.model_dump()["smoother"]["smoother_type"] == "GaussSeidel"


def _symmetric_by_name(name: str, lookup: Lookup) -> Optional[Hit]:
    """``GaussSeidel`` as itself, symmetric."""
    return Hit(name, {"symmetric": True}) if name == "GaussSeidel" else None


def test_lookup_keeps_the_defaults_of_a_hit_under_the_same_name() -> None:
    @PluginSystem.register(
        discriminator_variable="smoother",
        discriminator="smoother_type",
        lookup=(_symmetric_by_name, exact),
    )
    class SymmetricSmoother(BaseModel):
        pass

    SymmetricSmoother.register(GaussSeidelConfig)
    model = SymmetricSmoother.create(smoother={"smoother_type": "GaussSeidel"})  # type: ignore[attr-defined]
    assert model.smoother.symmetric is True


@pytest.mark.parametrize("mode", ["validation", "serialization"])
@pytest.mark.parametrize("family", [ExactSmoother, AliasedSmoother])
def test_family_schema_is_the_bare_union(family: Any, mode: str) -> None:
    expected = _plain_family(family.__name__).model_json_schema(mode=mode)
    assert family.plugin_model.model_json_schema(mode=mode) == expected


def test_exact_family_rejects_an_alias() -> None:
    with pytest.raises(ValueError, match="symGaussSeidel"):
        ExactSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]


def test_lookup_finds_the_alias_of_a_plugin_registered_late() -> None:
    @PluginSystem.register(
        discriminator_variable="smoother",
        discriminator="smoother_type",
        lookup=(exact, aliases("openfoam_aliases")),
    )
    class LateSmoother(BaseModel):
        pass

    LateSmoother.register(JacobiConfig)
    LateSmoother.create(smoother={"smoother_type": "Jacobi"})  # type: ignore[attr-defined]
    LateSmoother.register(GaussSeidelConfig)
    model = LateSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]
    assert model.smoother == GaussSeidelConfig(symmetric=True)


def test_removing_a_plugin_keeps_the_lookup() -> None:
    @PluginSystem.register(
        discriminator_variable="smoother",
        discriminator="smoother_type",
        lookup=(exact, aliases("openfoam_aliases")),
    )
    class ShrinkingSmoother(BaseModel):
        pass

    ShrinkingSmoother.register(GaussSeidelConfig)
    ShrinkingSmoother.register(JacobiConfig)
    PluginSystem.remove_plugin_model("ShrinkingSmoother", JacobiConfig)
    model = ShrinkingSmoother.create(smoother={"smoother_type": "symGaussSeidel"})  # type: ignore[attr-defined]
    assert model.smoother == GaussSeidelConfig(symmetric=True)
