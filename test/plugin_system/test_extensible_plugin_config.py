"""
Test for an extensible plugin config system using pydantic discriminated unions
and a registry pattern.
Refactored to use a generic registry and factory for multiple extensible models.
"""

from typing import Annotated, Any, ClassVar, Literal

import pytest
from pydantic import BaseModel, TypeAdapter, ValidationError

from neofoam.core.plugin_system import PluginSystem, Registered


@PluginSystem.register(discriminator_variable="shape", discriminator="shape_type")
class ShapeInterface(BaseModel):
    color: str


@ShapeInterface.register
class CircleConfig(BaseModel):
    shape_type: Literal["circle"]
    radius: float


@ShapeInterface.register
class SquareConfig(BaseModel):
    shape_type: Literal["square"]
    side: float


@ShapeInterface.register
class RectangleConfig(BaseModel):
    shape_type: Literal["rectangle"]
    width: float
    height: float


# Extensible types (added in tests)
class TriangleConfig(BaseModel):
    shape_type: Literal["triangle"]
    base: float
    height: float


class PolygonConfig(BaseModel):
    shape_type: Literal["polygon"]
    sides: int
    length: float


Shape = ShapeInterface.plugin_model  # type: ignore[attr-defined]


def test_valid_configs_n_models() -> None:
    m1 = Shape(shape={"shape_type": "circle", "radius": 2.5}, color="red")
    assert m1.shape.radius == 2.5
    m2 = Shape(shape={"shape_type": "square", "side": 4.0}, color="blue")
    assert m2.shape.side == 4.0
    m3 = Shape(shape={"shape_type": "rectangle", "width": 3.0, "height": 6.0}, color="green")
    assert m3.shape.width == 3.0
    assert m3.shape.height == 6.0


def test_invalid_config_n_models() -> None:
    with pytest.raises(ValidationError):
        Shape(shape={"shape_type": "circle"}, color="bad")  # missing 'radius'
    with pytest.raises(ValidationError):
        Shape(shape={"shape_type": "square", "radius": 2.0}, color="bad")  # wrong field


def test_extensibility_n_models() -> None:
    ShapeInterface.register(TriangleConfig)
    m4: Any = ShapeInterface.create(  # type: ignore[attr-defined]
        shape={"shape_type": "triangle", "base": 3.0, "height": 4.0}, color="yellow"
    )
    assert m4.shape.base == 3.0
    assert m4.shape.height == 4.0
    assert m4.shape.shape_type == "triangle"

    ShapeInterface.register(PolygonConfig)
    m5: Any = ShapeInterface.create(  # type: ignore[attr-defined]
        shape={"shape_type": "polygon", "sides": 5, "length": 2.0}, color="purple"
    )
    assert m5.shape.sides == 5
    assert m5.shape.length == 2.0
    assert m5.shape.shape_type == "polygon"

    assert PluginSystem.remove_plugin_model("ShapeInterface", TriangleConfig) is True
    assert PluginSystem.remove_plugin_model("ShapeInterface", PolygonConfig) is True


def test_json_schema() -> None:
    Shape = ShapeInterface.plugin_model  # type: ignore[attr-defined]
    schema = Shape.model_json_schema()
    discriminator = schema["properties"]["shape"]["discriminator"]
    assert discriminator["propertyName"] == "shape_type"
    mapping = discriminator["mapping"]
    assert "circle" in mapping
    assert "square" in mapping
    assert "rectangle" in mapping
    assert "triangle" not in mapping
    assert "polygon" not in mapping

    ShapeInterface.register(TriangleConfig)
    Shape = ShapeInterface.plugin_model  # type: ignore[attr-defined]
    schema = Shape.model_json_schema()
    mapping = schema["properties"]["shape"]["discriminator"]["mapping"]
    assert "triangle" in mapping
    assert "polygon" not in mapping

    ShapeInterface.register(PolygonConfig)
    Shape = ShapeInterface.plugin_model  # type: ignore[attr-defined]
    schema = Shape.model_json_schema()
    mapping = schema["properties"]["shape"]["discriminator"]["mapping"]
    assert "polygon" in mapping

    assert PluginSystem.remove_plugin_model("ShapeInterface", TriangleConfig) is True
    assert PluginSystem.remove_plugin_model("ShapeInterface", PolygonConfig) is True


def test_plugin_registry() -> None:
    ShapeInterface.register(TriangleConfig)
    ShapeInterface.register(PolygonConfig)
    registry = PluginSystem.get_registered("ShapeInterface")
    assert registry is not None
    plugin_names = [cls.__name__ for cls in registry.plugin_registry]
    assert "CircleConfig" in plugin_names
    assert "SquareConfig" in plugin_names
    assert "RectangleConfig" in plugin_names
    assert "TriangleConfig" in plugin_names
    assert "PolygonConfig" in plugin_names

    assert PluginSystem.remove_plugin_model("ShapeInterface", TriangleConfig) is True
    assert PluginSystem.remove_plugin_model("ShapeInterface", PolygonConfig) is True


@PluginSystem.register(discriminator_variable="animal", discriminator="animal_type")
class AnimalInterface(BaseModel):
    color: str


@AnimalInterface.register
class Dog(BaseModel):
    animal_type: Literal["dog"]


@AnimalInterface.register
class Cat(BaseModel):
    animal_type: Literal["cat"]


def test_list_plugins() -> None:
    ShapeInterface.register(TriangleConfig)
    ShapeInterface.register(PolygonConfig)
    plugins = PluginSystem.list_plugins()
    assert "ShapeInterface" in plugins
    shape_plugin_names = [cls.__name__ for cls in plugins["ShapeInterface"]]
    assert "CircleConfig" in shape_plugin_names
    assert "SquareConfig" in shape_plugin_names
    assert "RectangleConfig" in shape_plugin_names
    assert "TriangleConfig" in shape_plugin_names
    assert "PolygonConfig" in shape_plugin_names

    assert PluginSystem.remove_plugin_model("ShapeInterface", TriangleConfig) is True
    assert PluginSystem.remove_plugin_model("ShapeInterface", PolygonConfig) is True

    animal_plugin_names = [cls.__name__ for cls in plugins["AnimalInterface"]]
    assert "Dog" in animal_plugin_names
    assert "Cat" in animal_plugin_names


@PluginSystem.register(discriminator_variable="widget", discriminator="widget_type")
class WidgetInterface(BaseModel):
    color: str


def test_a_second_class_cannot_claim_a_registered_family_name() -> None:
    """The registry is keyed by class name: a clash must be loud, not a silent takeover."""
    impostor = type("WidgetInterface", (BaseModel,), {"__module__": "other_package.widgets"})

    with pytest.raises(ValueError) as excinfo:
        PluginSystem.register(discriminator_variable="widget", discriminator="widget_type")(
            impostor
        )

    message = str(excinfo.value)
    assert "WidgetInterface" in message
    assert WidgetInterface.__module__ in message
    assert "other_package.widgets" in message
    registry = PluginSystem.get_registered("WidgetInterface")
    assert registry is not None
    assert registry.base_cls is WidgetInterface


def test_registering_the_same_class_again_is_tolerated() -> None:
    """A module reload re-runs the decorator on its own base class; that stays a no-op."""
    PluginSystem.register(discriminator_variable="widget", discriminator="widget_type")(
        WidgetInterface
    )

    registry = PluginSystem.get_registered("WidgetInterface")
    assert registry is not None
    assert registry.base_cls is WidgetInterface


@PluginSystem.register(discriminator_variable="engine", discriminator="name", key=("backend",))
class EngineInterface(BaseModel):
    """A keyed family: a plugin is identified by its backend and its name."""


class _EngineNone(BaseModel):
    backend: ClassVar[str] = "one"
    name: Literal["none"] = "none"


class _OtherEngineNone(BaseModel):
    backend: ClassVar[str] = "other"
    name: Literal["none"] = "none"


EngineInterface.register(_EngineNone)  # type: ignore[attr-defined]
EngineInterface.register(_OtherEngineNone)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("attrs", "expected"),
    [
        ({"backend": "one"}, [_EngineNone]),
        ({"backend": "other"}, [_OtherEngineNone]),
        ({"backend": "third"}, []),
    ],
)
def test_a_keyed_family_selects_its_plugins_by_class_attribute(
    attrs: dict[str, str], expected: list[type]
) -> None:
    registry = PluginSystem.get_registered("EngineInterface")
    assert registry is not None
    assert registry.select(**attrs) == expected


def test_a_keyed_family_refuses_a_duplicate_backend_and_name() -> None:
    class _DuplicateNone(BaseModel):
        backend: ClassVar[str] = "one"
        name: Literal["none"] = "none"

    with pytest.raises(ValueError, match="already registered"):
        EngineInterface.register(_DuplicateNone)  # type: ignore[attr-defined]
    registry = PluginSystem.get_registered("EngineInterface")
    assert registry is not None
    assert registry.plugin_registry == [_EngineNone, _OtherEngineNone]


def test_removing_a_keyed_plugin_leaves_the_others() -> None:
    class _LateEngine(BaseModel):
        backend: ClassVar[str] = "one"
        name: Literal["late"] = "late"

    EngineInterface.register(_LateEngine)  # type: ignore[attr-defined]
    assert PluginSystem.remove_plugin_model("EngineInterface", _LateEngine)
    registry = PluginSystem.get_registered("EngineInterface")
    assert registry is not None
    assert registry.plugin_registry == [_EngineNone, _OtherEngineNone]


@pytest.mark.parametrize(("backend", "plugin"), [("one", _EngineNone), ("other", _OtherEngineNone)])
def test_a_registered_field_validates_against_the_plugins_matching_its_attributes(
    backend: str, plugin: type
) -> None:
    adapter: TypeAdapter[Any] = TypeAdapter(
        Annotated[Any, Registered(EngineInterface, backend=backend)]
    )
    assert type(adapter.validate_python({"name": "none"})) is plugin
