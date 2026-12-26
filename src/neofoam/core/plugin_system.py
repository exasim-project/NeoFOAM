# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors
from dataclasses import dataclass, field
from typing import Annotated, Any, Callable, Literal, Optional, Type, Union, get_args, get_origin

from pydantic import (
    BaseModel,
    Field,
    GetCoreSchemaHandler,
    ValidatorFunctionWrapHandler,
    create_model,
)
from pydantic_core import CoreSchema, core_schema

from neofoam.core.lookup import Lookup, Step, dump_as_read, exact, remember_as_read


@dataclass
class PluginRegistry:
    base_cls: Type[BaseModel]
    discriminator_variable: str
    discriminator: str
    plugin_registry: list[Type[BaseModel]] = field(default_factory=list)
    plugin_model: Optional[Type[BaseModel]] = None
    lookup_steps: tuple[Step, ...] = (exact,)

    def get_plugin_names(self) -> list[str]:
        names: list[str] = []
        for plugin_cls in self.plugin_registry:
            model_type = getattr(plugin_cls, "model_type", None)
            names.append(model_type or plugin_cls.__name__)
        return names


class _ByLookup:
    """Validate a plugin entry as the plugin its discriminator value stands for; dump it as read."""

    def __init__(self, registry: PluginRegistry) -> None:
        self.registry = registry

    def _own_names(self) -> dict[str, Type[BaseModel]]:
        """The plugins registered now, by the discriminator values they take."""
        field_name = self.registry.discriminator
        return {
            name: plugin
            for plugin in self.registry.plugin_registry
            for name in get_args(plugin.model_fields[field_name].annotation)
        }

    def _validate(self, value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        """``value`` under the plugin's own name, with the defaults its name implies beneath it."""
        field_name = self.registry.discriminator
        name = value.get(field_name) if isinstance(value, dict) else None
        if not isinstance(name, str):
            return handler(value)
        hit = Lookup(self._own_names(), self.registry.lookup_steps)(name)
        if hit is None or (hit.key == name and not hit.defaults):
            return handler(value)
        return remember_as_read(value, handler({**hit.defaults, **value, field_name: hit.key}))

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """The union's schema, entered through the lookup and dumped as read."""
        return core_schema.no_info_wrap_validator_function(
            self._validate,
            handler(source),
            serialization=core_schema.wrap_serializer_function_ser_schema(dump_as_read),
        )


def _plugin_union(registry: PluginRegistry) -> Any:
    """The discriminated union of the family's plugins; entered through its lookup unless exact."""
    # A family whose last plugin was removed cannot build ``Union[()]``; like a new
    # family, it takes any value until a plugin is registered again.
    if not registry.plugin_registry:
        return object
    union: Any = Annotated[
        Union[tuple(registry.plugin_registry)],
        Field(discriminator=registry.discriminator),
    ]
    if registry.lookup_steps == (exact,):
        return union
    return Annotated[union, _ByLookup(registry)]


class PluginSystem:
    """
    PluginSystem provides a runtime-extensible plugin/config system using
    Pydantic discriminated unions.

    Features:
    - Central registry (_registry) for all plugin base types and their plugin classes.
    - Decorator API for explicit registration of plugin families and plugin config classes.
    - Supports multiple independent plugin families, each with its own registry
      and extensible model, keyed by the base class name — so two base classes
      sharing a name cannot both be families and the second one raises.
    - Uses a PluginRegistry dataclass to store metadata for each plugin base type:
        - base_cls: The plugin base class (usually a Pydantic model).
        - plugin_registry: List of registered plugin config classes for this type.
        - discriminator_variable: Name of the field holding the union (e.g., 'plugin').
        - discriminator: Name of the discriminator field in plugin configs (e.g., 'plugin_type').
        - extensible_model: The dynamically generated Pydantic model for this plugin type.

    Usage:
    1. Decorate your base class:
        @PluginSystem.register(discriminator_variable="plugin", discriminator="plugin_type")
        class PluginBase(BaseModel):
            name: str

    2. Register plugin config classes:
        @PluginBase.register
        class AddOneConfig(BaseModel):
            plugin_type: Literal["add_one"]
            amount: int

    A family may resolve a discriminator value through further lookup steps, such as
    an OpenFOAM alias a plugin declares (``lookup=(exact, aliases("openfoam_aliases"))``);
    the entry is then validated under the plugin's own name and dumped as read unless
    it was changed. The plugins of such a family derive from
    :class:`~neofoam.core.lookup.Remembered`. See :mod:`neofoam.core.lookup`.

    3. Access the extensible model:
        PluginModel = PluginBase._extensible_model

    4. The registry can be queried for all plugin families and their plugins:
    PluginSystem._registry["PluginBase"].plugin_registry

    This design allows runtime extensibility, developer-friendly registration,
    and schema validation for plugin/config systems.
    """

    _registry: dict[str, PluginRegistry] = {}

    @staticmethod
    def register(
        discriminator_variable: str, discriminator: str, lookup: tuple[Step, ...] = (exact,)
    ) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
        def base_decorator(base_cls: Type[BaseModel]) -> Type[BaseModel]:
            PluginSystem._reject_foreign_family(base_cls)
            # Store metadata for this base class in the registry as a dataclass
            PluginSystem._registry[base_cls.__name__] = PluginRegistry(
                base_cls=base_cls,
                plugin_registry=[],
                discriminator_variable=discriminator_variable,
                discriminator=discriminator,
                plugin_model=None,
                lookup_steps=lookup,
            )

            def plugin_decorator(plugin_cls: Type[BaseModel]) -> Type[BaseModel]:
                registry_obj = PluginSystem._registry[base_cls.__name__]
                if plugin_cls in registry_obj.plugin_registry:
                    return plugin_cls
                PluginSystem._reject_duplicate_discriminator(registry_obj, plugin_cls)
                registry_obj.plugin_registry.append(plugin_cls)
                union = _plugin_union(registry_obj)
                model = create_model(  # type: ignore[call-overload]
                    f"{base_cls.__name__}ExtensibleModel",
                    **{registry_obj.discriminator_variable: (union, ...)},
                    __base__=base_cls,
                )
                registry_obj.plugin_model = model
                base_cls.plugin_model = model  # type: ignore[attr-defined]
                return plugin_cls

            base_cls.register = plugin_decorator  # type: ignore[method-assign,assignment]
            # Initial model with no plugins
            registry_obj = PluginSystem._registry[base_cls.__name__]
            union: Any = object
            model = create_model(  # type: ignore[call-overload]
                f"{base_cls.__name__}ExtensibleModel",
                **{registry_obj.discriminator_variable: (union, ...)},
                __base__=base_cls,
            )
            registry_obj.plugin_model = model
            base_cls.plugin_model = model  # type: ignore[attr-defined]

            # Add a classmethod 'create' for user-friendly instantiation
            def create(cls: Type[Any], /, **kwargs: Any) -> Any:
                return cls.plugin_model(**kwargs)

            base_cls.create = classmethod(create)  # type: ignore[attr-defined]
            return base_cls

        return base_decorator

    @staticmethod
    def _reject_foreign_family(base_cls: Type[BaseModel]) -> None:
        """Refuse a family name another class already holds; a re-run for the same class is fine."""
        registered = PluginSystem._registry.get(base_cls.__name__)
        if registered is None:
            return
        previous = registered.base_cls
        # A module reload builds a new class object at the same definition site;
        # that is the same family being declared again, not a clash.
        same_definition_site = (
            previous.__module__ == base_cls.__module__
            and previous.__qualname__ == base_cls.__qualname__
        )
        if previous is base_cls or same_definition_site:
            return
        raise ValueError(
            f"plugin family '{base_cls.__name__}' is already registered by "
            f"{previous.__module__}.{previous.__qualname__}; "
            f"{base_cls.__module__}.{base_cls.__qualname__} cannot register under the same "
            "name because the registry is keyed by class name — rename one of the two base "
            "classes."
        )

    @staticmethod
    def _discriminator_values(plugin_cls: Type[BaseModel], discriminator: str) -> tuple[Any, ...]:
        """The ``Literal`` values of field ``discriminator``; ``()`` if none."""
        field_info = plugin_cls.model_fields.get(discriminator)
        if field_info is None:
            return ()
        if get_origin(field_info.annotation) is Literal:
            return get_args(field_info.annotation)
        return ()

    @staticmethod
    def _reject_duplicate_discriminator(
        registry_obj: PluginRegistry, plugin_cls: Type[BaseModel]
    ) -> None:
        """Raise ``ValueError`` when ``plugin_cls`` takes a discriminator value already taken."""
        discriminator = registry_obj.discriminator
        values = PluginSystem._discriminator_values(plugin_cls, discriminator)
        for registered in registry_obj.plugin_registry:
            shared = [
                value
                for value in PluginSystem._discriminator_values(registered, discriminator)
                if value in values
            ]
            if not shared:
                continue
            raise ValueError(
                f"plugin family '{registry_obj.base_cls.__name__}': "
                f"{discriminator}={shared[0]!r} is already registered by "
                f"{registered.__module__}.{registered.__qualname__}; "
                f"{plugin_cls.__module__}.{plugin_cls.__qualname__} cannot register the same "
                f"{discriminator} — give one of the two another {discriminator}."
            )

    @classmethod
    def get_registered(cls, base_cls_name: str) -> Optional["PluginRegistry"]:
        return cls._registry.get(base_cls_name, None)

    @classmethod
    def remove_plugin_model(cls, base_cls_name: str, registered_class: Type[BaseModel]) -> bool:
        registry = cls._registry.get(base_cls_name, None)
        if registry is None:
            return False
        if registered_class in registry.plugin_registry:
            registry.plugin_registry.remove(registered_class)
            union = _plugin_union(registry)
            model = create_model(  # type: ignore[call-overload]
                f"{base_cls_name}ExtensibleModel",
                **{registry.discriminator_variable: (union, ...)},
                __base__=registry.base_cls,
            )
            registry.plugin_model = model
            registry.base_cls.plugin_model = model  # type: ignore[attr-defined]
            return True
        return False

    @classmethod
    def list_plugins(cls) -> dict[str, list[Type[BaseModel]]]:
        return {name: reg.plugin_registry for name, reg in cls._registry.items()}
