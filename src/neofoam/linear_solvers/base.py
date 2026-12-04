# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The plugin registries, keyed ``<backend>.<name>``, and the protocols of the plugins."""

from __future__ import annotations

import functools
from typing import Annotated, Any, Optional, Protocol, TypeVar, Union, runtime_checkable

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    TypeAdapter,
    ValidationInfo,
)
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, core_schema

from neofoam.core.field_metadata import advanced
from neofoam.core.lookup import Lookup, Remembered, aliases, exact, remember_as_read

_Plugin = TypeVar("_Plugin", bound=type[Remembered])
_Solver = TypeVar("_Solver", bound=type["LinearSolverPlugin"])
_Preconditioner = TypeVar("_Preconditioner", bound=type["PreconditionerPlugin"])

#: The linear-solver plugins by key, in registration order; ``solver`` is the name.
SOLVERS: dict[str, type[Remembered]] = {}
#: The preconditioner plugins with options by key, in registration order; ``type`` is the name.
PRECONDITIONERS: dict[str, type[Remembered]] = {}


def plugin_key(backend: str, name: str) -> str:
    """The registry key of the plugin ``name`` of ``backend``: ``"<backend>.<name>"``.

    Use it to look a plugin up in :data:`SOLVERS` or :data:`PRECONDITIONERS`; use
    :func:`key_of` for the key of a plugin class. Stateless and thread-safe.

    Example::

        SOLVERS[plugin_key("openfoam", "PCG")]  # the PCG plugin
    """
    return f"{backend}.{name}"


def key_of(plugin: type[BaseModel], name_field: str) -> str:
    """The registry key of ``plugin``, from the defaults of ``backend`` and ``name_field``.

    Use it to unregister a plugin, such as one a test registered. Stateless and
    thread-safe.

    Example::

        del SOLVERS[key_of(Mine, "solver")]
    """
    fields = plugin.model_fields
    return plugin_key(fields["backend"].default, fields[name_field].default)


def find_plugin(
    registry: dict[str, type[Remembered]], backend: str, name: str
) -> Optional[tuple[type[Remembered], dict[str, Any]]]:
    """The plugin of ``backend`` a block names, with the defaults that name implies.

    ``name`` is the plugin's own name, ``<backend>.<name>`` in ``registry``, or an
    OpenFOAM name a plugin declares in its ``openfoam_aliases`` together with the defaults
    it implies (``GAMG`` is Ginkgo's ``Cg`` with its multigrid). ``None`` when no plugin
    holds ``name``. Use it for the solvers and the preconditioners alike. Stateless and
    thread-safe.

    Example::

        find_plugin(SOLVERS, "ginkgo", "PCG")  # (Cg, {})
    """
    prefix = plugin_key(backend, "")
    own = {key[len(prefix) :]: plugin for key, plugin in registry.items() if key.startswith(prefix)}
    hit = Lookup(own, (exact, aliases("openfoam_aliases")))(name)
    return None if hit is None else (own[hit.key], dict(hit.defaults))


def _add(
    registry: dict[str, type[Remembered]], key: str, plugin: _Plugin, base: type[BaseModel]
) -> _Plugin:
    """``plugin`` added to ``registry`` under ``key``; another base or a held key raises."""
    if not issubclass(plugin, base):
        raise TypeError(
            f"{plugin.__qualname__} must derive from {base.__qualname__}, which keeps the "
            "input a block was read as (neofoam.core.lookup.Remembered)"
        )
    held = registry.setdefault(key, plugin)
    if held is not plugin:
        raise ValueError(
            f"{plugin.__qualname__}: {key!r} is already registered as {held.__qualname__}"
        )
    return plugin


def linear_solver(plugin: _Solver) -> _Solver:
    """Register a linear-solver plugin under ``<backend>.<solver>``.

    The plugin derives from :class:`LinearSolverPlugin` and declares ``backend`` and
    ``solver`` as literals with their value as default; a slice of that backend then
    types a block naming that solver as this plugin, also a slice built before. Another
    base class or a key registered twice raises. Registration is not thread-safe.

    Example::

        @linear_solver
        class Mine(LinearSolverPlugin):
            solver: Literal["mine"] = "mine"
            backend: OpenFoamBackend = "openfoam"
    """
    return _add(SOLVERS, key_of(plugin, "solver"), plugin, LinearSolverPlugin)


def preconditioner(plugin: _Preconditioner) -> _Preconditioner:
    """Register a preconditioner plugin with options under ``<backend>.<type>``.

    Like :func:`linear_solver`, with :class:`PreconditionerPlugin` as the base and ``type``
    as the name: the solvers of that backend then take it as their preconditioner
    dictionary. Registration is not thread-safe.

    Example::

        @preconditioner
        class Sor(PreconditionerPlugin):
            type: Literal["Sor"] = "Sor"
            backend: GinkgoBackend = "ginkgo"
    """
    return _add(PRECONDITIONERS, key_of(plugin, "type"), plugin, PreconditionerPlugin)


#: The config of every plugin: keys a plugin does not declare are kept as written.
OPEN = ConfigDict(extra="allow", populate_by_name=True)

#: The controls a solver block of every backend reads, as ``lduMatrix::solver`` names them.
Tolerance = Annotated[Optional[float], Field(None)]
RelTol = Annotated[Optional[float], Field(None)]
MaxIter = Annotated[Optional[int], Field(None)]
MinIter = Annotated[Optional[int], advanced(None)]


class LinearSolverPlugin(Remembered):
    """The base of every linear-solver plugin, registered with :func:`linear_solver`.

    A plugin declares ``backend`` and ``solver`` as literals with their value as default.
    As a :class:`~neofoam.core.lookup.Remembered`, a block read under an OpenFOAM name
    keeps that input through copies and dumps as read. Instances are plain data and
    thread-safe.

    Example::

        isinstance(block, LinearSolverPlugin)  # a typed block, not an open dictionary
    """


class PreconditionerPlugin(Remembered):
    """The base of every preconditioner plugin with options, registered with :func:`preconditioner`.

    Like :class:`LinearSolverPlugin`, with ``type`` as the name. Instances are plain data
    and thread-safe.

    Example::

        isinstance(block.preconditioner, PreconditionerPlugin)  # not a bare name
    """


@runtime_checkable
class RunsOnGinkgo(Protocol):
    """A plugin NeoN runs through Ginkgo: it gives the dictionary NeoN's mapper reads.

    Implemented by the Ginkgo solvers and preconditioners; ``distributed`` asks for a
    config that spans MPI ranks. Stateless and thread-safe.

    Example::

        Cg(preconditioner="Ic").as_ginkgo_json(distributed=False)
    """

    def as_ginkgo_json(self, distributed: bool) -> dict[str, Any]:
        """The Ginkgo config of the plugin."""
        ...


# The OpenFOAM entries a plugin has no setting for: a block under an equivalent name drops them.
_WITHOUT_SETTING = ("smoother", "nSweeps")


def _with_preconditioner(settings: dict[str, Any], backend: str) -> dict[str, Any]:
    """A solver block with its preconditioner name as the plugin of ``backend`` it stands for."""
    chosen = settings.get("preconditioner")
    if not isinstance(chosen, str) or chosen == "none":
        return settings
    found = find_plugin(PRECONDITIONERS, backend, chosen)
    if found is None:
        # No counterpart (``FDIC``, a library's): the backend gets the block as written.
        raise ValueError(f"no {backend} preconditioner stands for {chosen!r}")
    plugin, defaults = found
    # A preconditioner OpenFOAM runs as GAMG takes its options from the solver block,
    # which then keeps only its controls.
    taken: tuple[str, ...] = getattr(plugin, "solver_options", ())
    controls: Optional[frozenset[str]] = getattr(plugin, "solver_controls", None)
    kept = {
        key: value
        for key, value in settings.items()
        if key not in taken and (controls is None or key in controls)
    }
    options = {key: settings[key] for key in taken if key in settings}
    named = {**defaults, **options, "type": plugin.model_fields["type"].default}
    return {**kept, "preconditioner": named}


@functools.cache
def _union_adapter(plugins: tuple[type[BaseModel], ...], discriminator: str) -> TypeAdapter[Any]:
    """The discriminated union of ``plugins``, built once per set of plugins."""
    if len(plugins) == 1:
        return TypeAdapter(plugins[0])
    union: Any = Annotated[Union[plugins], Field(discriminator=discriminator)]  # noqa: UP007
    return TypeAdapter(union)


class Keyed:
    """A field type holding the plugin of ``backend`` a block names, looked up when validated.

    Use it as ``Annotated[Any, Keyed(SOLVERS, "openfoam", "solver")]``. A block is
    validated by the plugin :func:`find_plugin` finds for ``block[key]``; ``key`` is the
    block's entry that holds the name, ``name_field`` unless the plugins alias it. A
    block under an OpenFOAM name a plugin declares as its equivalent is validated with
    the defaults that name implies beneath its written entries, and is dumped as read
    (:func:`neofoam.core.lookup.as_read`) unless it was changed; in a solver block, its
    preconditioner name is resolved the same way. A block no plugin is registered for,
    or whose preconditioner name none stands for, fails as a ``ValueError``, so a union
    can fall back. The registry is read at validation and schema time, so a plugin
    registered after the model was built is accepted with no rebuild. Validation is
    thread-safe; registering a plugin is not.

    Example::

        Keyed(PRECONDITIONERS, "openfoam", "type", key="preconditioner")
    """

    def __init__(
        self,
        registry: dict[str, type[Remembered]],
        backend: str,
        name_field: str,
        key: Optional[str] = None,
    ) -> None:
        self.registry = registry
        self.backend = backend
        self.name_field = name_field
        self.key = key or name_field

    def plugins(self) -> list[type[Remembered]]:
        """The plugins of the backend registered now, in registration order."""
        prefix = plugin_key(self.backend, "")
        return [plugin for key, plugin in self.registry.items() if key.startswith(prefix)]

    def _find(self, block: Any) -> Optional[tuple[type[Remembered], dict[str, Any]]]:
        """The plugin ``block`` names with the defaults its name implies, ``None`` for none."""
        if isinstance(block, Remembered):
            return (type(block), {}) if type(block) in self.plugins() else None
        name = block.get(self.key) if isinstance(block, dict) else None
        return find_plugin(self.registry, self.backend, name) if isinstance(name, str) else None

    def select(self, block: Any) -> Optional[type[Remembered]]:
        """The plugin ``block`` names, ``None`` when none is registered for its name."""
        found = self._find(block)
        return None if found is None else found[0]

    def _as_named(
        self, block: dict[str, Any], plugin: type[Remembered], defaults: dict[str, Any]
    ) -> dict[str, Any]:
        """``block`` under ``plugin``'s own name, its equivalent name's defaults beneath it."""
        own = plugin.model_fields[self.name_field].default
        if block.get(self.key) == own:
            return block
        if any(isinstance(block.get(key), dict) for key in _WITHOUT_SETTING):
            # A smoother with options has no counterpart: the backend gets it as written.
            raise ValueError(f"no {self.backend} plugin reads the smoother of {block!r}")
        settings = {
            key: value
            for key, value in {**defaults, **block}.items()
            if key != self.key and key not in _WITHOUT_SETTING
        }
        if self.registry is SOLVERS:
            settings = _with_preconditioner(settings, self.backend)
        return {**settings, self.name_field: own}

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Validate a block with the plugin registered under its key at validation time."""

        def validate(block: Any, info: ValidationInfo) -> Any:
            found = self._find(block)
            if found is None:
                raise ValueError(f"no {self.backend} plugin is registered for {block!r}")
            plugin, defaults = found
            if isinstance(block, plugin):
                return block
            named = self._as_named(block, plugin, defaults)
            model = plugin.model_validate(named, context=info.context)
            # Written back as read: a case keeps ``solver PCG`` on a Ginkgo field.
            return model if named is block else remember_as_read(block, model)

        return core_schema.with_info_plain_validator_function(validate)

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """The plugins as a union on their name; they land in the document's ``$defs``."""
        plugins = tuple(self.plugins())
        if not plugins:
            raise LookupError(f"no {self.backend} plugin is registered")
        return handler(_union_adapter(plugins, self.name_field).core_schema)
