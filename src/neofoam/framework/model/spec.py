# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""
ModelSpec — immutable model definition registered once at module import.

Provides the same decorator API as the old ModelInstance but stores only
callables; all mutable state lives on ModelRuntime created per instantiate().
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Literal, Optional, Sequence, TypeVar, cast

from pydantic import BaseModel

from neofoam.core.plugin_system import PluginSystem
from neofoam.fields.decl import FieldDecl
from neofoam.framework.config_injection import (
    _create_runtime_config_wrapper,
    _discover_configs_from_signature,
)
from neofoam.framework.dependency_resolver import wrap_with_dependency_resolution
from neofoam.framework.operations import Operation, Operations, SequentialOp
from neofoam.framework.types import OperationMetadata, OperationNumber, Schedule
from neofoam.io import mesh_region_kwargs

from .extension import Extension, Hook
from .runtime import ModelRuntime

_ConfigT = TypeVar("_ConfigT", bound=type)
_T = TypeVar("_T")


def _snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


class ModelSpec:
    """
    Immutable model definition.  Read-only after module import.

    Decorator methods store callables only; execution is delegated to
    ModelRuntime so that multiple runtimes can coexist independently.
    """

    def __init__(self, name: str) -> None:
        self.name = name
        self.enabled = True

        # Human-readable display name for UIs (e.g. "Buoyancy (Boussinesq)").
        # Independent of required-ness; set at registration via :meth:`labeled`.
        self.label: str = name

        self._config_classes: list[type] = []
        self._field_decls: list[FieldDecl] = []

        self._load_func: Optional[Callable[..., Any]] = None
        self._resolve_func: Optional[Callable[..., Any]] = None
        self._build_func: Optional[Callable[..., Any]] = None
        self._detect_func: Optional[Callable[..., bool]] = None

        self._operations: list[tuple[Any, dict[str, Any]]] = []
        self._operation_collection_func: Optional[Callable[..., Any]] = None

        self._own_extension: Optional[Extension] = None

    @property
    def _config_class(self) -> Optional[type]:
        return self._config_classes[0] if self._config_classes else None

    @_config_class.setter
    def _config_class(self, cls: Optional[type]) -> None:
        if cls is None:
            self._config_classes = []
        elif not self._config_classes:
            self._config_classes = [cls]
        else:
            self._config_classes[0] = cls

    # ------------------------------------------------------------------
    # Config registration
    # ------------------------------------------------------------------

    def config(self, cls: _ConfigT) -> _ConfigT:
        """Register a config class. Callable multiple times.

        When more than one class is registered, ``runtime.config`` becomes a
        ``SimpleNamespace`` keyed by snake-case class name; a single
        registration leaves ``runtime.config`` as the instance itself.

        Classes opting in via ``_synthesize_per_spec = True`` (e.g.
        ``neofoam.foam.fvSchemes``) get a fresh per-spec subclass.
        """
        if getattr(cls, "_synthesize_per_spec", False):
            name = getattr(cls, "config_name", cls.__name__)
            subclass = cast(_ConfigT, type(f"{self.name}_{name}", (cls,), {}))
            subclass._pending_sections = {}  # type: ignore[attr-defined]
            subclass._finalized = False  # type: ignore[attr-defined]
            self._config_classes.append(subclass)
            return subclass

        if cls in self._config_classes:
            return cls
        self._config_classes.append(cls)
        return cls

    # ------------------------------------------------------------------
    # Field registration (declares a 0/<name> field this model owns)
    # ------------------------------------------------------------------

    def field(
        self,
        name: str,
        *,
        dimensions: list[int],
        value_type: type,
        allowed_bcs: "Sequence[type[BaseModel]]",
        write: bool = False,
        depends_on: "Sequence[str]" = ("mesh",),
        initial_value: Any = None,
    ) -> FieldDecl:
        """Declare an on-disk field (``0/<name>``) this model owns.

        Returns a :class:`FieldDecl` handle for cross-linking from the
        model's ``@build`` callback (``decl.create(read_fn)`` yields the
        :class:`InitStep` the runtime consumes). The declaration also
        seeds the per-field schema surfaced by ``configurations(solver)``
        — see :func:`neofoam.fields.schema.schema_for`.

        Args:
            name: Field name without prefix (``"U"`` / ``"p"`` / …).
            dimensions: OpenFOAM dimension exponents
                ``[M, L, T, Θ, N, I, J]``.
            value_type: :class:`~neofoam.fields.value_types.Scalar` /
                :class:`~neofoam.fields.value_types.Vector` marker.
            allowed_bcs: Permitted boundary-condition arms; include
                :class:`~neofoam.fields.bc.GenericBC` to admit unknown
                BC types via the smart-union fallback.
            write: Mark the field for runtime auto-persistence.
            depends_on: Runtime dependencies for the field's factory.
            initial_value: Optional default ``internalField`` baked
                into a scaffolded schema (Python literal or OpenFOAM
                uniform string).

        Returns:
            The :class:`FieldDecl` handle. Same object is stored on
            ``self._field_decls`` so the loader can discover it.

        Raises:
            ValueError: If a field of the same name is already declared
                on this spec.
        """
        if any(d.name == name for d in self._field_decls):
            raise ValueError(f"ModelSpec '{self.name}': field '{name}' already declared")
        decl = FieldDecl(
            name=name,
            dimensions=list(dimensions),
            value_type=value_type,
            allowed_bcs=tuple(allowed_bcs),
            write=write,
            depends_on=tuple(depends_on),
            initial_value=initial_value,
        )
        self._field_decls.append(decl)
        return decl

    @property
    def field_decls(self) -> "tuple[FieldDecl, ...]":
        """Read-only view of declared fields, in registration order."""
        return tuple(self._field_decls)

    def _aggregate_configs(self, instances: list[Any]) -> Any:
        """Build ``runtime.config`` from loaded instances."""
        if not self._config_classes:
            return None

        matched: dict[str, Any] = {}
        for cls in self._config_classes:
            for inst in instances:
                if isinstance(inst, cls):
                    matched[_snake_case(cls.__name__)] = inst
                    break

        if not matched:
            return None
        if len(self._config_classes) == 1:
            return next(iter(matched.values()))
        return SimpleNamespace(**matched)

    # ------------------------------------------------------------------
    # Stage decorators — store only, no side-effects
    # ------------------------------------------------------------------

    def load(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """
        Register the LOAD function.

        Signature: ``def load(case_dir: Path, instance_id: str) -> SomeConfig``; a
        model that reads its files on a named mesh region also takes
        ``mesh_region: str = "region0"``, passed by keyword for a named region only.
        """
        self._load_func = func
        return func

    def resolve(self, func: Callable[..., Any]) -> Callable[..., Any]:
        """
        Register the RESOLVE function.

        Signature: ``def resolve(config: MyConfig, ctx: ConfigContext) -> MyConfig``
        """
        self._resolve_func = func
        return func

    def build(self, func: Callable[..., list[Any]]) -> Callable[..., list[Any]]:
        """
        Register the BUILD function.

        Signature: ``def build(config: MyConfig) -> list[InitStep]``
        """
        self._build_func = func
        return func

    def detect(self, func: Callable[..., bool]) -> Callable[..., bool]:
        """Register the DETECT predicate ``(case_dir: Path) -> bool``.

        A model detected on a named mesh region also takes ``mesh_region: str =
        "region0"``, passed by keyword for a named region only (as for ``@load``).
        A zero-argument predicate, as plugins wrote them before detection took the
        case directory, is still accepted; it reads the working directory.
        """
        if inspect.signature(func).parameters:
            self._detect_func = func
        else:
            self._detect_func = lambda _case_dir: func()
        return func

    def run_detect(self, case_dir: Optional[Path] = None, mesh_region: str = "region0") -> bool:
        """True if the detect predicate passes on ``case_dir`` (default ``.``), or there is none."""
        if self._detect_func is None:
            return True
        case = Path(case_dir) if case_dir is not None else Path(".")
        return bool(self._detect_func(case, **mesh_region_kwargs(mesh_region)))

    # ------------------------------------------------------------------
    # Operation decorators
    # ------------------------------------------------------------------

    def operation(
        self,
        operation_number: Optional[str] = None,
        depends_on: Optional[list[str]] = None,
        before: Optional[list[str]] = None,
        name: Optional[str] = None,
        fallback: bool = False,
        schedule: Schedule = Schedule(),
    ) -> Callable[..., Any]:
        """Decorator to register a model operation.

        ``fallback=True`` marks the op as belonging to the model's *fallback*
        backend (partitioned by :meth:`ModelRuntime.fallback_operations`); by
        default an op is native. ``schedule`` limits it to the first or final pass of
        the wrapping loops around it.
        """

        def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
            self._operations.append(
                (
                    func,
                    {
                        "operation_number": operation_number,
                        "depends_on": depends_on,
                        "before": before,
                        "name": name or func.__name__,
                        "fallback": fallback,
                        "first": schedule.first,
                        "final": schedule.final,
                    },
                )
            )
            return func

        return decorator

    def operation_collection(self, func: Callable[..., Operations]) -> Callable[..., Operations]:
        """Decorator for conditional operation dispatch."""
        self._operation_collection_func = func
        return func

    # ------------------------------------------------------------------
    # Interface ownership (model-owned extension points)
    # ------------------------------------------------------------------

    def interface(self, declaration: Callable[..., Any]) -> Hook:
        """Declare a gather hook owned by this model.

        Sugar over :class:`~neofoam.framework.model.extension.Extension`: the
        hook is declared on a model-private extension named after this model, so
        an interface *is* an extension :class:`Hook`. The decorated body receives
        the active contributions' results and combines them, defining the empty
        case::

            @solutionLoop.interface
            def maxTimeStep(ceilings: Iterable[float]) -> float:
                return min(ceilings, default=VGREAT)
        """
        if self._own_extension is None:
            self._own_extension = Extension(self.name)
        if declaration.__name__ in self._own_extension.hooks:
            raise RuntimeError(
                f"Model '{self.name}': interface '{declaration.__name__}' is already declared."
            )
        return self._own_extension.defines(declaration)

    def contributes(self, target: Hook) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Register an operation-style contribution to *target*, owned by self.

        The function participates in *target*'s dispatch iff this model is
        active for the case.
        """
        if not isinstance(target, Hook):
            raise TypeError(
                f"Model '{self.name}': contributes(...) target must be a "
                "hook declared via @<model>.interface or "
                f"@<extension>.defines, got {type(target).__name__}."
            )

        def decorator(func: Callable[..., _T]) -> Callable[..., _T]:
            return target._register_contribution(func, owner=self)

        return decorator

    @property
    def declared_interfaces(self) -> dict[str, Hook]:
        """The gather hooks this model owns, by name (reachable from the owner)."""
        return dict(self._own_extension.hooks) if self._own_extension is not None else {}

    # ------------------------------------------------------------------
    # Instantiation
    # ------------------------------------------------------------------

    def instantiate(
        self,
        case_dir: Path,
        instance_id: Optional[str] = None,
        mesh_region: str = "region0",
    ) -> ModelRuntime:
        """
        Create a fresh ModelRuntime for one instance of this spec, on ``mesh_region``'s files.

        Loading priority:

        1. If ``@load`` registered → call it (with ``case_dir`` + ``instance_id``,
           and ``mesh_region`` for a named region).
        2. Else if one or more ``@config(Cls)`` registered → auto-load every
           class via its ``@IOStrategy`` binding. Aggregates to a
           ``SimpleNamespace`` when ≥ 2 are registered. A class whose file or
           sub-dict the case lacks reads its schema defaults, as an empty
           block would.
        3. Else → error.
        """
        if self._load_func is not None:
            config = self._load_func(case_dir, instance_id, **mesh_region_kwargs(mesh_region))
            rt_name = f"{self.name}_{instance_id}" if instance_id else self.name
            return ModelRuntime(spec=self, name=rt_name, config=config)

        if self._config_classes:
            loaded = [_load_or_defaults(cls, case_dir, mesh_region) for cls in self._config_classes]
            config = self._aggregate_configs(loaded)
            if config is None:
                config = loaded[0] if loaded else None
            return ModelRuntime(spec=self, name=self.name, config=config)

        raise ValueError(
            f"ModelSpec '{self.name}': cannot instantiate. "
            "Register @load or @config(Cls) on the spec."
        )

    # ------------------------------------------------------------------
    # Operation building (called by ModelRuntime.operations)
    # ------------------------------------------------------------------

    def _build_operations_for(self, runtime: ModelRuntime) -> list[Operation]:
        """
        Build Operation objects with *runtime* as the ``self`` binding.

        Returns a fresh list per call so multiple runtimes never share
        wrapper state.
        """
        if self._operation_collection_func is not None:
            result = self._operation_collection_func(runtime)
            collected = list(result) if isinstance(result, Operations) else result
            return self._describe(collected, {})

        ops: list[Operation] = []
        docs: dict[int, Optional[str]] = {}
        for func, metadata in self._operations:
            op = Operation(
                func=SequentialOp(_wrap_operation(func, runtime)),
                metadata=OperationMetadata(
                    op_name=metadata["name"],
                    operation_number=(
                        OperationNumber(metadata["operation_number"])
                        if metadata["operation_number"]
                        else None
                    ),
                    depends_on=metadata["depends_on"] or [],
                    before=metadata["before"] or [],
                    fallback=metadata.get("fallback", False),
                    first=metadata.get("first", False),
                    final=metadata.get("final", False),
                ),
            )
            docs[id(op)] = func.__doc__
            ops.append(op)
        return self._describe(ops, docs)

    def _describe(self, ops: list[Operation], docs: dict[int, Optional[str]]) -> list[Operation]:
        """Label ops with this model as their domain and their docstring summary.

        Only fills what the op left unset. The resolver matches on
        ``operation_name``, so the domain changes no scheduling; it groups the
        op in graph views, telemetry spans and tools such as a DAG stepper.
        """
        for op in ops:
            meta = op.metadata
            if meta.domain_name is None:
                meta.domain_name = self.name
            if not meta.description:
                meta.description = _summary(docs.get(id(op)) or _func_doc(op))
        return ops

    # ------------------------------------------------------------------
    # Public spec-as-runtime helpers (used by solver entrypoints)
    # ------------------------------------------------------------------

    def build_steps(self) -> list[Any]:
        """Run the registered ``@build`` function with this spec as its binding.

        For specs used as their own runtime (core models composed without
        ``instantiate``): emits the spec's InitSteps, or an empty list when no
        ``@build`` is registered.
        """
        return list(self._build_func(self)) if self._build_func is not None else []

    def wrap_operation(self, func: Callable[..., Any], runtime: Any) -> Callable[..., Any]:
        """Wrap ``func`` with the dependency resolution of ``runtime``.

        For ``@operation_collection`` bodies, which bypass the spec's default
        operation wrapping and must wrap each exposed operation themselves. A
        ``BaseConfig``-typed parameter receives the matching config of
        ``runtime.config``, as in an ``@operation``.
        """
        return _wrap_operation(func, runtime)

    # ------------------------------------------------------------------
    # Plugin registration
    # ------------------------------------------------------------------

    def register_with(self, plugin_interface: type) -> "ModelSpec":
        """Register this ModelSpec with a PluginSystem interface (idempotent by name)."""
        registry = PluginSystem.get_registered(plugin_interface.__name__)
        if registry is not None and self.name in {
            plugin_cls.__name__ for plugin_cls in registry.plugin_registry
        }:
            # Already registered (e.g. a module re-import): keep a single catalog
            # entry so the discriminated union does not collide on the model_type
            # literal.
            return self

        wrapper_class = type(
            self.name,
            (BaseModel,),
            {
                "__module__": plugin_interface.__module__,
                "__annotations__": {"model_type": Literal[self.name]},
                "model_type": self.name,
                "get_model_instance": lambda self_wrapper: self,
            },
        )

        if not hasattr(plugin_interface, "register"):
            raise TypeError(
                f"Plugin interface '{plugin_interface}' does not have a 'register' method"
            )
        plugin_interface.register(wrapper_class)
        return self

    def labeled(self, label: str) -> "ModelSpec":
        """Set this model's human-readable display label for UIs.

        Chainable (e.g. after :meth:`register_with`). Independent of whether the
        model's family is required; defaults to the model name.
        """
        self.label = label
        return self

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_snake_case(name: str) -> str:
        return _snake_case(name)


def Model(name: str) -> ModelSpec:
    """Factory: create a named ModelSpec."""
    return ModelSpec(name)


def _load_or_defaults(cls: type, case_dir: Path, mesh_region: str = "region0") -> Any:
    """A declared config read from the case; its schema defaults without its file or block."""
    try:
        return cls.load(  # type: ignore[attr-defined]
            case_dir=case_dir, validate=False, mesh_region=mesh_region
        )
    except FileNotFoundError:
        return cls.model_construct()  # type: ignore[attr-defined]
    except KeyError as exc:
        if not str(exc).startswith('"Subdict '):
            raise
        return cls.model_construct()  # type: ignore[attr-defined]


def _wrap_operation(func: Callable[..., Any], runtime: Any) -> Callable[..., Any]:
    """Wrap an operation of *runtime*: configs by type, everything else by its resolver."""
    resolver = runtime.dependency_resolver
    discovered = _discover_configs_from_signature(func)
    if discovered:
        return _create_runtime_config_wrapper(func, discovered, runtime, resolver)
    return wrap_with_dependency_resolution(func, runtime, resolver)


def _func_doc(op: Operation) -> Optional[str]:
    func = getattr(op.func, "func", None)
    return getattr(func, "__doc__", None) if func is not None else None


def _summary(doc: Optional[str]) -> str:
    """The first paragraph of a docstring, on one line."""
    if not doc:
        return ""
    first = inspect.cleandoc(doc).split("\n\n", 1)[0]
    return " ".join(first.split())
