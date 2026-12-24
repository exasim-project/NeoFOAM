# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2025 NeoFOAM authors

"""
ModelRuntime — one instantiation of a ModelSpec with its own loaded config.

Created by ModelSpec.instantiate(). Never shared between solver runs.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from neofoam.fields.mixed import boundary_steps
from neofoam.fields.synthesis import synthesize_init_step
from neofoam.framework.config_injection import (
    _discover_configs_from_signature,
    _find_config_by_type,
)
from neofoam.framework.dependency_resolver import DependencyResolver
from neofoam.io import BaseConfig

if TYPE_CHECKING:
    from neofoam.framework.initialization import ConfigContext, InitStep
    from neofoam.framework.operations import Operation

    from .spec import ModelSpec


@dataclass
class ModelRuntime:
    """
    One instantiation of a ModelSpec with its own loaded config.

    Owns per-instance state (config, name, the dependency resolver of its
    operations). All stage execution delegates to the spec, passing config
    explicitly so state never leaks between runs.
    """

    spec: "ModelSpec"
    name: str  # unique: "<spec.name>_<instance_id>"
    config: Any  # loaded config — updated during RESOLVE
    dependency_resolver: DependencyResolver = field(default_factory=DependencyResolver, repr=False)

    def run_resolve(self, ctx: "ConfigContext") -> None:
        """Call spec's resolve func; store the returned updated config."""
        if self.spec._resolve_func is not None:
            result = self.spec._resolve_func(self.config, ctx)
            if result is not None:
                self.config = result

    def run_build(self) -> list["InitStep"]:
        """Return the init-step list for this runtime.

        The framework auto-synthesizes one :class:`InitStep` per
        ``Model.field(...)`` declaration on ``self.spec`` — default
        factory ``<value_type>.read_field(mesh, name)``, with
        ``depends_on`` / ``write`` flowing from the declaration — and
        prepends them to whatever ``@spec.build`` returns. ``@build``
        is therefore reserved for everything the framework cannot
        synthesize: computed or intermediate fields, control objects,
        and side-effect-only steps that other declarations depend on.
        """
        user_steps = self.run_build_func()

        field_decls = getattr(self.spec, "_field_decls", None) or []
        if not field_decls:
            return user_steps

        auto_steps = [synthesize_init_step(decl) for decl in field_decls]
        for decl in field_decls:
            auto_steps += boundary_steps(Path("0") / decl.name)
        return auto_steps + user_steps

    def run_build_func(self) -> list["InitStep"]:
        """The steps ``@spec.build`` returns, without the field synthesis.

        For solvers that read or create a model's declared fields themselves;
        :meth:`run_build` adds the synthesized field steps in front. Every
        parameter is opt-in: ``self`` is this runtime (where a ``@build``
        stashes the handle its contributions read), a ``BaseConfig``-typed one
        is the matching config of ``self.config``, and the first remaining one,
        whatever it is called, is the whole loaded config.
        """
        build = self.spec._build_func
        if build is None:
            return []
        configs = {
            meta["param_name"]: _find_config_by_type(self.config, meta["config_type"])
            for meta in _discover_configs_from_signature(build)
        }
        build_kwargs: dict[str, Any] = {}
        rest = [name for name in inspect.signature(build).parameters if name != "self"]
        if len(rest) != len(inspect.signature(build).parameters):
            build_kwargs["self"] = self
        build_kwargs.update(configs)
        whole_config = [name for name in rest if name not in configs]
        if whole_config:
            build_kwargs[whole_config[0]] = self.config
        result: list["InitStep"] = build(**build_kwargs)
        return result

    @property
    def operations(self) -> list["Operation"]:
        """Build operations with this runtime as the self binding."""
        return self.spec._build_operations_for(self)

    def native_operations(self) -> list["Operation"]:
        """Operations NOT tagged ``fallback=True`` (the model's native backend)."""
        return [op for op in self.operations if not op.metadata.fallback]

    def fallback_operations(self) -> list["Operation"]:
        """Operations tagged ``fallback=True`` (the model's fallback backend)."""
        return [op for op in self.operations if op.metadata.fallback]

    @property
    def configs(self) -> list[Any]:
        """
        Return BaseConfig instances held by this runtime.

        Used by ``LoadResult.configs`` to collect configs for validation.
        Handles both a single config and a SimpleNamespace of multiple configs.
        """
        result = []
        if isinstance(self.config, BaseConfig):
            result.append(self.config)
        elif isinstance(self.config, SimpleNamespace):
            for val in vars(self.config).values():
                if isinstance(val, BaseConfig):
                    result.append(val)
        return result
