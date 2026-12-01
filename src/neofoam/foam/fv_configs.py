# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""
``fvSchemes`` / ``fvSolution`` — per-model OpenFOAM dictionary base classes.

The two classes here are :class:`BaseConfig` subclasses bound to the two
OpenFOAM case-level dictionaries. They are *not* meant to be instantiated
directly. Instead:

- ``spec.config(fvSchemes)`` returns a per-spec subclass synthesised by
  the framework (:meth:`BaseSpec.config` recognises the
  ``_synthesize_per_spec`` marker).
- ``@<Subclass>.add(div="div(phi,U)", grad="grad(U)")`` extends the
  subclass with typed Pydantic fields whose value types come from
  :mod:`neofoam.foam.schemes` (``DdtScheme``, ``DivScheme``, …).
- ``@<Subclass>.add(...)`` doubles as an operation decorator so it can
  stack on ``@spec.operation(...)``. The decorator is a no-op at call
  time — its only effect is the side effect of extending the class.

Loading reads the underlying OpenFOAM file once per case dir; slicing
is per-subclass and per-section.
"""

from __future__ import annotations

import re
import warnings
from typing import Annotated, Any, Callable, ClassVar, Iterable, Optional, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    create_model,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic_core import InitErrorDetails
from typing_extensions import Self

from neofoam.core.plugin_system import Registered
from neofoam.foam.schemes import (
    Corrected,
    DdtScheme,
    DivScheme,
    Euler,
    GaussDiv,
    GaussGrad,
    GaussLaplacian,
    GradScheme,
    InterpolationScheme,
    LaplacianScheme,
    Linear,
    SnGradScheme,
    Upwind,
)
from neofoam.io import OF, BaseConfig, IOStrategy
from neofoam.linear_solvers import LinearSolver

# ---------------------------------------------------------------------------
# Short-name → (section, value type) lookup tables
# ---------------------------------------------------------------------------

_SCHEMES_SECTIONS: dict[str, tuple[str, Any]] = {
    "ddt": ("ddtSchemes", DdtScheme),
    "div": ("divSchemes", DivScheme),
    "grad": ("gradSchemes", GradScheme),
    "laplacian": ("laplacianSchemes", LaplacianScheme),
    "snGrad": ("snGradSchemes", SnGradScheme),
    "interpolation": ("interpolationSchemes", InterpolationScheme),
}

#: Section name → value type, for the entries of a section no operation declared.
_SCHEME_TYPE_BY_SECTION: dict[str, Any] = dict(_SCHEMES_SECTIONS.values())


def _sanitize_name(s: str) -> str:
    """OpenFOAM key (``"div(phi,U)"``) → Python attr (``"div_phi_U"``).

    The Pydantic field uses the original key as its ``alias`` so OpenFOAM
    dictionary parsing finds the entry; ``populate_by_name=True`` also
    lets callers use the sanitized name directly when constructing
    instances in Python.
    """
    return (
        s.replace("(", "_")
        .replace(")", "")
        .replace(",", "_")
        .replace(".", "_")
        .replace(" ", "_")
        .replace("*", "_")
    )


def _register_entry(
    cls: type,
    section_name: str,
    key: str,
    value_type: Any,
    optional: bool = False,
) -> None:
    """Record one (section, key, value_type, optional) on ``cls._pending_sections``.

    Storage is per-subclass; the actual Pydantic submodels are
    (re-)synthesised by :func:`_rebuild_sections` after every change.
    ``optional`` entries become ``Optional[...]`` fields defaulting to ``None``
    (for domain-dependent keys like ``pRefCell`` that not every case carries).
    """
    section = cls._pending_sections.setdefault(section_name, {})  # type: ignore[attr-defined]
    attr_name = _sanitize_name(key)
    section.setdefault(attr_name, (value_type, key, optional))


def _expand_default(cls: type, data: Any) -> Any:
    """Fill missing required entries from an OpenFOAM ``default`` shorthand.

    A scheme section may name every operator explicitly *or* give a single
    ``default`` (``gradSchemes { default Gauss linear; }``) that OpenFOAM applies
    to every operator it doesn't spell out. The typed per-operator fields are
    required, so a tutorial that leans on ``default`` would fail to load. This
    before-validator expands ``default`` into any declared field the input omits
    (explicit entries always win), so real cases round-trip while validation still
    proves each operator the solver needs is covered.
    """
    if not isinstance(data, dict) or "default" not in data:
        return data
    default_value = data["default"]
    # ``default none`` is OpenFOAM's *sentinel* — "no default; an unlisted operator
    # is an error" — not a value to fill with. Expanding it would fabricate an
    # invalid ``none`` scheme; leave the required keys missing so the real gap shows —
    # a declared ``default`` too, which the sentinel would fail as a value.
    if isinstance(default_value, str) and default_value.strip() == "none":
        declared = "default" in cls.model_fields  # type: ignore[attr-defined]
        return {k: v for k, v in data.items() if k != "default"} if declared else data
    out = dict(data)
    for name, field_info in cls.model_fields.items():  # type: ignore[attr-defined]
        alias = field_info.alias or name
        if alias == "default":
            continue
        if alias not in out and name not in out and field_info.is_required():
            out[alias] = default_value
    return out


# The decorated before-validator, built once and attached to every synthesized
# section model. Typed ``Any``: create_model's ``__validators__`` wants decorated
# validators, whose pydantic descriptor type isn't expressible at the call site.
_EXPAND_DEFAULT_VALIDATOR: Any = model_validator(mode="before")(
    classmethod(_expand_default)  # type: ignore[arg-type]
)


def _tokenize_extras_validator(scheme_type: Any) -> Any:
    """Before-validator that turns a structured undeclared entry into its OpenFOAM token."""
    adapter: TypeAdapter[Any] = TypeAdapter(scheme_type)

    def _tokenize_extras(cls: type, data: Any) -> Any:
        # An undeclared key bypasses the typed fields, so a form-shaped scheme
        # (``{"type": "Gauss", ...}``) would otherwise be written as a sub-dict.
        if not isinstance(data, dict):
            return data
        fields = cls.model_fields  # type: ignore[attr-defined]
        declared = set(fields) | {info.alias for info in fields.values()}
        return {
            key: adapter.validate_python(value).openfoam_str()
            if isinstance(value, dict) and key not in declared
            else value
            for key, value in data.items()
        }

    return model_validator(mode="before")(classmethod(_tokenize_extras))  # type: ignore[arg-type]


def _rebuild_sections(cls: type) -> None:
    """(Re)synthesise every section submodel and re-attach to ``cls``.

    Pydantic v2 captures a snapshot of nested schemas at
    ``model_rebuild`` time, so adding fields to an already-attached
    section submodel doesn't propagate. Building each section from
    scratch via :func:`pydantic.create_model` and re-assigning the
    parent field works around this.
    """
    for section_name, entries in cls._pending_sections.items():  # type: ignore[attr-defined]
        field_defs: dict[str, Any] = {}
        for attr, (value_type, alias, optional) in entries.items():
            if optional:
                field_defs[attr] = (
                    Optional[value_type],
                    Field(alias=alias, default=None),
                )
            else:
                field_defs[attr] = (value_type, Field(alias=alias))
        validators = {"_expand_default": _EXPAND_DEFAULT_VALIDATOR}
        if section_name in _SCHEME_TYPE_BY_SECTION:
            validators["_tokenize_extras"] = _tokenize_extras_validator(
                _SCHEME_TYPE_BY_SECTION[section_name]
            )
        fresh = create_model(
            f"_{section_name}",
            __config__=ConfigDict(extra="allow", populate_by_name=True),
            # Attach the ``default``-expansion before-validator to the synthesized
            # section model so a tutorial that leans on ``default`` round-trips.
            __validators__=validators,
            **field_defs,
        )
        cls.model_fields[section_name] = FieldInfo(  # type: ignore[attr-defined]
            annotation=fresh, default=None
        )
    cls.model_rebuild(force=True)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Canonical starter schemes/solvers (the form prefill — see ``form_defaults``)
# ---------------------------------------------------------------------------


def _canonical_scheme(section_name: str, alias: str) -> Optional[dict[str, Any]]:
    """A runnable default value for one scheme entry, serialized as a form value.

    One canonical scheme per section (``Gauss linear`` grad/div, ``corrected``
    snGrad, …). The one nuance: a ``div`` term over a *flux* (``div(phi,U)``) gets a
    bounded ``upwind`` interpolation, while the viscous-stress divergence stays
    ``linear`` — the split OpenFOAM tutorials always make. Returns ``None`` for an
    unrecognised (passthrough ``str``) section.
    """
    if section_name == "ddtSchemes":
        return Euler().model_dump(by_alias=True)
    if section_name == "gradSchemes":
        return GaussGrad(interpolation=Linear()).model_dump(by_alias=True)
    if section_name == "divSchemes":
        interp = Upwind() if "phi" in alias else Linear()
        return GaussDiv(interpolation=interp).model_dump(by_alias=True)
    if section_name == "laplacianSchemes":
        return GaussLaplacian(interpolation=Linear(), sn_grad=Corrected()).model_dump(by_alias=True)
    if section_name == "snGradSchemes":
        return Corrected().model_dump(by_alias=True)
    if section_name == "interpolationSchemes":
        return Linear().model_dump(by_alias=True)
    return None


#: Standard corrector counts per algorithm-control section (keyed by section name).
_CONTROL_CORRECTORS: dict[str, dict[str, Any]] = {
    "PIMPLE": {"nOuterCorrectors": 1, "nCorrectors": 2, "nNonOrthogonalCorrectors": 0},
    "PISO": {"nCorrectors": 2, "nNonOrthogonalCorrectors": 0},
    "SIMPLE": {"nNonOrthogonalCorrectors": 0},
}


def _canonical_controls(section_name: str, declared_aliases: list[str]) -> dict[str, Any]:
    """A runnable algorithm-control block (e.g. ``PIMPLE { … }``) for the scaffold.

    The corrector counts come from the section name; the algorithm reads the block at
    run time even though the schema models it as optional/extra, so a starter must
    include it. Any declared control key (the closed-domain pressure reference
    ``pRefCell`` / ``pRefValue``) is seeded to 0 — harmless when a pressure BC already
    references the field, required when none does.
    """
    block: dict[str, Any] = dict(_CONTROL_CORRECTORS.get(section_name, {}))
    for alias in declared_aliases:
        block.setdefault(alias, 0)
    return block


def _canonical_solver(alias: str) -> dict[str, Any]:
    """A runnable linear-solver block for one ``solvers.<field>`` entry.

    Pressure-like fields (``p`` / ``p_rgh`` / ``pcorr`` / ``Phi``) get a symmetric
    ``PCG``/``DIC`` block; everything else (``U``, ``alpha.water``, …) a
    ``smoothSolver``. A ``<field>Final`` companion tightens ``relTol`` to 0.
    """
    is_final = alias.endswith("Final")
    base = alias[: -len("Final")] if is_final else alias
    b = base.lower()
    is_pressure = b == "p" or b.startswith("p_") or b.startswith("pcorr") or b == "phi"
    if is_pressure:
        return {
            "solver": "PCG",
            "preconditioner": "DIC",
            "tolerance": 1e-06,
            "relTol": 0.0 if is_final else 0.05,
        }
    return {
        "solver": "smoothSolver",
        "smoother": "symGaussSeidel",
        "tolerance": 1e-08,
        "relTol": 0.0 if is_final else 0.1,
    }


# ---------------------------------------------------------------------------
# Linear-solver block
# ---------------------------------------------------------------------------


#: The standard numeric controls of a solver block, as ``lduMatrix::solver`` reads them.
_CONTROLS: dict[str, TypeAdapter[Any]] = {
    "tolerance": TypeAdapter(float),
    "relTol": TypeAdapter(float),
    "maxIter": TypeAdapter(int),
    "minIter": TypeAdapter(int),
}


def _as_number(key: str, value: Any) -> Any:
    """``value`` of a numeric control as a number; a per-component one stays as read."""
    adapter = _CONTROLS.get(key)
    if adapter is None:
        return value
    text = value.strip() if isinstance(value, str) else ""
    if text.startswith("(") and text.endswith(")"):
        # A coupled solver sets one control per component, ``(1e-05 1e-05 1e-05)``: kept
        # as read so the file round-trips, yet each component must be a number.
        for component in text[1:-1].split():
            adapter.validate_python(component)
        return value
    return adapter.validate_python(value)


def _numeric_controls(block: Any) -> Any:
    """One ``solvers.<field>`` block with its scalar controls as numbers, in file order."""
    if not isinstance(block, dict):
        return block
    return {key: _as_number(key, value) for key, value in block.items()}


# An open dictionary, every key kept as read: ``solver``, ``smoother``, a nested
# ``preconditioner``, the component controls of a coupled block. The wizard's form pins a
# block's keys itself and recognises a block by its declaring none (``form_schema``).
SolverControls = Annotated[dict[str, Any], BeforeValidator(_numeric_controls)]


def _matches(pattern: str, name: str) -> bool:
    """True when ``pattern``, read as an OpenFOAM regular expression, matches all of ``name``."""
    try:
        return re.fullmatch(pattern, name) is not None
    except re.error:
        # The parser drops a key's quotes, so a literal key is tried as a pattern too.
        return False


def _covering_key(keys: Iterable[str], name: str) -> Optional[str]:
    """The key OpenFOAM reads ``name`` from: the exact one, else the last matching pattern."""
    stored = list(keys)
    if name in stored:
        return name
    return next((key for key in reversed(stored) if _matches(key, name)), None)


class RelaxationFactors(BaseModel):
    """``relaxationFactors`` of ``system/fvSolution``: a factor per field name or pattern.

    A key is kept as the file spells it, a pattern (``"(U|k|epsilon)"``) included. Entries
    in OpenFOAM's older flat layout stay in the model as read. Plain data, thread-safe.

    Example::

        RelaxationFactors(fields={"p": 0.3}, equations={"U": 0.7})
    """

    model_config = ConfigDict(extra="allow")

    fields: Optional[dict[str, float]] = None
    equations: Optional[dict[str, float]] = None


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------


@IOStrategy(OF("system/fvSchemes"))
class fvSchemes(BaseConfig):
    """Base class for per-spec ``system/fvSchemes`` subclasses.

    Operations on a spec declare which entries they read via
    ``@<Subclass>.add(...)``. Each call extends the subclass with one
    or more typed fields, scoped to the section the short-name maps
    to (``ddt → ddtSchemes``, ``div → divSchemes``, …). Unknown short
    names pass through unchanged with ``str`` typing.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    _synthesize_per_spec: ClassVar[bool] = True
    _section_classes: ClassVar[dict[str, type]] = {}
    _pending_sections: ClassVar[dict[str, dict[str, Any]]] = {}
    _finalized: ClassVar[bool] = False

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """A canonical, ready-to-edit prefill for every required scheme this spec needs.

        The per-operator scheme fields are required-but-defaultless (so validation
        proves each operator is covered), which leaves ``model_construct`` — and thus
        the form prefill — empty. This fills each required entry with a runnable
        canonical scheme (:func:`_canonical_scheme`), keyed by its OpenFOAM alias.
        """
        out: dict[str, Any] = {}
        for section_name, entries in cls._pending_sections.items():
            section_out: dict[str, Any] = {}
            for _attr, (_value_type, alias, optional) in entries.items():
                if optional:
                    continue
                scheme = _canonical_scheme(section_name, alias)
                if scheme is not None:
                    section_out[alias] = scheme
            if section_out:
                out[section_name] = section_out
        return out or None

    @classmethod
    def add(cls, **section_to_keys: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Extend this subclass with typed entries.

        Each kwarg maps a short section name to either a single entry
        key (``"div(phi,U)"``) or a list of keys. Returns an identity
        decorator so call sites can stack ``@<Subclass>.add(...)`` on
        top of ``@spec.operation(...)``.
        """
        for short_name, keys in section_to_keys.items():
            section_name, value_type = _SCHEMES_SECTIONS.get(short_name, (short_name, str))
            if not isinstance(keys, list):
                keys = [keys]
            for key in keys:
                _register_entry(cls, section_name, key, value_type)
        _rebuild_sections(cls)

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator


@IOStrategy(OF("system/fvSolution"))
class fvSolution(BaseConfig):
    """Base class for per-spec ``system/fvSolution`` subclasses.

    ``@<Subclass>.add(*fields)`` declares which fields the operation solves for.
    ``solvers`` holds every block of the file under the key the file spells, a
    pattern (``"(U|k|epsilon)"``) included; a declared field must be covered by its
    own key or by a pattern. Other top-level sections (``PIMPLE``, ``SIMPLE``, …)
    pass through via ``extra="allow"``. A slice of a ``backend`` types its blocks as
    the linear-solver plugins that run on it, else they stay open dictionaries.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    #: The name ``spec.config`` gives a per-spec subclass: ``<spec>_fvSolution``.
    config_name: ClassVar[str] = "fvSolution"

    _synthesize_per_spec: ClassVar[bool] = True
    _pending_sections: ClassVar[dict[str, dict[str, Any]]] = {}
    _finalized: ClassVar[bool] = False
    # Declared ``solvers`` entry -> whether a case must cover it.
    _declared_solvers: ClassVar[dict[str, bool]] = {}
    #: The linear-solver backend of the blocks (``"ginkgo"``, ``"openfoam"``); one per slice.
    backend: ClassVar[Optional[str]] = None
    #: Further backends whose plugins type a block the ``backend`` plugins do not hold.
    also_typed: ClassVar[tuple[str, ...]] = ()

    solvers: Optional[dict[str, SolverControls]] = None
    relaxationFactors: Optional[RelaxationFactors] = None

    @model_validator(mode="before")
    @classmethod
    def _drop_absent_sections(cls, data: Any) -> Any:
        """Read a ``None`` section as absent, so the dump of a loaded case validates again."""
        if not isinstance(data, dict):
            return data
        return {key: value for key, value in data.items() if value is not None}

    @model_validator(mode="after")
    def _check_declared_solvers(self) -> Self:
        """Require a block for every declared field; the backend judges the block itself."""
        if self.solvers is None:
            # A file without the section is no case of this slice yet, as for any other section.
            return self
        # ``missing``: a slice the file carries nothing of counts as absent.
        errors = [
            InitErrorDetails(type="missing", loc=("solvers", name), input=self.solvers)
            for name in self.required_solvers()
            if self.solver_key(name) is None
        ]
        if errors:
            raise ValidationError.from_exception_data(type(self).__name__, errors)
        return self

    @model_validator(mode="after")
    def _warn_unknown_solvers(self) -> Self:
        """Warn about a declared block whose solver no plugin of the backends holds."""
        if self.backend is None:
            return self
        # Such a block is kept as an open dictionary; a typo ("PGC") would else go unnoticed.
        # A known name whose block the plugin refuses is no typo: the backend judges it.
        known = {
            plugin.model_fields["solver"].default
            for backend in self._backends()
            for plugin in Registered(LinearSolver, backend=backend).plugins()
        }
        for key in sorted(self.declared_keys("solvers") or ()):
            block = (self.solvers or {})[key]
            name = block.get("solver") if isinstance(block, dict) else None
            if name is not None and name not in known:
                warnings.warn(
                    f"{type(self).__name__}: solvers.{key} names the solver "
                    f"{name!r}, which no {'/'.join(self._backends())} plugin "
                    f"holds; it is kept as written",
                    stacklevel=2,
                )
        return self

    def solver_key(self, field: str) -> Optional[str]:
        """The ``solvers`` key OpenFOAM reads ``field`` from, or ``None`` when none covers it.

        The exact key wins, else the last pattern that matches the whole name.

        Example::

            config.solvers[config.solver_key("U")]
        """
        return _covering_key(self.solvers or {}, field)

    def declared_keys(self, section: str) -> Optional[set[str]]:
        """The ``solvers`` keys covering the declared fields; every other section whole."""
        if section != "solvers":
            return None
        keys = {self.solver_key(name) for name in self._declared_solvers}
        return {key for key in keys if key is not None}

    @classmethod
    def required_solvers(cls) -> list[str]:
        """The ``solvers`` entries a case of this slice must cover, in declaration order.

        Each added field, and its ``Final`` companion unless the slice left it optional.

        Example::

            Slice.add("p")
            Slice.required_solvers()  # ["p", "pFinal"]
        """
        return [name for name, required in cls._declared_solvers.items() if required]

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """A canonical, runnable ``fvSolution`` prefill.

        Fills each required ``solvers.<field>`` entry with a runnable linear-solver
        block (:func:`_canonical_solver`), and emits an algorithm-control block for
        each declared control section (``PIMPLE`` / ``PISO`` / ``SIMPLE`` —
        :func:`_canonical_controls`) so the case actually runs: the solver reads e.g.
        ``PIMPLE`` at run time even though the schema treats it as optional/extra.
        """
        out: dict[str, Any] = {}
        solvers_out = {name: _canonical_solver(name) for name in cls.required_solvers()}
        if solvers_out:
            out["solvers"] = solvers_out
        for section_name, entries in cls._pending_sections.items():
            aliases = [alias for _attr, (_vt, alias, _opt) in entries.items()]
            block = _canonical_controls(section_name, aliases)
            if block:
                out[section_name] = block
        return out or None

    @classmethod
    def _backends(cls) -> tuple[str, ...]:
        """The backends whose plugins type a block, in the order they are tried."""
        return (cls.backend, *cls.also_typed) if cls.backend else ()

    @classmethod
    def _block_type(cls) -> Any:
        """A plugin of the slice's backends, else the open block."""
        if cls.backend is None:
            return SolverControls
        plugins = tuple(
            Annotated[Any, Registered(LinearSolver, backend=backend)] for backend in cls._backends()
        )
        return Annotated[Union[(*plugins, SolverControls)], Field(union_mode="left_to_right")]  # noqa: UP007

    @classmethod
    def add(
        cls, *fields: str, final_required: bool = True
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Declare solver entries the operation needs.

        Each ``field`` is recorded with its ``<field>Final`` companion: on the final
        (in PISO mode: every) outer iteration ``fvMatrix::solve`` selects the
        ``Final`` solver settings, so OpenFOAM requires both dictionaries. A case
        covers an entry with a key of that name or with a pattern matching it.
        A steady (SIMPLE) slice has no final outer iteration: it passes
        ``final_required=False`` so a case without ``Final`` entries loads.
        """
        declared = dict(cls._declared_solvers)
        for field_name in fields:
            declared.setdefault(field_name, True)
            declared.setdefault(f"{field_name}Final", final_required)
        cls._declared_solvers = declared
        required: Any = Field(json_schema_extra={"required": [*cls.required_solvers()]})
        blocks: Any = Annotated[dict[str, cls._block_type()], required]  # type: ignore[misc]
        cls.model_fields["solvers"] = FieldInfo(annotation=Optional[blocks], default=None)
        _rebuild_sections(cls)

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator

    @classmethod
    def add_controls(cls, section: str, **key_to_type: Any) -> None:
        """Declare OPTIONAL control entries under a top-level ``section``.

        For algorithm-control keys the solver reads straight from the dict —
        e.g. ``PIMPLE { pRefCell; pRefValue; }`` for closed-domain pressure
        referencing. Optional (default ``None``) so cases that don't need them
        (open domains with a fixed-pressure BC) still validate, and
        ``exclude_none`` keeps them out of the written file unless set.
        """
        for key, value_type in key_to_type.items():
            _register_entry(cls, section, key, value_type, optional=True)
        _rebuild_sections(cls)


class transportFvSolution(fvSolution):  # noqa: N801
    """``system/fvSolution`` of a closure shared by the backends, with open solver blocks.

    Use it through ``spec.config(transportFvSolution)`` for a turbulence model's
    transported fields, added with ``final_required=False``: the closure does not know
    whether the algorithm is steady. Its starter still holds the ``Final`` blocks, which
    a transient run needs and a steady one ignores. Other slices keep :class:`fvSolution`.

    Example::

        Slice = spec.config(transportFvSolution)
        Slice.add("k", final_required=False)
    """

    @classmethod
    def form_defaults(cls) -> Optional[dict[str, object]]:
        """The :class:`fvSolution` starter with a block for every declared entry."""
        defaults = dict(super().form_defaults() or {})
        if cls._declared_solvers:
            defaults["solvers"] = {name: _canonical_solver(name) for name in cls._declared_solvers}
        return defaults or None


class neonFvSolution(fvSolution):  # noqa: N801
    """``system/fvSolution`` of a NeoN solver, its Ginkgo and OpenFOAM blocks typed as plugins.

    Use it through ``spec.config(neonFvSolution)``; other solvers keep :class:`fvSolution`
    and its open blocks. A Ginkgo-named block (``solver Cg; preconditioner Ic;``) is typed
    as its Ginkgo plugin; an OpenFOAM-named one as its OpenFOAM plugin, saved under
    OpenFOAM's names, and it becomes its Ginkgo plugin only at run start
    (``build_neon_solver_settings``). A ``solver Ginkgo`` block is
    :class:`~neofoam.linear_solvers.GinkgoNative`. A block no plugin holds stays the open
    dictionary it is on disk; an unknown solver name warns. Nothing is checked for the
    field or its matrix. The plugins are read when a block is validated,
    so one registered later is accepted.

    Example::

        Slice = spec.config(neonFvSolution)
        Slice.add("p")
    """

    backend: ClassVar[Optional[str]] = "ginkgo"
    also_typed: ClassVar[tuple[str, ...]] = ("openfoam",)


class openfoamFvSolution(fvSolution):  # noqa: N801
    """``system/fvSolution`` of a pybFoam solver, with OpenFOAM's own solver names typed.

    Use it through ``spec.config(openfoamFvSolution)``. The typed model only describes the
    file: OpenFOAM reads the file itself at run time. A block the plugins cannot hold (a
    library solver) stays the open dictionary it is on disk; an unknown solver name
    warns. The plugins are read when a block is validated.

    Example::

        Slice = spec.config(openfoamFvSolution)
        Slice.add("p")
    """

    backend: ClassVar[Optional[str]] = "openfoam"
