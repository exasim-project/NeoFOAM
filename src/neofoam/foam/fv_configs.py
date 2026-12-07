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

import functools
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Callable, ClassVar, Iterable, Literal, Optional, Union, cast

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    GetCoreSchemaHandler,
    GetJsonSchemaHandler,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    ValidationError,
    ValidationInfo,
    create_model,
    model_validator,
)
from pydantic.fields import FieldInfo
from pydantic.json_schema import JsonSchemaValue
from pydantic_core import CoreSchema, InitErrorDetails, core_schema
from typing_extensions import Self

from neofoam.core.lookup import as_read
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
from neofoam.io import OF, BaseConfig, IOStrategy, Label
from neofoam.io.strategies.openfoam_strategy import DeclaredEntries
from neofoam.linear_solvers import SOLVERS, Keyed
from neofoam.linear_solvers.ginkgo.solvers import check_config_file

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
    "maxIter": TypeAdapter(Label),
    "minIter": TypeAdapter(Label),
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
            adapter.validate_json(component)  # a token parses as a number: a label refuses 50.0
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


def _merged(first: tuple[str, ...], then: tuple[str, ...]) -> tuple[str, ...]:
    """``first`` followed by the backends of ``then`` it lacks."""
    return tuple(dict.fromkeys((*first, *then)))


def _block_type(backends: tuple[str, ...]) -> Any:
    """The plugin a block names in the first of ``backends`` that has it, else the open block."""
    if not backends:
        return SolverControls
    plugins = tuple(Annotated[Any, Keyed(SOLVERS, backend, "solver")] for backend in backends)
    union: Any = Annotated[Union[(*plugins, SolverControls)], Field(union_mode="left_to_right")]  # noqa: UP007
    # Checked before the union: a refused block falls back to the open one, which would
    # keep a ``configFile`` no plugin of the solver it names reads.
    return Annotated[union, BeforeValidator(check_config_file)]


@functools.cache
def _block_adapter(backends: tuple[str, ...]) -> TypeAdapter[Any]:
    """The validator of a block of ``backends``; it reads the plugins when it validates."""
    return TypeAdapter(_block_type(backends))


def _is_known(block: dict[str, Any], backends: tuple[str, ...]) -> bool:
    """Whether a plugin of ``backends`` is registered for ``block``'s solver."""
    return any(Keyed(SOLVERS, backend, "solver").select(block) for backend in backends)


def _at_key(key: str, error: Any) -> InitErrorDetails:
    """``error`` located under the ``solvers`` key ``key``."""
    details: InitErrorDetails = {
        "type": error["type"],
        "loc": (key, *error["loc"]),
        "input": error["input"],
    }
    if "ctx" in error:
        details["ctx"] = error["ctx"]
    return details


@dataclass(frozen=True)
class _Declared:
    """A declared ``solvers`` entry: whether a case must cover it, and its backends."""

    required: bool
    backends: tuple[str, ...]


def _dump_as_read(blocks: Any, handler: SerializerFunctionWrapHandler) -> Any:
    """The blocks dumped, one typed under an equivalent name as read unless it was changed."""
    return handler({key: as_read(block) for key, block in blocks.items()})


def _declared_entries(names: Iterable[str]) -> type[BaseModel]:
    """A model naming declared sub-dict entries, which reading resolves by regex key."""
    # Aliased: a field name such as ``alpha.water`` is no identifier.
    entries: Any = {
        f"entry{index}": (Optional[Any], Field(None, alias=name))
        for index, name in enumerate(names)
    }
    return create_model("DeclaredNames", **entries)


class _TypedBlocks:
    """``solvers``: each block of a declared field typed by that field's backends."""

    def __init__(self, declared: dict[str, _Declared]) -> None:
        self.declared = declared

    def backends(self, keys: Iterable[str]) -> dict[str, tuple[str, ...]]:
        """The backends of each block of ``keys`` that is a declared field with backends."""
        return {
            key: self.declared[key].backends
            for key in keys
            if key in self.declared and self.declared[key].backends
        }

    def __get_pydantic_core_schema__(
        self, source: Any, handler: GetCoreSchemaHandler
    ) -> CoreSchema:
        """Validate each block as the plugin of its backends, else as the open block."""
        open_blocks = handler(source)

        def typed(solvers: Any, info: ValidationInfo) -> dict[str, Any]:
            if not isinstance(solvers, dict):
                raise ValueError(f"solvers must be a dictionary, not {solvers!r}")
            backends = self.backends(solvers)
            typed_blocks: dict[str, Any] = {}
            errors: list[InitErrorDetails] = []
            for key, block in solvers.items():
                try:
                    typed_blocks[key] = _block_adapter(backends.get(key, ())).validate_python(
                        block, context=info.context
                    )
                except ValidationError as exc:
                    # Name the block in each error, as a plain dict field would.
                    errors += [_at_key(key, error) for error in exc.errors()]
            if errors:
                raise ValidationError.from_exception_data("solvers", errors)
            return typed_blocks

        return core_schema.with_info_plain_validator_function(
            typed,
            json_schema_input_schema=open_blocks,
            serialization=core_schema.wrap_serializer_function_ser_schema(_dump_as_read),
        )

    def __get_pydantic_json_schema__(
        self, schema: CoreSchema, handler: GetJsonSchemaHandler
    ) -> JsonSchemaValue:
        """The open blocks, and per declared field the plugins of its backends."""
        published = handler(schema)
        properties = {
            name: handler(_block_adapter(entry.backends).core_schema)
            for name, entry in self.declared.items()
            if entry.backends
        }
        return {**published, "properties": properties} if properties else published


class RelaxationFactors(BaseModel):
    """``relaxationFactors`` of ``system/fvSolution``: a factor per field name.

    A regex entry such as ``"(U|k|epsilon)"`` is no key of it and stays in the file on
    save. Relaxation is optional: a field relaxes only by its own entry. A ``default``
    entry and the entries of OpenFOAM's older flat layout stay in the model as read but
    relax nothing, unlike in OpenFOAM. Plain data, thread-safe.

    Example::

        RelaxationFactors(fields={"p": 0.3}, equations={"U": 0.7})
    """

    model_config = ConfigDict(extra="allow")

    fields: Optional[dict[str, float]] = None
    equations: Optional[dict[str, float]] = None

    def field_factor(self, name: str, final_iter: bool) -> float:
        """The ``fields`` factor of ``name``, 1.0 (no relaxation) without one.

        Use it for a field's explicit relaxation (``psi = prev + alpha * (psi - prev)``).
        Relaxation is optional: only an explicit entry counts. On the final iteration only
        ``<name>Final`` does, with no fallback to ``name``, as OpenFOAM's
        ``GeometricField::relax()``. Unlike OpenFOAM, a ``default`` entry and the flat
        layout without a ``fields`` sub-dict are ignored. ``equations`` factors never count:
        they relax the matrix.

        Example::

            RelaxationFactors(fields={"p": 0.3}).field_factor("p", True)  # 1.0
        """
        key = f"{name}Final" if final_iter else name
        return (self.fields or {}).get(key, 1.0)


#: The ``relaxationFactors`` sub-dicts: explicit field and implicit equation relaxation.
RelaxationKind = Literal["fields", "equations"]


def _relaxation_factors(declared: dict[str, tuple[str, ...]]) -> type[RelaxationFactors]:
    """:class:`RelaxationFactors` whose sub-dicts resolve the ``declared`` names by regex key."""
    sections: Any = {
        kind: (
            Optional[Annotated[dict[str, float], DeclaredEntries(_declared_entries(names))]],
            None,
        )
        for kind, names in declared.items()
    }
    return create_model("RelaxationFactors", __base__=RelaxationFactors, **sections)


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

    A declared entry that only a regex key such as ``"div\\(phi,.*\\)"`` gives
    loads from it; the regex entry itself is never a key of the config.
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
    ``solvers`` holds the literal blocks of the file and the declared fields: a regex
    solver key such as ``"(U|nuTilda)"`` is never a key of it. A declared field the
    regex matches loads from it (``solvers.U``), and the regex entry stays in the file
    on save; an edit of that field is written as a literal ``U`` entry. Other top-level
    sections (``PIMPLE``, ``SIMPLE``, …) pass through via ``extra="allow"``. A field
    added with a ``backend`` has its block typed as the linear-solver plugin of that
    backend its solver names; every other block stays the open dictionary it is on
    disk. The slice itself knows no backend.
    """

    model_config = ConfigDict(extra="allow", populate_by_name=True)

    #: The name ``spec.config`` gives a per-spec subclass: ``<spec>_fvSolution``.
    config_name: ClassVar[str] = "fvSolution"

    _synthesize_per_spec: ClassVar[bool] = True
    _pending_sections: ClassVar[dict[str, dict[str, Any]]] = {}
    _finalized: ClassVar[bool] = False
    # Declared ``solvers`` entry -> whether a case must cover it, and its backends.
    _declared_solvers: ClassVar[dict[str, _Declared]] = {}
    # ``relaxationFactors`` sub-dict -> the names declared under it, ``Final`` companions included.
    _declared_relaxation: ClassVar[dict[str, tuple[str, ...]]] = {}

    solvers: Optional[dict[str, SolverControls]] = None
    relaxationFactors: Optional[RelaxationFactors] = None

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
            if name not in self.solvers
        ]
        if errors:
            raise ValidationError.from_exception_data(type(self).__name__, errors)
        return self

    @model_validator(mode="after")
    def _warn_unknown_solvers(self) -> Self:
        """Warn about a typed block whose solver no plugin of its backends holds."""
        # Such a block is kept as an open dictionary; a typo ("PGC") would else go unnoticed.
        # A known name whose block the plugin refuses is no typo: the backend judges it.
        solvers = self.solvers or {}
        for key, backends in sorted(_TypedBlocks(self._declared_solvers).backends(solvers).items()):
            block = solvers[key]
            if isinstance(block, dict) and "solver" in block and not _is_known(block, backends):
                warnings.warn(
                    f"{type(self).__name__}: solvers.{key} names the solver "
                    f"{block['solver']!r}, which no {'/'.join(backends)} plugin "
                    f"holds; it is kept as written",
                    stacklevel=2,
                )
        return self

    @classmethod
    def load_relaxation_factors(
        cls, case_dir: Union[Path, str] = ".", mesh_region: str = "region0"
    ) -> RelaxationFactors:
        """The case's ``relaxationFactors``, validated as this slice declares them.

        Use it where a solver reads its factors at run time without loading the whole
        slice. Only this section is validated, so a ``solvers`` block the slice would
        reject does not stop a run. Without the section, or with one that is no
        dictionary, every factor is 1.0. ``mesh_region`` names the region whose
        ``system/<region>/fvSolution`` is read; ``region0`` is the case's own.

        Example::

            PimpleFvSolution.load_relaxation_factors().field_factor("p", final_iter)
        """
        raw = cls.load(case_dir=case_dir, validate=False, mesh_region=mesh_region).relaxationFactors
        if raw is not None and not isinstance(raw, dict):
            return RelaxationFactors()  # OpenFOAM ignores a relaxationFactors that is no dictionary
        annotation: Any = cls.model_fields["relaxationFactors"].annotation
        factors = TypeAdapter(annotation).validate_python(raw)
        return factors if factors is not None else RelaxationFactors()

    @classmethod
    def required_solvers(cls) -> list[str]:
        """The ``solvers`` entries a case of this slice must cover, in declaration order.

        Each added field, and its ``Final`` companion unless the slice left it optional.

        Example::

            Slice.add("p")
            Slice.required_solvers()  # ["p", "pFinal"]
        """
        return [name for name, entry in cls._declared_solvers.items() if entry.required]

    @model_validator(mode="before")
    @classmethod
    def _drop_absent_sections(cls, data: Any) -> Any:
        """A section dumped as ``None`` is absent: a PIMPLE case loads no ``SIMPLE`` block."""
        if not isinstance(data, dict):
            return data
        return {
            key: value
            for key, value in data.items()
            if value is not None or key not in cls.model_fields
        }

    @classmethod
    def declared_solvers(cls) -> list[str]:
        """Every ``solvers`` entry the slice declares, in declaration order.

        Each added field and its ``Final`` companion, required or not; use
        :meth:`required_solvers` for the ones a case must cover.

        Example::

            Slice.add("k", final_required=False)
            Slice.declared_solvers()  # ["k", "kFinal"]
        """
        return list(cls._declared_solvers)

    @classmethod
    def solver_fields(cls) -> list[str]:
        """The fields the slice solves for, as passed to :meth:`add`: no ``Final`` companion.

        Example::

            Slice.add("U", "p")
            Slice.solver_fields()  # ["U", "p"]
        """
        return [name for name in cls._declared_solvers if f"{name}Final" in cls._declared_solvers]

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
            # A sub-dict control (``residualControl``) has no runnable scalar to seed.
            aliases = [
                alias for _attr, (vt, alias, _opt) in entries.items() if vt in (int, Label, float)
            ]
            block = _canonical_controls(section_name, aliases)
            if block:
                out[section_name] = block
        return out or None

    @classmethod
    def add(
        cls, *fields: str, backend: Optional[str] = None, final_required: bool = True
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Require a ``solvers`` block for each field; type it by ``<backend>.<solver>``.

        Each ``field`` is recorded with its ``<field>Final`` companion: on the final
        (in PISO mode: every) outer iteration ``fvMatrix::solve`` selects the
        ``Final`` solver settings, so OpenFOAM requires both dictionaries. A case
        covers an entry with a key of that name or with a regex key matching it.
        A steady (SIMPLE) slice has no final outer iteration: it passes
        ``final_required=False`` so a case without ``Final`` entries loads.

        ``backend`` is the linear-solver backend the solver runs the field on; without
        one the block stays open. A NeoN field is ``"ginkgo"``: a block under an OpenFOAM
        name is then its Ginkgo equivalent (``openfoam_aliases``). A field added again keeps
        whether it is required from its first declaration and gains the new backend after
        its own, tried in that order. It returns a decorator, so an operation can declare
        its entries.

        Example::

            Slice = spec.config(fvSolution)
            Slice.add("p", "U", backend="ginkgo")
        """
        declared = dict(cls._declared_solvers)
        backends = () if backend is None else (backend,)
        for field_name in fields:
            for name, needed in ((field_name, True), (f"{field_name}Final", final_required)):
                held = declared.get(name, _Declared(needed, ()))
                declared[name] = _Declared(held.required, _merged(held.backends, backends))
        cls._declared_solvers = declared
        required: Any = Field(json_schema_extra={"required": [*cls.required_solvers()]})
        blocks: Any = Annotated[
            dict[str, SolverControls],
            _TypedBlocks(declared),
            DeclaredEntries(_declared_entries(declared)),
            required,
        ]
        cls.model_fields["solvers"] = FieldInfo(
            annotation=cast(Any, Optional[blocks]), default=None
        )
        _rebuild_sections(cls)

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            return fn

        return _decorator

    @classmethod
    def relax(
        cls, *fields: str, kind: RelaxationKind
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Declare the relaxation factors of ``fields`` the operation reads, with their ``Final``.

        ``kind`` is the ``relaxationFactors`` sub-dict: ``"equations"`` for a matrix's
        ``relax()``, ``"fields"`` for a field's. A declared factor loads from its own key
        or from a regex key matching it (``"(U|k)" 0.7`` gives ``U``), like the
        ``solvers`` blocks of :meth:`add`. Every factor is optional: OpenFOAM leaves a
        field without one unrelaxed. It returns a decorator, so an operation can
        declare what it relaxes.

        Example::

            @Slice.relax("U", kind="equations")
            def momentum(...): ...
        """
        declared = dict(cls._declared_relaxation)
        names = [name for field_name in fields for name in (field_name, f"{field_name}Final")]
        declared[kind] = tuple(dict.fromkeys((*declared.get(kind, ()), *names)))
        cls._declared_relaxation = declared
        factors: Any = _relaxation_factors(declared)
        cls.model_fields["relaxationFactors"] = FieldInfo(
            annotation=cast(Any, Optional[factors]), default=None
        )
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
