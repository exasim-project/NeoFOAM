# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Workflows (a pipeline run once per table row), chains of them and the final contract."""

from __future__ import annotations

import inspect
import keyword
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated, Any, Optional, TypeAlias, Union, get_args, get_origin, get_type_hints

from pydantic import ConfigDict, Field
from pydantic.dataclasses import dataclass as checked_dataclass

#: The step kinds of a workflow, in their order: the run's setup first, its commands last.
_ORDER = {"from_template": 0, "configs": 1, "patch": 1, "take": 1, "run": 2}

#: Keys every run of a study already has (see :data:`Runs`).
_RESERVED = {"id", "workflow", "path"}

#: The runs of a stage, one dict each: ``id``, ``workflow``, the table's columns, ``path``.
Runs: TypeAlias = list[dict[str, str]]


@dataclass(frozen=True)
class Param:
    """A value a workflow's table gives per row: the cell of column *name* (see ``param``)."""

    name: str


def fill(value: Any, cells: Mapping[str, str]) -> Any:
    """*value* with every :class:`Param` replaced by its cell of one table row."""
    if isinstance(value, Param):
        return cells[value.name]
    if isinstance(value, Mapping):
        return {key: fill(item, cells) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(fill(item, cells) for item in value)
    return value


def launched(argv: Sequence[Any], np: Union[int, Param]) -> list[Any]:
    """A ``run`` step's command: *argv* under ``mpirun -np {threads}`` for an *np* above 1."""
    # A Snakefile rule's shell serves every row, so a param np wraps even a row's np of 1.
    if isinstance(np, Param) or np > 1:
        return ["mpirun", "-np", "{threads}", *argv]
    return list(argv)


def _params_in(value: Any) -> Iterator[str]:
    if isinstance(value, Param):
        yield value.name
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _params_in(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _params_in(item)


def _usable(name: str) -> bool:
    """Whether *name* can be a Snakefile rule, variable or keyword argument."""
    return name.isidentifier() and not keyword.iskeyword(name)


@dataclass(frozen=True)
class Workflow:
    """A case pipeline run once per row of its CSV table; make one with ``Pipeline.over``.

    ``a & b`` puts workflows side by side, ``a >> b`` makes ``b`` take from ``a`` (a
    :class:`Chain`). The name names the rule and the runs' folder ``runs/<name>/<id>``.
    Each step is ``(kind, args)``. Example::

        hexes = (from_template("mesh/hex") | run("blockMesh")).over("hex.csv")
    """

    name: str
    table: str
    steps: tuple[tuple[str, Any], ...]

    def __post_init__(self) -> None:
        """Raise on steps a study cannot set up or export, or on unusable names."""
        kinds = [kind for kind, _ in self.steps]
        if kinds.count("from_template") != 1 or kinds[0] != "from_template":
            raise ValueError(f"workflow {self.name}: steps {kinds} must start with from_template")
        if [_ORDER[k] for k in kinds] != sorted(_ORDER[k] for k in kinds):
            raise ValueError(f"workflow {self.name}: steps {kinds}: run steps must come last")
        if not _usable(self.name):
            raise ValueError(f"workflow name {self.name!r} must be an identifier: .over(name=...)")
        bad = [c for c in self.columns() if not _usable(c) or c in _RESERVED]
        if bad:
            raise ValueError(
                f"{self.table}: columns {bad} must be identifiers other than {sorted(_RESERVED)}"
            )
        self._check_paths()

    def _check_paths(self) -> None:
        """Raise on a set-up path outside the run, or one a take replaces."""
        written = [PurePosixPath(a["file"]) for a in self.args("patch")]
        written += [PurePosixPath(c.get_default_path()) for a in self.args("configs") for c in a]
        taken = [PurePosixPath(a["path"]) for a in self.args("take")]
        for path in [*written, *taken]:
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"workflow {self.name}: {path} must stay inside the run")
        for path in written:
            if any(t == path or t in path.parents for t in taken):
                raise ValueError(f"workflow {self.name}: {path} is taken: patch it upstream")

    @property
    def template(self) -> str:
        """The template folder the runs start from."""
        return str(self.steps[0][1])

    def args(self, kind: str) -> list[Any]:
        """The arguments of every step of *kind*, in order."""
        return [args for k, args in self.steps if k == kind]

    def columns(self, kinds: Sequence[str] = tuple(_ORDER)) -> list[str]:
        """The table columns the steps of *kinds* read, in order of first use."""
        names = [
            name
            for kind, args in self.steps
            if kind in kinds
            for name in ([args["by"]] if kind == "take" else _params_in(args))
        ]
        return list(dict.fromkeys(names))

    def outputs(self) -> list[str]:
        """Every output its ``run`` steps declare; a trailing ``/`` marks a directory."""
        return [out for args in self.args("run") for out in args.get("outputs", ())]

    def nps(self) -> list[Union[int, Param]]:
        """Each ``run`` step's number of cores ``np``: an int or a :class:`Param`."""
        return [args.get("np", 1) for args in self.args("run")]

    def logs(self) -> list[str]:
        """Each ``run`` step's log: ``log.<program>``, numbered from a program's second use."""
        seen: Counter[str] = Counter()
        logs = []
        for args in self.args("run"):
            program = args["args"][0]
            name = program.name if isinstance(program, Param) else Path(program).name
            seen[name] += 1
            logs.append(args.get("log") or f"log.{name}" + (f".{seen[name]}" * (seen[name] > 1)))
        return logs

    def __and__(self, other: Union[Workflow, Chain]) -> Chain:
        """This workflow and *other* side by side."""
        return Chain.of(self) & other

    def __rshift__(self, other: Union[Workflow, Chain, Callable[..., Any]]) -> Chain:
        """*other* after this workflow."""
        return Chain.of(self) >> other


@dataclass(frozen=True)
class Out:
    """Marks a final-function parameter as a file it writes: ``Annotated[Path, Out("x.png")]``.

    The path is relative to the work folder; the Snakefile lists it as the final rule's
    ``output:``. Example::

        def compare(
            runs: Annotated[Runs, "centreline.csv"], plot: Annotated[Path, Out("compare.png")]
        ) -> None: ...
    """

    path: str


@checked_dataclass(frozen=True, config=ConfigDict(extra="forbid"))
class Final:
    """The final function (``module:function``), the run file each ``Runs`` reads, its outputs."""

    function: Annotated[str, Field(pattern=r"^[A-Za-z_]\w*:[A-Za-z_]\w*$")]
    runs: dict[str, str] = Field(min_length=1)
    outputs: dict[str, str] = Field(default_factory=dict)


def contract(function: Callable[..., Any]) -> Final:
    """The contract of *function*, read from its ``Runs`` and ``Path``/``Out`` annotations."""
    if function.__qualname__ != function.__name__ or not function.__name__.isidentifier():
        raise TypeError(f"{function.__qualname__}: the final function must be a module-level def")
    hints = get_type_hints(function, include_extras=True)
    runs, outputs = {}, {}
    for name, parameter in inspect.signature(function).parameters.items():
        hint = hints.get(name)
        base, *meta = get_args(hint) if get_origin(hint) is Annotated else (hint,)
        named = parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        if named and base == Runs and len(meta) == 1 and isinstance(meta[0], str):
            runs[name] = meta[0]
        elif named and base is Path and len(meta) == 1 and isinstance(meta[0], Out):
            outputs[name] = meta[0].path
        else:
            raise TypeError(
                f"{function.__name__}: make {name!r} a named parameter, annotated as "
                "Annotated[Runs, 'file'] or Annotated[Path, Out('file')]"
            )
    if not runs:
        raise TypeError(f"{function.__name__} needs a parameter Annotated[Runs, 'file']")
    module = Path(inspect.getfile(function)).stem  # also for a study run as __main__
    return Final(f"{module}:{function.__name__}", runs, outputs)


@dataclass(frozen=True)
class Chain:
    """Stages of workflows, each taking from the one before, maybe ending in a final function.

    ``&`` joins workflows into one stage, ``>>`` appends a stage or the final function
    (kept as its :class:`Final` contract). ``>>`` binds tighter than ``&``: bracket the
    groups. Example::

        chain = (hexes & prisms) >> (neon & openfoam) >> compare
    """

    stages: tuple[tuple[Workflow, ...], ...]
    final: Optional[Final] = None

    @classmethod
    def of(cls, item: Union[Workflow, Chain]) -> Chain:
        """*item* as a chain; anything but a workflow or chain raises."""
        if isinstance(item, Chain):
            return item
        if isinstance(item, Workflow):
            return cls(((item,),))
        raise TypeError(f"{item!r} is no workflow: make one with pipeline.over(table)")

    def __and__(self, other: Union[Workflow, Chain]) -> Chain:
        """The workflows of this one-stage chain and *other* side by side."""
        right = Chain.of(other)
        if len(self.stages) != 1 or len(right.stages) != 1 or self.final or right.final:
            raise TypeError("& joins workflows of one stage; bracket the chains: (a & b) >> c")
        return Chain((self.stages[0] + right.stages[0],))

    def __rshift__(self, other: Union[Workflow, Chain, Callable[..., Any]]) -> Chain:
        """*other* (a stage, or the final function) after this chain."""
        if self.final is not None:
            raise TypeError(f"nothing can follow the final function {self.final.function}")
        if callable(other):
            return Chain(self.stages, contract(other))
        right = Chain.of(other)
        return Chain(self.stages + right.stages, right.final)
