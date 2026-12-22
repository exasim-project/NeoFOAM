# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pipe-composed case construction: a start state + ordered steps, materialized.

A case is described as a :class:`Pipeline` — a *start* (``empty()`` or
``from_template()``) composed with ordered *steps* via ``|`` — and nothing touches
disk until :meth:`Pipeline.build_at` runs the start then each step in order. A
:class:`Pipeline` is a plain value: materialize it any number of times to get
independent directories.

``|`` has exactly one meaning (compose a pipeline) and ``.build_at()`` exactly one
(materialize). Piping a step onto an already-materialized :class:`CaseDir` yields a
*new* pipeline whose start copies that case — so ``base | step`` forks, and you pick
the destination with ``.build_at()``:

    base = (from_template(src) | block_mesh()).build_at(tmp / "base")
    variant = (base | patch("system/controlDict", endTime=0.1)).build_at(tmp / "variant")

A reusable set of modifications is a pipeline of steps started from :func:`empty`;
``a | b`` appends ``b``'s steps to ``a``::

    short_run = empty() | patch("system/controlDict", endTime=0.1)
    case = (from_template(src) | short_run).build_at(tmp)
"""

from __future__ import annotations

import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Union

from neofoam.tooling.casebuild.workflow import Workflow

if TYPE_CHECKING:
    import numpy as np

#: Populates a (not-yet-existing) destination directory.
Start = Callable[[Path], None]


@dataclass(frozen=True)
class Recorded:
    """A start or step that also keeps its kind and arguments, so a study can replay it.

    It behaves exactly like the function it wraps; ``Pipeline.over`` needs every part
    of the pipeline recorded. Example::

        step = Recorded("run", {"args": ["blockMesh"]}, lambda case: ...)
    """

    kind: str
    args: Any
    apply: Callable[[Any], None]

    def __call__(self, target: Any) -> None:
        """Apply the wrapped start or step to *target*."""
        self.apply(target)


@dataclass(frozen=True)
class CaseDir:
    """A materialized case directory.

    Compose more steps with ``|``, read fields with :meth:`read_field`, or read
    saved output with :meth:`log`.
    """

    path: Path

    def __or__(self, step: Union["Step", "Pipeline"]) -> "Pipeline":
        """Fork: a new pipeline that copies this case, then applies *step*."""
        return Pipeline(_copy_from(self.path)) | step

    def log(self, action: str | Callable[..., object]) -> str:
        """Read the default saved log for a program name or a Python callable."""
        name = action if isinstance(action, str) else action.__name__
        return (self.path / f"log.{Path(name).name}").read_text(errors="replace")

    def read_field(
        self, name: str, *, time: Union[float, str] = "latest"
    ) -> "np.ndarray[Any, Any]":
        """Read field *name*'s internal field back as a numpy array.

        A one-field :func:`neofoam.tooling.casebuild.open_fields`, read in this
        process; use ``open_fields`` to read several fields of one time. Imported
        lazily so ``pipeline.py`` stays free of numpy/pybFoam at module top — reading
        is a separate concern from building.
        """
        from neofoam.tooling.casebuild.reader import read_field  # noqa: PLC0415  # reader cycle

        return read_field(self, name, time=time)


#: A build step: mutates a materialized case in place.
Step = Callable[[CaseDir], None]


@dataclass(frozen=True)
class Pipeline:
    """A start state plus ordered steps; immutable, materialized by :meth:`build_at`."""

    start: Start
    steps: tuple[Step, ...] = ()

    def __or__(self, step: Union[Step, "Pipeline"]) -> "Pipeline":
        """Return a new pipeline with *step*, or the steps of an ``empty()`` pipeline, appended."""
        if not isinstance(step, Pipeline):
            return Pipeline(self.start, self.steps + (step,))
        if step.start is not _skeleton:
            # Only empty() runs nothing on a case that already exists: a template or a
            # fork composed here would overwrite the steps before it.
            raise ValueError(
                "only a pipeline that starts from empty() composes onto another; "
                "bring a template's files in with copy(src, dest)"
            )
        return Pipeline(self.start, self.steps + step.steps)

    def build_at(self, dest: Union[Path, str]) -> CaseDir:
        """Materialize into *dest*: run the start, then each step in order."""
        dest = Path(dest)
        self.start(dest)
        case = CaseDir(dest)
        for step in self.steps:
            step(case)
        return case

    def over(self, table: Union[Path, str], *, name: str = "") -> Workflow:
        """This pipeline as a study workflow: one run per row of the CSV *table*.

        Use it to sweep a case over a table (see :mod:`neofoam.tooling.study`). The
        table holds ``id`` and one column per ``param`` and ``take`` of the steps. The
        name (of the rule and of the runs' folder) defaults to the table's file stem.
        Only recorded steps (``from_template``, ``configs``, ``patch``, ``take``,
        ``run``) can be part of a workflow. Example::

            hexes = (from_template("mesh/hex") | run("blockMesh")).over("hex.csv")
        """
        parts: tuple[Any, ...] = (self.start, *self.steps)
        unrecorded = [part for part in parts if not isinstance(part, Recorded)]
        if unrecorded:
            raise TypeError(
                f"{unrecorded[0]!r} cannot be part of a workflow: it records no arguments"
            )
        return Workflow(
            name or Path(table).stem, str(table), tuple((p.kind, p.args) for p in parts)
        )


def _copy_from(src: Path) -> Start:
    def start(dest: Path) -> None:
        shutil.copytree(src, dest, dirs_exist_ok=True)

    return start


def _skeleton(dest: Path) -> None:
    """Create the bare ``system/``, ``constant/`` and ``0/`` directories."""
    for sub in ("system", "constant", "0"):
        (dest / sub).mkdir(parents=True, exist_ok=True)


def empty() -> Pipeline:
    """Start from a bare skeleton — ``system/``, ``constant/``, ``0/`` and nothing else."""
    return Pipeline(_skeleton)


def from_template(src: Union[Path, str]) -> Pipeline:
    """Start by copying the case at *src*, restoring ``0.orig`` → ``0`` if present."""
    source = Path(src)

    def start(dest: Path) -> None:
        shutil.copytree(source, dest, dirs_exist_ok=True)
        orig = dest / "0.orig"
        if orig.is_dir():
            zero = dest / "0"
            if zero.exists():
                shutil.rmtree(zero)
            shutil.copytree(orig, zero)

    return Pipeline(Recorded("from_template", str(src), start))
