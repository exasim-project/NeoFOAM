# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Pipe-composed OpenFOAM case construction.

Describe a case as a start state (:func:`empty` / :func:`from_template`) composed with
ordered steps — a meshing strategy (:func:`block_mesh`, optionally of a :func:`box`,
:func:`snappy_hex_mesh`), :func:`field`, :func:`patch`, :func:`write`, :func:`copy`,
:func:`configs` — via ``|``, then materialize it with ``.build_at(dest)``::

    case = (
        from_template(src) | block_mesh(box(n=(10, 1, 1), dims=(1, 0.1, 0.1)))
        | patch("system/controlDict", endTime=0.1)
    ).build_at(tmp)

A :class:`Pipeline` is a value — nothing touches disk until ``.build_at()`` — so it can be
materialized repeatedly, and ``base | step`` forks a materialized :class:`CaseDir`.
``template | modifications`` appends the steps of a pipeline started from :func:`empty`,
so a set of modifications can be reused across templates.

Interface (``__all__`` — grouped by role):

* **Compose & materialize** (the narrow core): :class:`Pipeline`, :class:`CaseDir`,
  :data:`Step`, :func:`empty`, :func:`from_template`. ``|`` composes,
  ``.build_at(dest)`` materializes — one meaning each; everything else is a step or a
  value passed to one.
* **Steps** (each returns a :data:`Step`, injected with ``|``): :func:`patch` edits
  entries of an existing file, :func:`write` writes a whole file, :func:`copy` brings a
  committed file or directory, :func:`configs`, :func:`block_mesh`,
  :func:`snappy_hex_mesh`, :func:`run`, which runs a command in the case,
  :func:`set_fields`, which runs OpenFOAM's ``setFields``, and :func:`field`, which
  defines or updates a field of the case (after the meshing step when a value or
  :data:`ALL_PATCHES` reads the mesh).
* **Values** passed to a step: :func:`box` returns a :class:`BoxMesh`, a box
  ``blockMeshDict`` that ``block_mesh(box(...))`` writes before meshing
  (``write("system/blockMeshDict", box(...))`` writes it alone), its patches named by
  :class:`Patch` over the sides :data:`Side` names (or :data:`SIDES`, one per side);
  ``block_mesh()`` meshes the case's own.
  :func:`set_regions` returns a per-cell value for ``field(internal=...)`` from setFields
  selectors, :class:`Dim` the field's ``dimensions``, :data:`ALL_PATCHES` the ``bc`` key
  for every patch of the mesh, and :data:`VOLUME` / :data:`SURFACE` the field's ``kind``.
* **Workflows** (``Pipeline.over(table)``: one run per table row, chained with ``&``
  and ``>>``; run or exported by :mod:`neofoam.tooling.study`): :func:`param` for a
  value the table gives, :func:`take` to copy a path from an upstream run.
* **Read back**: :func:`open_fields` opens one time folder of a case and reads its
  fields by name on one ``Time`` and mesh, in this process; :meth:`CaseDir.read_field`
  is the one-field shortcut on the case you hold.

Internals, off the interface but importable from their modules: the ``run_tool``
``ToolSpec`` driver behind the meshing steps (``casebuild.meshing``), and the ``read_field`` free
function and ``Fields`` class behind ``open_fields`` (``casebuild.reader``).
"""

from neofoam.tooling.casebuild.fields import (
    ALL_PATCHES,
    SURFACE,
    VOLUME,
    Dim,
    field,
    set_regions,
)
from neofoam.tooling.casebuild.meshing import (
    SIDES,
    BoxMesh,
    Patch,
    Side,
    block_mesh,
    box,
    snappy_hex_mesh,
)
from neofoam.tooling.casebuild.pipeline import (
    CaseDir,
    Pipeline,
    Step,
    empty,
    from_template,
)
from neofoam.tooling.casebuild.reader import open_fields
from neofoam.tooling.casebuild.steps import (
    configs,
    copy,
    param,
    patch,
    run,
    set_fields,
    take,
    write,
)

__all__ = [
    "CaseDir",
    "Pipeline",
    "Step",
    "empty",
    "from_template",
    "configs",
    "copy",
    "patch",
    "write",
    "set_fields",
    "run",
    "param",
    "take",
    "block_mesh",
    "snappy_hex_mesh",
    "box",
    "BoxMesh",
    "Patch",
    "Side",
    "SIDES",
    "field",
    "set_regions",
    "Dim",
    "ALL_PATCHES",
    "VOLUME",
    "SURFACE",
    "open_fields",
]
