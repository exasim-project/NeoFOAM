# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Injectable meshing strategies as pipeline steps: ``block_mesh``, ``snappy_hex_mesh``.

There is deliberately no default meshing verb — a case's mesh is chosen by injecting
one of these steps. Each reuses the shared ``neofoam.tools`` mesh tools
(``blockMeshTool`` / ``snappyHexMeshTool`` + their pydantic step configs) rather than
re-wrapping ``pybFoam.meshing``: :func:`run_tool` drives a tool's ``InitStep`` objects
directly against a :class:`CaseDir`, seeding the ``ctx`` the tool expects
(``_foam_time``, and ``_prev_mesh`` for mesh-consuming tools). A tool's ``dict_file``
option is absolutized against the case so the Foam ``Time`` can use the two-arg
(root, case) form — no ``chdir`` and no ``argList`` lifetime hazard.

:func:`run_tool` is the single in-process tool engine: these steps and the sweep
runner (:mod:`neofoam.tooling.workflow.sweep_runner`) both drive mesh tools through it.

``block_mesh`` reads the case's ``blockMeshDict``, or first writes the one a :func:`box`
value synthesizes from ``n``/``dims`` (the OpenFOAM ``blocks``/``boundary`` grammar can't
be built through the typed ``dictionary`` API, so it is emitted as text); ``box`` is a
value, not a step. ``snappy_hex_mesh`` refines the mesh
a prior ``block_mesh`` left on disk (reconstructed via ``pyf.fvMesh``).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Optional, get_args

import pybFoam as pyf
from pydantic import BaseModel, field_validator

from neofoam.framework.tools.spec import ToolSpec
from neofoam.tooling.casebuild.pipeline import CaseDir, Step
from neofoam.tools.block_mesh import blockMeshTool
from neofoam.tools.snappy_hex_mesh import snappyHexMeshTool


def seed_tool_ctx(case: CaseDir, *, needs_prev_mesh: bool) -> dict[str, Any]:
    """Build the init ``ctx`` a tool's ``@build`` reads for an in-process run.

    The single place the Foam objects are constructed for a one-shot tool run: a
    two-arg (root, case) ``pyf.Time`` seeded as ``_foam_time`` (so no ``chdir`` and no
    ``argList`` lifetime hazard), plus — when *needs_prev_mesh* — ``_prev_mesh``
    reconstructed via ``pyf.fvMesh`` from the on-disk mesh a prior ``block_mesh`` left,
    the input a refiner (snappy) or validator (checkMesh) reads.

    This is deliberately NOT shared with :func:`neofoam.framework.tools.graph.tool_graph_steps`:
    that engine is a DAG *chainer* that receives ``_foam_time`` from the solver Context
    and threads ``_prev_mesh`` between ``InitStep`` outputs — it never constructs a
    ``Time``/``fvMesh`` itself, so there is nothing to fold together.
    """
    time = pyf.Time(str(case.path.parent), case.path.name)
    ctx: dict[str, Any] = {"_foam_time": time}
    if needs_prev_mesh:
        ctx["_prev_mesh"] = pyf.fvMesh(time)
    return ctx


def run_tool(
    case: CaseDir,
    tool: ToolSpec,
    *,
    options: Optional[Mapping[str, Any]] = None,
    needs_prev_mesh: Optional[bool] = None,
) -> None:
    """Run one preprocessing *tool* in-process against *case*.

    Drives the tool's ``InitStep`` objects with a ``ctx`` seeded by
    :func:`seed_tool_ctx`. Any ``dict_file`` in *options* (or the tool's default) is
    absolutized against the case, so a relative dict path resolves without changing the
    working directory.

    *needs_prev_mesh* seeds ``ctx['_prev_mesh']`` from the on-disk mesh a prior
    ``block_mesh`` left — the input a refiner (snappy) or validator (checkMesh) reads.
    When ``None`` it defaults to the tool's ``consumes_mesh`` flag; a caller running a
    single tool against an existing mesh (the sweep runner) passes it explicitly.
    """
    opts: dict[str, Any] = dict(options or {})
    config_type = tool.step_config_type
    if config_type is not None and "dict_file" in config_type.model_fields:
        rel = opts.get("dict_file", config_type.model_fields["dict_file"].default)
        if not Path(rel).is_absolute():
            opts["dict_file"] = str(case.path / rel)
    if needs_prev_mesh is None:
        needs_prev_mesh = tool.consumes_mesh

    ctx = seed_tool_ctx(case, needs_prev_mesh=needs_prev_mesh)
    runtime = tool.instantiate({"tool": tool.name, **opts})
    for step in runtime.run_build():
        step.initializer(ctx)


def block_mesh(
    mesh: Optional[BoxMesh] = None,
    *,
    dict_file: str = "system/blockMeshDict",
    verbose: bool = False,
) -> Step:
    """Generate the base mesh with ``blockMeshTool``.

    Without *mesh*, from the ``blockMeshDict`` the case holds; with *mesh* (e.g. :func:`box`),
    write its ``blockMeshDict`` first, replacing the case's.
    """

    def step(case: CaseDir) -> None:
        if mesh is not None:
            target = case.path / dict_file
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(mesh.render())
        run_tool(case, blockMeshTool, options={"dict_file": dict_file, "verbose": verbose})

    return step


def snappy_hex_mesh(
    *,
    dict_file: str = "system/snappyHexMeshDict",
    overwrite: bool = True,
    verbose: bool = False,
) -> Step:
    """Refine the prior ``block_mesh`` output from ``snappyHexMeshDict``
    (via ``snappyHexMeshTool``).

    Runs after a ``block_mesh`` step in the same pipeline; the background mesh it left on
    disk is reconstructed and fed to snappy as ``_prev_mesh``.
    """

    def step(case: CaseDir) -> None:
        run_tool(
            case,
            snappyHexMeshTool,
            options={
                "dict_file": dict_file,
                "overwrite": overwrite,
                "verbose": verbose,
            },
        )

    return step


#: A face of the box, named for the axis it is normal to and the end it sits at.
Side = Literal["xMin", "xMax", "yMin", "yMax", "zMin", "zMax"]

#: The patch types a box can give its patches.
PatchType = Literal["patch", "wall", "empty", "symmetry", "symmetryPlane", "cyclic"]

#: Each side's face of ``hex (0 1 2 3 4 5 6 7)`` over the box's vertices, pointing outwards.
_SIDE_FACES: dict[str, str] = {
    "xMin": "(0 4 7 3)",
    "xMax": "(2 6 5 1)",
    "yMin": "(1 5 4 0)",
    "yMax": "(3 7 6 2)",
    "zMin": "(0 3 2 1)",
    "zMax": "(4 5 6 7)",
}


class Patch(BaseModel):
    """A patch of a :func:`box`: the sides it covers and its type.

    ``Patch("yMin", "yMax", type="wall")`` covers the two y sides with one ``wall`` patch.
    """

    faces: tuple[Side, ...]
    type: PatchType = "patch"

    def __init__(self, *faces: Side, type: PatchType = "patch") -> None:  # noqa: A002
        super().__init__(faces=faces, type=type)


#: The ``patches`` of a :func:`box` with each side its own ``patch``, named for the side.
SIDES: Mapping[str, Patch] = MappingProxyType({side: Patch(side) for side in get_args(Side)})


class BoxMesh(BaseModel):
    """An axis-aligned box ``blockMeshDict``, origin-anchored; pass it to :func:`block_mesh`."""

    n: tuple[int, int, int] = (3, 3, 1)
    dims: tuple[float, float, float] = (0.1, 0.1, 0.1)
    patches: Optional[dict[str, Patch]] = None

    @field_validator("patches")
    @classmethod
    def _every_side_once(cls, patches: Optional[dict[str, Patch]]) -> Optional[dict[str, Patch]]:
        if patches is None:
            return None
        used = [face for patch in patches.values() for face in patch.faces]
        twice = sorted({face for face in used if used.count(face) > 1})
        if twice:
            raise ValueError(f"box(): side(s) {', '.join(twice)} are in more than one patch")
        missing = [side for side in get_args(Side) if side not in used]
        if missing:
            raise ValueError(f"box(): side(s) {', '.join(missing)} are in no patch")
        return patches

    def _boundary(self) -> str:
        """The ``boundary`` entries, one line per patch in the order given."""
        patches = self.patches
        if patches is None:
            front_and_back: PatchType = "empty" if self.n[2] == 1 else "wall"
            patches = {
                "walls": Patch("xMin", "xMax", "yMin", "yMax", type="wall"),
                "frontAndBack": Patch("zMin", "zMax", type=front_and_back),
            }
        lines = []
        for name, patch in patches.items():
            faces = "".join(_SIDE_FACES[face] for face in patch.faces)
            lines.append(f"    {name} {{ type {patch.type}; faces ({faces}); }}")
        return "\n".join(lines)

    def render(self) -> str:
        """The ``blockMeshDict`` text (front/back ``empty`` when 2D, unless *patches* say)."""
        lx, ly, lz = self.dims
        nx, ny, nz = self.n
        return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

convertToMeters 1;

vertices
(
    (0 0 0) ({lx} 0 0) ({lx} {ly} 0) (0 {ly} 0)
    (0 0 {lz}) ({lx} 0 {lz}) ({lx} {ly} {lz}) (0 {ly} {lz})
);

blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );

edges ();

boundary
(
{self._boundary()}
);

mergePatchPairs ();
"""


def box(
    *,
    n: tuple[int, int, int] = (3, 3, 1),
    dims: tuple[float, float, float] = (0.1, 0.1, 0.1),
    patches: Optional[Mapping[str, Patch]] = None,
) -> BoxMesh:
    """A box of *n* cells over *dims*, for ``block_mesh(box(...))``.

    Lets a test vary resolution by argument instead of committing dict variants. The case
    must still carry ``controlDict``/``fvSchemes``/``fvSolution`` (OpenFOAM mesh
    prerequisites). Without *patches* the box has ``walls`` and ``frontAndBack`` (``empty``
    when ``n[2] == 1``); with them, each named :class:`Patch` in the order given, every side
    in exactly one (:data:`SIDES` gives each side its own)::

        box(n=(20, 4, 1), dims=(1.0, 0.2, 0.1), patches={
            "inlet": Patch("xMin"), "outlet": Patch("xMax"),
            "walls": Patch("yMin", "yMax", type="wall"),
            "frontAndBack": Patch("zMin", "zMax", type="empty"),
        })
    """
    return BoxMesh(n=n, dims=dims, patches=None if patches is None else dict(patches))
