# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Per-case / per-variant workers behind the generated sweep workflows.

The packaged Snakemake rules (:mod:`neofoam.tooling.workflow.rules`) shell out to::

    python -m neofoam.tooling.workflow.sweep_runner mesh-setup ...   # stage meshes/<variant>
    python -m neofoam.tooling.workflow.sweep_runner tool ...         # run ONE mesh tool there
    python -m neofoam.tooling.workflow.sweep_runner setup ...        # clone base + apply configs

Case construction here is expressed with :mod:`neofoam.tooling.casebuild`: each
worker is a :class:`~neofoam.tooling.casebuild.Pipeline` (a start that clones/stages
the base, then ordered steps that apply the swept configs / copy a shared mesh),
materialized with ``.build_at``. ``setup`` clones the wizard-saved base case and
re-writes the swept config files from the case's materialized JSON payloads (each
validated — and thereby coerced — by its config class, or with ``--merge`` laid over
the clone's config first; co-owners of a target file are reloaded from the clone
first so re-writing one config never drops keys another config owns), then runs the
base pipeline's case-level tools (``setFields`` …) on the copied mesh and records them
in ``system/preprocess.done.yaml``.
``mesh-setup``/``tool`` implement the shared keyed mesh: a mesh variant is a
mini-case under ``meshes/<variant>/`` staged from the base, meshed once by
per-tool rules (each writes a single-tool ``system/preprocess.yaml`` slice as
provenance, then runs the tool through the shared casebuild tool engine —
:func:`neofoam.tooling.casebuild.run_tool`), then copied into every case that
selects it.

Unlike :mod:`neofoam.tooling.workflow.paramspace` this module runs inside a full
neofoam environment (it needs pybFoam for the OpenFOAM dictionary IO).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pybFoam as pyf
import yaml

from neofoam.core.entry_points import load_plugins
from neofoam.framework.initialization import execute_initialization, lazy
from neofoam.framework.solver.configurations import _snake_case, configurations
from neofoam.framework.solver.registry import resolve_solver
from neofoam.framework.tools import PreprocessConfig, resolve_tools, tool_graph_steps
from neofoam.io import BaseConfig, merged_config, write_configs
from neofoam.tooling.casebuild import CaseDir, Pipeline, Step
from neofoam.tooling.casebuild.meshing import run_tool
from neofoam.tooling.workflow.paramspace import write_if_changed
from neofoam.tools.registry import available_tools

__all__ = [
    "MeshSource",
    "SweepBase",
    "apply_configs",
    "clone_case",
    "config_classes_by_name",
    "main",
    "run_tool_command",
    "setup_case",
    "setup_mesh_case",
]

#: Case content that must not leak from the base into a fresh clone.
_CLONE_IGNORES = ("postProcessing", "processor*", "log.*", "*.foam")

#: What a mesh mini-case needs from the base: Time wants controlDict, building
#: an fvMesh wants fvSchemes/fvSolution, the tools read their dicts, snappy
#: reads the STLs. ``preprocess.yaml`` is deliberately NOT staged — each
#: per-tool rule writes its own single-tool slice.
_MESH_STAGE_FILES = (
    "system/controlDict",
    "system/fvSchemes",
    "system/fvSolution",
    "system/blockMeshDict",
    "system/snappyHexMeshDict",
)
_MESH_STAGE_TREES = ("constant/triSurface",)

#: Where ``setup`` records the case-level tools it ran — not ``preprocess.yaml``,
#: which the solver would re-run without the mesh tools they depend on.
_DONE_PREPROCESS = Path("system") / "preprocess.done.yaml"


@dataclass(frozen=True)
class MeshSource:
    """A meshed variant dir (``meshes/<variant>``) and the mesh tools that built it.

    ``setup`` copies ``path``'s ``constant/polyMesh`` into the case and runs every
    other entry of the base pipeline there; ``tools`` names the entries the mesh
    rules already ran (the sweep's mesh chain, ``MESH_TOOL_INPUT`` in the Snakefile).

    Example::

        setup_case(base, case, config, mesh=MeshSource(mesh_dir, ("blockMesh",)))
    """

    path: Path
    tools: tuple[str, ...]


@dataclass(frozen=True)
class SweepBase:
    """The base case a sweep clones, its solver, and how the payloads are applied to it.

    Use it for :func:`setup_case` and :func:`setup_mesh_case`, which every case and mesh
    variant of one sweep calls with the same value. ``solver_name`` is a registered
    solver (it resolves the config classes), ``path`` the wizard-saved base case, and
    ``merge`` lays each payload over the clone's config instead of replacing it (see
    :func:`apply_configs`). Immutable.

    Example::

        base = SweepBase("incompressibleFluid", Path("base"), merge=True)
        setup_mesh_case(base, Path("meshes/n8"), Path("configs/mesh/n8.json"))
    """

    solver_name: str
    path: Path
    merge: bool = False


def config_classes_by_name(solver: Any) -> dict[str, type[BaseConfig]]:
    """The solver's config classes keyed by their snake-case name.

    The snake name (``transport_properties_config``) is the sweep-dimension
    key used in ``params.yaml`` / ``configs/{case}/setup.json``.
    """
    return {_snake_case(cls.__name__): cls for cls in configurations(solver).classes}


def _is_time_dir(name: str) -> bool:
    return name.replace(".", "", 1).isdigit()


def clone_case(base: Path, dest: Path) -> None:
    """Copy the base case to ``dest``, dropping run artifacts and results.

    Removes an existing ``dest`` first (a re-run of ``setup`` starts clean).
    ``copytree`` preserves permissions, so the scaffolded ``Allrun``/``Allclean``
    stay executable. Time directories other than ``0`` (previous results) are
    dropped.
    """
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(base, dest, ignore=shutil.ignore_patterns(*_CLONE_IGNORES))
    for child in dest.iterdir():
        if child.is_dir() and _is_time_dir(child.name) and float(child.name) > 0:
            shutil.rmtree(child)


def apply_configs(
    solver: Any,
    case_dir: Path,
    payloads: Mapping[str, Mapping[str, Any]],
    *,
    merge: bool = False,
) -> list[str]:
    """Validate and write the swept config payloads into ``case_dir``.

    By default a payload *replaces* its config (keys it omits get their defaults);
    with ``merge`` it is laid over the config the case already holds
    (:func:`~neofoam.io.merged_config`), so a partial payload — only ``executor``,
    only the blocks' cell counts — changes just the keys it names.

    Co-owners of a swept target file (e.g. ``BoussinesqConfig`` sharing
    ``constant/transportProperties`` with ``TransportPropertiesConfig``) are
    reloaded from the case and written together with the swept configs. The
    writer edits only the entries a config changed against the file, so a
    reloaded co-owner adds no edit and keeps its entries as they are.

    Returns:
        The relative paths of the files written.

    Raises:
        ValueError: On a payload naming an unknown config or failing validation.
    """
    classes = config_classes_by_name(solver)

    swept: list[BaseConfig] = []
    target_files: set[str] = set()
    for name, payload in payloads.items():
        cls = classes.get(name)
        if cls is None:
            msg = f"unknown config '{name}' (known: {sorted(classes)})"
            raise ValueError(msg)
        if cls.io_config is None:
            msg = f"config '{name}' has no file binding — it cannot be swept"
            raise ValueError(msg)
        try:
            swept.append(
                merged_config(cls, case_dir, payload)
                if merge
                else cls.model_validate(dict(payload))
            )
        except Exception as e:
            msg = f"payload for '{name}' failed validation against {cls.__name__}: {e}"
            raise ValueError(msg) from e
        target_files.add(cls.io_config.file)

    co_owners: list[BaseConfig] = []
    for other_name, cls in classes.items():
        io = cls.io_config
        if other_name in payloads or io is None or io.file not in target_files:
            continue
        if not (case_dir / io.file).exists():
            continue
        try:
            co_owners.append(cls.load(case_dir=case_dir))
        except Exception:
            # File present but not (or no longer) carrying this config's slice —
            # same tolerant read as load_case.
            continue

    report = write_configs([*co_owners, *swept], case_dir)
    return sorted(report)


def _load_payloads(config_json: Path) -> dict[str, Any]:
    payloads = json.loads(Path(config_json).read_text())
    if not isinstance(payloads, dict):
        msg = f"config file {config_json}: expected a mapping of config payloads"
        raise ValueError(msg)
    return payloads


def _write_stamp(stamp: Path | None, payload: Mapping[str, Any]) -> None:
    if stamp is None:
        return
    stamp.parent.mkdir(parents=True, exist_ok=True)
    stamp.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n")


def _clone_start(base: Path) -> Callable[[Path], None]:
    """A casebuild start that clones ``base`` (drops artifacts/results) into the dest."""

    def start(dest: Path) -> None:
        clone_case(base, dest)

    return start


def _apply_step(
    solver: Any, payloads: Mapping[str, Mapping[str, Any]], written: list[str], merge: bool
) -> Step:
    """A casebuild step that applies the swept payloads, collecting the written paths."""

    def step(case: CaseDir) -> None:
        written.extend(apply_configs(solver, case.path, payloads, merge=merge))

    return step


def _copy_mesh_step(mesh_src: Path) -> Step:
    """A casebuild step that grafts a meshed variant's ``constant/polyMesh`` into the case.

    Removes ``system/preprocess.yaml`` after copying so nothing — not even a manual
    ``./Allrun`` — re-meshes the case with the un-swept dicts.
    """

    def step(case: CaseDir) -> None:
        poly_src = Path(mesh_src) / "constant" / "polyMesh"
        if not poly_src.is_dir():
            msg = f"mesh source {poly_src} does not exist — run the mesh rules first"
            raise FileNotFoundError(msg)
        poly_dst = case.path / "constant" / "polyMesh"
        if poly_dst.exists():
            shutil.rmtree(poly_dst)
        shutil.copytree(poly_src, poly_dst)
        (case.path / "system" / "preprocess.yaml").unlink(missing_ok=True)

    return step


def _case_tool_entries(base: Path, mesh_tools: Sequence[str]) -> list[dict[str, Any]]:
    """The base pipeline's entries no mesh rule runs, their mesh-tool dependencies dropped."""
    if not PreprocessConfig.get_default_path(base).is_file():
        return []
    entries: list[dict[str, Any]] = []
    for entry in PreprocessConfig.load(case_dir=base).tools:
        if entry.get("tool") in mesh_tools:
            continue
        case_entry = {k: v for k, v in entry.items() if k != "depends_on"}
        depends_on = [d for d in entry.get("depends_on", []) if d not in mesh_tools]
        if depends_on:
            case_entry["depends_on"] = depends_on
        entries.append(case_entry)
    return entries


def _run_case_tools(case_dir: Path, entries: Sequence[Mapping[str, Any]]) -> None:
    """Run the case-level preprocess tools (``setFields`` …) on the mesh in ``case_dir``."""
    # The setup worker's last step: the mesh rules built and copied the mesh, so the
    # remaining entries of the base pipeline run here, once per case, with the case's
    # swept configs in place. ``entries`` run as one pipeline from inside the case (the
    # tools read their files relative to it) whose head tools read the mesh from disk,
    # then are recorded in _DONE_PREPROCESS. The entries must form one chain (a single
    # sink).
    case_dir = Path(case_dir).resolve()
    config = PreprocessConfig(tools=[dict(e) for e in entries])
    runtimes = resolve_tools(available_tools(), config)

    def foam_time(_ctx: dict[str, Any]) -> Any:
        return pyf.Time(str(case_dir.parent), case_dir.name)

    def disk_mesh(ctx: dict[str, Any]) -> Any:
        return pyf.fvMesh(ctx["_foam_time"])

    steps = [lazy("_foam_time", foam_time), *tool_graph_steps(runtimes, mesh_source=disk_mesh)]
    previous = Path.cwd()
    os.chdir(case_dir)
    try:
        execute_initialization(steps)
    finally:
        os.chdir(previous)
    done_text = yaml.safe_dump({"tools": config.tools}, sort_keys=True)
    write_if_changed(case_dir / _DONE_PREPROCESS, done_text)


def _case_tools_step(base: Path, mesh_tools: Sequence[str]) -> Step:
    """A casebuild step that runs the base pipeline's case-level tools in the case."""

    def step(case: CaseDir) -> None:
        entries = _case_tool_entries(base, mesh_tools)
        if entries:
            _run_case_tools(case.path, entries)

    return step


def setup_case(
    base: SweepBase,
    case_dir: Path,
    config_json: Path,
    stamp: Path | None = None,
    mesh: MeshSource | None = None,
) -> list[str]:
    """Clone ``base`` into ``case_dir``, apply the materialized payloads, run the case tools.

    Args:
        base: The base case, its solver and whether payloads merge.
        case_dir: The per-case clone to (re)create.
        config_json: The case's ``configs/{case}/setup.json``.
        stamp: Optional stamp file written last (the Snakemake rule output);
            holds the applied payloads with a fresh mtime.
        mesh: A meshed variant whose ``constant/polyMesh`` is copied into the
            clone. The base pipeline's entries not in ``mesh.tools`` (``setFields`` …)
            then run on it (``_run_case_tools``) and are recorded in
            ``system/preprocess.done.yaml``. The clone's ``system/preprocess.yaml``
            is removed, so nothing — not the solver, not even a manual ``./Allrun``
            — re-meshes the case with un-swept dicts or re-runs those tools.

    Returns:
        The relative paths of the config files written into the clone.
    """
    solver = resolve_solver(base.solver_name)
    payloads = _load_payloads(config_json)

    written: list[str] = []
    pipeline = Pipeline(_clone_start(base.path)) | _apply_step(
        solver, payloads, written, base.merge
    )
    if mesh is not None:
        pipeline = (
            pipeline | _copy_mesh_step(mesh.path) | _case_tools_step(Path(base.path), mesh.tools)
        )
    pipeline.build_at(case_dir)

    _write_stamp(stamp, payloads)
    return written


def _mesh_stage_start(base: Path) -> Callable[[Path], None]:
    """A casebuild start that stages a mesh variant's inputs from ``base`` into the dest.

    Copies the mesh-relevant inputs (``_MESH_STAGE_FILES``/``_MESH_STAGE_TREES``) and
    wipes any stale ``constant/polyMesh`` (a re-stage means the variant changed: the
    mesh must be rebuilt from scratch). Raises if the base has no ``controlDict`` — a
    mesh mini-case cannot construct an OpenFOAM ``Time`` without one.
    """

    def start(mesh_dir: Path) -> None:
        if not (base / "system" / "controlDict").is_file():
            msg = (
                f"base case {base} has no system/controlDict — a mesh mini-case "
                f"cannot construct an OpenFOAM Time without one (save the case first)"
            )
            raise FileNotFoundError(msg)

        for rel in _MESH_STAGE_FILES:
            src = base / rel
            if not src.is_file():
                continue
            dst = mesh_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        for rel in _MESH_STAGE_TREES:
            src = base / rel
            if not src.is_dir():
                continue
            dst = mesh_dir / rel
            if dst.exists():
                shutil.rmtree(dst)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst)

        stale = mesh_dir / "constant" / "polyMesh"
        if stale.exists():
            shutil.rmtree(stale)

    return start


def setup_mesh_case(
    base: SweepBase,
    mesh_dir: Path,
    config_json: Path,
    stamp: Path | None = None,
) -> list[str]:
    """Stage one mesh variant's mini-case under ``mesh_dir`` (``meshes/<variant>``).

    Copies the mesh-relevant inputs from the base case (dicts, STLs — see
    ``_MESH_STAGE_FILES``/``_MESH_STAGE_TREES``), wipes any stale
    ``constant/polyMesh`` (a re-stage means the variant changed: the mesh must
    be rebuilt from scratch), and applies the variant's config payloads
    (config-name-keyed, e.g. ``{"block_mesh_dict_config": {...}}``; ``{}`` for
    the implicit ``base`` variant) — laid over the staged dicts with ``base.merge``
    (see :func:`apply_configs`).

    Returns:
        The relative paths of the config files written (empty for ``{}``).
    """
    payloads = _load_payloads(config_json)

    written: list[str] = []
    pipeline = Pipeline(_mesh_stage_start(base.path))
    if payloads:
        solver = resolve_solver(base.solver_name)
        pipeline = pipeline | _apply_step(solver, payloads, written, base.merge)
    pipeline.build_at(mesh_dir)

    _write_stamp(stamp, payloads)
    return written


def run_tool_command(
    tool_name: str,
    base: Path,
    case_dir: Path,
    stamp: Path | None = None,
) -> None:
    """Run ONE preprocess tool in ``case_dir`` via the shared casebuild tool engine.

    The ``tool`` subcommand's worker. The tool's options come from the base case's
    ``system/preprocess.yaml`` entry (minus ``depends_on`` — chaining is Snakemake's
    job here); that entry is written back to ``case_dir/system/preprocess.yaml`` as a
    single-tool slice (provenance) and the tool is then driven in-process against
    ``case_dir`` via :func:`neofoam.tooling.casebuild.meshing.run_tool` — the same engine the
    casebuild meshing steps use (a two-arg Foam ``Time``, absolute ``dict_file``, no
    ``chdir``). Any tool other than ``blockMesh`` runs against the
    ``constant/polyMesh`` already on disk, seeded as ``_prev_mesh``.
    """
    base = Path(base).resolve()
    case_dir = Path(case_dir).resolve()
    stamp = Path(stamp).resolve() if stamp is not None else None

    cfg = PreprocessConfig.load(case_dir=base)
    entry = next((dict(e) for e in cfg.tools if e.get("tool") == tool_name), None)
    if entry is None:
        available = sorted(str(e.get("tool")) for e in cfg.tools)
        msg = (
            f"tool '{tool_name}' is not in the base case's preprocess pipeline "
            f"({base / 'system' / 'preprocess.yaml'}; available: {available})"
        )
        raise ValueError(msg)
    entry.pop("depends_on", None)

    slice_text = yaml.safe_dump({"tools": [entry]}, sort_keys=True)
    write_if_changed(case_dir / "system" / "preprocess.yaml", slice_text)

    tool = {t.name: t for t in available_tools()}[tool_name]
    options = {k: v for k, v in entry.items() if k != "tool"}
    # A standalone tool run resumes from the mesh already on disk (blockMesh is the
    # only from-scratch producer); seed _prev_mesh for every other tool.
    run_tool(
        CaseDir(case_dir),
        tool,
        options=options,
        needs_prev_mesh=tool_name != "blockMesh",
    )

    _write_stamp(stamp, {"tool": tool_name, "options": entry})


_MERGE_HELP = "lay each payload over the case's config instead of replacing it"


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point used by generated Snakefiles."""
    parser = argparse.ArgumentParser(
        prog="python -m neofoam.tooling.workflow.sweep_runner",
        description="Per-case / per-mesh-variant workers for NeoFOAM sweep workflows.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    setup = sub.add_parser("setup", help="clone the base case and apply the case's configs")
    setup.add_argument("--solver", required=True, help="registered solver name")
    setup.add_argument("--base", required=True, type=Path, help="the saved base case")
    setup.add_argument("--case", required=True, type=Path, help="the per-case clone to create")
    setup.add_argument("--config", required=True, type=Path, help="configs/<case>/setup.json")
    setup.add_argument("--stamp", type=Path, default=None, help="stamp file to write on success")
    setup.add_argument("--merge", action="store_true", help=_MERGE_HELP)
    setup.add_argument(
        "--mesh-src",
        type=Path,
        default=None,
        help="meshed variant dir whose constant/polyMesh is copied into the clone",
    )
    setup.add_argument(
        "--mesh-tool",
        action="append",
        default=[],
        dest="mesh_tools",
        help="a preprocess tool the mesh rules ran for --mesh-src (repeatable)",
    )

    mesh_setup = sub.add_parser(
        "mesh-setup", help="stage one mesh variant's mini-case under meshes/<variant>"
    )
    mesh_setup.add_argument("--solver", required=True, help="registered solver name")
    mesh_setup.add_argument("--base", required=True, type=Path, help="the saved base case")
    mesh_setup.add_argument(
        "--case", required=True, type=Path, help="the meshes/<variant> dir to stage"
    )
    mesh_setup.add_argument(
        "--config", required=True, type=Path, help="configs/mesh/<variant>.json"
    )
    mesh_setup.add_argument(
        "--stamp", type=Path, default=None, help="stamp file to write on success"
    )
    mesh_setup.add_argument("--merge", action="store_true", help=_MERGE_HELP)

    tool = sub.add_parser("tool", help="run ONE preprocess tool in a staged mesh variant dir")
    tool.add_argument("--tool", required=True, help="tool name (e.g. blockMesh)")
    tool.add_argument(
        "--base",
        required=True,
        type=Path,
        help="the base case whose preprocess.yaml holds the tool's options",
    )
    tool.add_argument("--case", required=True, type=Path, help="the meshes/<variant> dir to run in")
    tool.add_argument("--stamp", type=Path, default=None, help="stamp file to write on success")

    args = parser.parse_args(argv)
    if args.command == "setup":
        written = setup_case(
            SweepBase(args.solver, args.base, args.merge),
            args.case,
            args.config,
            args.stamp,
            None if args.mesh_src is None else MeshSource(args.mesh_src, tuple(args.mesh_tools)),
        )
    elif args.command == "mesh-setup":
        written = setup_mesh_case(
            SweepBase(args.solver, args.base, args.merge), args.case, args.config, args.stamp
        )
    else:
        run_tool_command(args.tool, args.base, args.case, args.stamp)
        written = []
    for path in written:
        print(f"wrote {args.case / path}")  # noqa: T201
    return 0


if __name__ == "__main__":
    load_plugins()
    raise SystemExit(main())
