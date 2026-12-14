# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Case-free tool logic — plain ``f(solver, ...)`` functions returning DTOs.

These wrap the solver's case-free configuration seams
(:mod:`neofoam.framework.solver.configurations` + :mod:`neofoam.io`) and the
case read/load/save helpers into JSON-serializable Pydantic DTOs (the MCP surface
is agent-free — LLM case-fill is a wizard/library concern, not a tool here). They
take ``solver`` as a plain argument and import **no** ``fastmcp``/``fastapi`` — the
protocol layer in
:mod:`neofoam.mcp.server` wraps each one in a ``@mcp.tool`` decorator. Keeping
the logic here (not in closures) makes it unit-testable without the ``mcp`` extra.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from neofoam.framework.tools.graph import PreprocessConfig, resolve_tools
from neofoam.framework.validation import validate
from neofoam.io import write_configs
from neofoam.io.case_spec import (
    build_case_output_model,
    read_case_text,
)
from neofoam.io.case_spec import (
    load_case as _load_case,
)
from neofoam.io.case_spec import (
    save_case as _save_case,
)
from neofoam.io.schema import (  # re-export: canonical home is neofoam.io.schema
    config_schema as config_schema,
)
from neofoam.io.schema import (
    list_configs as list_configs,
)
from neofoam.io.schema import (
    model_catalog as model_catalog,
)
from neofoam.io.schema import (
    post_catalog as post_catalog,
)
from neofoam.io.schema import (
    tool_catalog as tool_catalog,
)
from neofoam.mcp.dto import (
    CaseSpecDTO,
    CaseSpecSchemaDTO,
    CaseTextDTO,
    GeometryImportDTO,
    ManifestSchemaDTO,
    MeshInputsDTO,
    PatchDTO,
    PostSaveDTO,
    PreprocessSaveDTO,
    SaveResultDTO,
    ValidationReportDTO,
    WorkspaceInfoDTO,
)
from neofoam.mcp.registry import list_solver_names
from neofoam.postprocess import PostProcessConfig
from neofoam.postprocess.config import resolve_table
from neofoam.postprocess.config import spec_file as post_spec_file
from neofoam.preprocess import SetFieldsConfig, resolve_regions
from neofoam.preprocess.config import spec_file as set_fields_spec_file
from neofoam.tooling import CaseAccessError, Workspace
from neofoam.tooling.study import Study
from neofoam.tooling.workflow.geometry import PatchSet
from neofoam.tooling.workflow.geometry import build_mesh_inputs as _build
from neofoam.tools import available_tools

INTROSPECTION_TOOL_NAMES: tuple[str, ...] = (
    "list_solvers",
    "model_catalog",
    "tool_catalog",
    "list_configs",
    "config_schema",
    "case_spec_schema",
    "manifest_schema",
)
WORKSPACE_TOOL_NAMES: tuple[str, ...] = ("workspace_info",)
GEOMETRY_TOOL_NAMES: tuple[str, ...] = (
    "import_geometry",
    "case_patches",
    "build_mesh_inputs",
)
#: Next to the geometry tools: ``build_mesh_inputs`` already writes a preprocess.yaml,
#: and ``save_preprocess`` is how that same pipeline is extended or hand-authored.
PREPROCESS_TOOL_NAMES: tuple[str, ...] = ("save_preprocess",)
VALIDATION_TOOL_NAMES: tuple[str, ...] = ("validate_case",)
SCAFFOLDING_TOOL_NAMES: tuple[str, ...] = ("read_case", "load_case", "save_case")
POSTPROCESS_TOOL_NAMES: tuple[str, ...] = ("post_catalog", "save_post")
STUDY_TOOL_NAMES: tuple[str, ...] = ("study_export",)
ALL_TOOL_NAMES: tuple[str, ...] = (
    INTROSPECTION_TOOL_NAMES
    + WORKSPACE_TOOL_NAMES
    + GEOMETRY_TOOL_NAMES
    + PREPROCESS_TOOL_NAMES
    + VALIDATION_TOOL_NAMES
    + SCAFFOLDING_TOOL_NAMES
    + POSTPROCESS_TOOL_NAMES
    + STUDY_TOOL_NAMES
)

# -- introspection (case-free) ------------------------------------------------


def list_solvers() -> list[str]:
    """Known solver spec names."""
    return list_solver_names()


def case_spec_schema(solver: Any) -> CaseSpecSchemaDTO:
    """JSON Schema of the ``save_case`` envelope (the aggregate ``CaseSpec``).

    Makes the ``case_spec`` argument self-describing: it lists every snake-case
    config key the envelope accepts (all optional — fill only the case's subset),
    so an agent authors ``save_case`` without reading ``agent/case_fill.py``.
    """
    model = build_case_output_model(solver=solver)
    schema = model.model_json_schema()
    return CaseSpecSchemaDTO(
        json_schema=schema,
        config_keys=sorted(model.model_fields),
    )


def manifest_schema() -> ManifestSchemaDTO:
    """JSON Schema of the geometry manifest (``PatchSet``) ``import_geometry`` writes.

    Makes the ``manifest`` argument self-describing — an agent learns the required
    ``geometry_source``/``bbox``/``location_in_mesh``/``length_scale`` keys and the
    per-patch shape without reading ``workflow/geometry.py``.
    """
    schema = PatchSet.model_json_schema()
    required = list(schema.get("required", []))
    return ManifestSchemaDTO(json_schema=schema, required=required)


# -- workspace (path-confinement introspection) -------------------------------


def workspace_info(*, workspace: Workspace | None = None) -> WorkspaceInfoDTO:
    """Report whether path-confinement is on and the active root (F6).

    Without this an agent discovers the "paths must be relative under the root"
    rule only by triggering an opaque escape error. ``workspace is None`` means no
    root is configured (trusted local use — absolute paths allowed).
    """
    if workspace is None:
        return WorkspaceInfoDTO(confined=False, root=None)
    return WorkspaceInfoDTO(confined=True, root=str(workspace.root))


# -- case geometry ------------------------------------------------------------


def import_geometry(
    case_dir: str,
    manifest: dict[str, Any],
    *,
    stl_source_dir: str | None = None,
    workspace: Workspace | None = None,
) -> GeometryImportDTO:
    """Stage geometry into a case: write ``<case>/manifest.json`` (+ STLs), the
    hand-off contract :func:`case_patches` reads back (F1).

    ``manifest`` is a :class:`~neofoam.tooling.workflow.patch_set.PatchSet` dump — call
    :func:`manifest_schema` for the full JSON Schema. Its **required** keys are
    ``geometry_source`` (a provenance string, e.g. the CAD file or tool that produced
    the STLs), ``bbox`` (``{min, max}`` in metres), ``location_in_mesh`` (a point
    inside the fluid, metres) and ``length_scale`` (characteristic mesh length,
    metres); optional ``source_units`` (native CAD units, default ``"mm"``) and
    ``scale_to_meters`` (factor applied on export, default ``1.0``) record the
    coordinate system. ``patches`` is a list of
    ``{name, role, stl, box_faces?, surface_refinement?}``. ``case_dir`` is set from
    the resolved case, so the caller need not repeat it. For each patch the referenced
    STL must exist under ``<case>/<stl>`` — or, when ``stl_source_dir`` is given, its
    basename is copied from there into ``<case>/constant/triSurface/`` first (so a
    geometry producer that only emits STLs elsewhere can be bridged in one call).

    Paths are confined through ``workspace`` when given; a missing STL raises before
    the manifest is written, so a half-staged case is never left behind.
    """
    case = _confine(case_dir, workspace)
    case.mkdir(parents=True, exist_ok=True)
    tri_dir = case / "constant" / "triSurface"

    source = (
        _confine_existing(stl_source_dir, workspace, kind="stl_source_dir")
        if stl_source_dir is not None
        else None
    )

    patch_set = PatchSet.model_validate({**manifest, "case_dir": str(case)})

    for patch in patch_set.patches:
        rel = Path(patch.stl)
        if source is not None:
            tri_dir.mkdir(parents=True, exist_ok=True)
            src = source / rel.name
            if not src.is_file():
                raise ValueError(f"STL for patch {patch.name!r} not found: {src}")
            staged = tri_dir / rel.name
            shutil.copy2(src, staged)
            patch.stl = str(staged.relative_to(case))
        elif not (case / rel).is_file():
            raise ValueError(
                f"STL for patch {patch.name!r} not found under case: {case / rel} "
                "(stage the STLs first, or pass stl_source_dir)"
            )

    written = patch_set.save(case / "manifest.json")
    return GeometryImportDTO(
        manifest=str(written),
        patches=[PatchDTO(name=p.name, role=p.role.value, stl=p.stl) for p in patch_set.patches],
    )


def case_patches(case_dir: str, *, workspace: Workspace | None = None) -> list[PatchDTO]:
    """Boundary patches (name + role) of a staged case, from ``<case>/manifest.json``.

    Lets an agent author boundary conditions without inventing patch names or roles:
    the geometry is a given, extracted upstream and written to the manifest.
    ``case_dir`` is confined through ``workspace`` (when given) and must exist.
    """
    case = _confine_existing(case_dir, workspace)
    manifest = Path(case) / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"no geometry manifest at {manifest} (stage the geometry first)")
    patch_set = PatchSet.load(manifest)
    return [PatchDTO(name=p.name, role=p.role.value, stl=p.stl) for p in patch_set.patches]


def build_mesh_inputs(case_dir: str, *, workspace: Workspace | None = None) -> MeshInputsDTO:
    """Render the mesh dicts for a staged case from its ``<case>/manifest.json``.

    Closes the manifest → mesh gap: reads the :class:`~neofoam.tooling.workflow.patch_set.PatchSet`
    and writes ``system/blockMeshDict`` (background box + the ``box_faces`` boundary
    patches), a ``system/snappyHexMeshDict`` **only when** a patch is a snappy surface,
    and a ``system/preprocess.yaml`` enable-list (blockMesh → [snappyHexMesh] →
    checkMesh) — so ``neofoam preprocess`` can build the mesh with no hand-authored
    dicts. ``case_dir`` is confined through ``workspace`` (when given) and must contain
    a manifest.
    """
    case = _confine_existing(case_dir, workspace)
    manifest = Path(case) / "manifest.json"
    if not manifest.is_file():
        raise ValueError(f"no geometry manifest at {manifest} (stage the geometry first)")
    patch_set = PatchSet.load(manifest)
    block, snappy, pre = _build(patch_set)

    configs = [block, pre] + ([snappy] if snappy is not None else [])
    report = write_configs(configs, case_dir=str(case))
    return MeshInputsDTO(
        written=sorted(report.keys()),
        has_snappy=snappy is not None,
    )


# -- case validation (static pre-flight) --------------------------------------


def validate_case(
    solver: Any, case_dir: str, *, workspace: Workspace | None = None
) -> ValidationReportDTO:
    """Static pre-flight of an authored case — no OpenFOAM run.

    Delegates to :func:`neofoam.framework.validation.validate` (the CheckRegistry of
    isolated checks). Kept here as a thin frontend shim so the MCP tool surface and
    the existing tests keep working; the check logic lives in ``framework.validation``.
    ``case_dir`` is confined through ``workspace`` (when given) and must exist.
    """
    case = _confine_existing(case_dir, workspace)
    return validate(solver, str(case))


# -- case scaffolding ---------------------------------------------------------


def _confine(path: str, workspace: Workspace | None) -> Path:
    """Confine ``path`` via ``workspace`` (a write target — need not exist).

    ``None`` keeps the legacy trusted-absolute behavior (today's direct callers).
    """
    if workspace is not None:
        return workspace.resolve(path)
    return Path(path)


def _confine_existing(path: str, workspace: Workspace | None, *, kind: str = "case_dir") -> Path:
    """Confine ``path`` and require it to be an existing, readable directory.

    ``kind`` labels the path in the rejection message so an escaping/absent
    ``source_dir`` is distinguishable from a bad ``case_dir`` under a workspace too.
    """
    if workspace is not None:
        return workspace.resolve_existing(path, kind=kind)
    resolved = Path(path)
    if not resolved.is_dir():
        raise CaseAccessError(f"{kind} does not exist or is not a directory: {path!r}")
    return resolved


def read_case(solver: Any, case_dir: str, *, workspace: Workspace | None = None) -> CaseTextDTO:
    """Read every config-bound file of a case as raw text.

    ``case_dir`` is confined through ``workspace`` (when given) and must be an
    existing, readable directory.
    """
    case = _confine_existing(case_dir, workspace)
    return CaseTextDTO(files=read_case_text(str(case), solver=solver))


def load_case(solver: Any, case_dir: str, *, workspace: Workspace | None = None) -> CaseSpecDTO:
    """Load each present config from disk into an aggregate CaseSpec dump.

    ``case_dir`` is confined through ``workspace`` (when given) and must be an
    existing, readable directory.
    """
    case = _confine_existing(case_dir, workspace)
    warnings: list[dict[str, str]] = []
    spec = _load_case(str(case), solver=solver, warnings=warnings)
    return CaseSpecDTO(values=spec.model_dump(), warnings=warnings)


def save_case(
    solver: Any,
    case_spec: dict[str, Any],
    target_dir: str,
    *,
    source_dir: str | None = None,
    workspace: Workspace | None = None,
) -> SaveResultDTO:
    """Validate ``case_spec`` against the solver's aggregate model, then write.

    ``source_dir`` is the case ``case_spec`` was loaded from: a file ``target_dir``
    lacks starts as its copy, so its regex entries are kept. Both directories are
    confined through ``workspace`` (when given) before any write, so a malformed
    *or* escaping payload leaves the filesystem untouched.
    """
    target = _confine(target_dir, workspace)
    source = (
        _confine_existing(source_dir, workspace, kind="source_dir")
        if source_dir is not None
        else None
    )
    model = build_case_output_model(solver=solver)
    try:
        validated = model(**case_spec)
    except ValidationError as exc:
        raise ValueError(f"invalid case_spec for solver: {exc}") from exc
    written = _save_case(validated, target, source=source)
    return SaveResultDTO(
        target_dir=str(target),
        written=[str(p) for p in written],
        case_spec=validated.model_dump(),
    )


# -- post-processing ----------------------------------------------------------


def _validated(model: type[BaseModel], payload: dict[str, Any], label: str) -> Any:
    """``payload`` validated against ``model``; a validation error names ``label``."""
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        raise ValueError(f"invalid {label}: {exc}") from exc


def _refuse_shadowed_spec(existing: Path | None, written: str, case: Path) -> None:
    """Refuse to write ``written`` when a spec file the loader prefers is already there.

    The loaders take the first of the YAML/YML/JSON names that exists, so a
    ``.yaml`` written next to a hand-authored ``.json`` would be read instead of it
    and the hand-authored file would silently stop having any effect.
    """
    if existing is None or existing.name == Path(written).name:
        return
    raise ValueError(
        f"{existing.relative_to(case)} already declares this; writing {written} would "
        f"shadow it, since the loader reads the first spec file that exists — "
        f"remove or rename {existing.name} first"
    )


def save_post(
    case_dir: str,
    post_spec: dict[str, Any],
    *,
    workspace: Workspace | None = None,
) -> PostSaveDTO:
    """Validate a post-processing spec and write it as ``<case>/system/postProcess.yaml``.

    ``post_spec`` is a :class:`~neofoam.postprocess.config.PostProcessConfig` dump
    (``{"tables": [{name, source, pipeline, write_control, writer}, …]}``); every
    table is resolved against the plugin families, so an unknown ``type`` or a
    misspelt key inside a source/node/write control/writer is rejected — naming the
    table and the pipeline position — before anything is written. Call
    :func:`post_catalog` for the accepted ``type`` strings and their schemas.
    ``case_dir`` is confined through ``workspace`` (when given) and created if
    missing. The file is **replaced, not merged** — a call carries the case's whole
    table set — and a case that already declares its tables in a
    ``system/postProcess.json`` / ``.yml`` is refused rather than shadowed. A table
    name that collides with one the case's ``system/postProcess.py``
    script declares is *not* detected here — that clash only surfaces when the case
    runs, because no case script is executed by this server.
    """
    case = _confine(case_dir, workspace)
    config = _validated(PostProcessConfig, post_spec, "post_spec")
    for spec in config.tables:
        resolve_table(spec)
    _refuse_shadowed_spec(post_spec_file(case), "system/postProcess.yaml", case)
    case.mkdir(parents=True, exist_ok=True)
    report = write_configs([config], case_dir=str(case))
    return PostSaveDTO(written=sorted(report.keys()), tables=[t.name for t in config.tables])


# -- pre-processing -----------------------------------------------------------


def _resolve_tool_entries(config: PreprocessConfig) -> list[str]:
    """The pipeline's tool names, each entry resolved against the registered tools.

    Entries are resolved one at a time so an unknown tool or a bad step option names
    the position it was declared in, not just the offending value.
    """
    specs = available_tools()
    names: list[str] = []
    for index, entry in enumerate(config.tools):
        try:
            runtime = resolve_tools(specs, PreprocessConfig(tools=[entry]))[0]
        except ValueError as exc:
            raise ValueError(f"preprocess tools[{index}] {entry.get('tool')!r}: {exc}") from exc
        names.append(runtime.spec.name)
    return names


def _check_dependencies(config: PreprocessConfig, names: list[str]) -> None:
    """Every ``depends_on`` is a list naming tools this pipeline declares.

    ``ToolSpec`` takes any sequence, so a bare string is read character by character
    and an unknown name reaches the run as the misdiagnosis "must have exactly one
    sink tool"; both are the agent's most likely mistake, and neither needs the graph
    to spot.
    """
    declared = set(names)
    for index, entry in enumerate(config.tools):
        depends_on = entry.get("depends_on", [])
        if isinstance(depends_on, str) or not isinstance(depends_on, (list, tuple)):
            raise ValueError(
                f"preprocess tools[{index}] {entry.get('tool')!r}: depends_on must be a list "
                f"of tool names declared in this pipeline, not {depends_on!r}"
            )
        unknown = sorted(set(depends_on) - declared)
        if unknown:
            raise ValueError(
                f"preprocess tools[{index}] {entry.get('tool')!r}: depends_on names "
                f"{unknown!r}, which this pipeline does not declare; declared tools: "
                f"{sorted(declared)}"
            )


def save_preprocess(
    case_dir: str,
    preprocess: dict[str, Any],
    set_fields: dict[str, Any] | None = None,
    *,
    workspace: Workspace | None = None,
) -> PreprocessSaveDTO:
    """Validate a pre-processing pipeline (+ its setFields declaration) and write it.

    ``preprocess`` is a :class:`~neofoam.framework.tools.graph.PreprocessConfig` dump
    (``{"tools": [{"tool": …, "depends_on": [...], …options}, …]}``); every entry is
    resolved against the registered tools, so an unknown tool name, a misspelt step
    option or a ``depends_on`` that is not a list of tools this pipeline declares is
    rejected — naming the entry's position — before anything is written. Call
    :func:`tool_catalog` for the tools and their step schemas. ``set_fields`` is an
    optional :class:`~neofoam.preprocess.config.SetFieldsConfig` dump written alongside
    as ``system/setFields.yaml``; its region mappings are resolved against the ``Node``
    selectors (see :func:`post_catalog`, family ``Node``), and it is refused when no
    entry runs the ``setFields`` tool, because nothing would ever read the file. Omitted
    (``None``), it leaves an existing declaration on disk untouched. Each file written
    is **replaced, not merged** — a call carries the whole pipeline — and a case that
    already declares one in a ``.json`` / ``.yml`` spec file is refused rather than
    shadowed. ``case_dir`` is confined through ``workspace`` (when given) and created
    if missing.

    The returned ``tools`` are in the order the entries were declared: the pipeline runs
    in ``depends_on`` order, which only the init graph knows (and building it needs a
    mesh source), so it is not available here.
    """
    case = _confine(case_dir, workspace)
    config = _validated(PreprocessConfig, preprocess, "preprocess")
    names = _resolve_tool_entries(config)
    _check_dependencies(config, names)

    configs: list[Any] = [config]
    if set_fields is not None:
        if "setFields" not in names:
            raise ValueError(
                "set_fields was given but no preprocess entry runs the 'setFields' tool — "
                "add {'tool': 'setFields', 'depends_on': [<the mesh tool>]} to the pipeline, "
                "or drop set_fields (nothing would ever read the spec file)"
            )
        fields = _validated(SetFieldsConfig, set_fields, "set_fields")
        resolve_regions(fields)
        _refuse_shadowed_spec(set_fields_spec_file(case), "system/setFields.yaml", case)
        configs.append(fields)

    case.mkdir(parents=True, exist_ok=True)
    report = write_configs(configs, case_dir=str(case))
    return PreprocessSaveDTO(written=sorted(report.keys()), tools=names)


# -- parameter studies --------------------------------------------------------


def study_export(
    study: dict[str, Any],
    workdir: str,
    *,
    study_dir: str | None = None,
    workspace: Workspace | None = None,
) -> str:
    """Check a study JSON and every row, then write its Snakefile and ``study.json``.

    Relative paths resolve against ``study_dir`` (else the workspace root, else the
    current directory). ``workdir``, ``study_dir`` and every path the study reads are
    confined through ``workspace`` (when given). A bad table or row raises
    ``ValueError`` naming the table and run. No code runs: the JSON's ``final`` holds
    the final function's contract. Returns the Snakefile's path; running it
    (``snakemake --cores N`` in ``workdir``) is the caller's job.
    """
    if study_dir:
        base_dir = _confine_existing(study_dir, workspace, kind="study_dir")
    else:
        base_dir = workspace.root if workspace else Path.cwd()
    loaded = Study.from_json(study, base_dir=base_dir)
    dest = _confine(workdir, workspace)
    if workspace is not None:
        # export writes through a link that stands in for one of its two files
        for path in [*loaded.paths(), dest / "Snakefile", dest / "study.json"]:
            workspace.resolve(os.path.relpath(path, workspace.root), kind="study path")
    return str(loaded.export(dest))
