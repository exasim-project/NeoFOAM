# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The declarative front door: the case's ``system/postProcess`` spec file.

A table is declared as open mappings
(``source``/``pipeline``/``write_control``/``writer``) resolved against their
registries at resolve time — mirroring
:class:`~neofoam.framework.tools.graph.PreprocessConfig` — so registering a new
node needs no change here and no union is frozen at import. YAML, YML and JSON
are the same tree; :class:`~neofoam.io.dictfile.DictFile` picks the backend by suffix::

    resolve_table(load_config(case_dir).tables[0])
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union, cast

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from neofoam.algorithms.field_writer.write_control import WriteControl
from neofoam.core.plugin_system import PluginSystem
from neofoam.io import YAML, BaseConfig, IOStrategy, region_file
from neofoam.postprocess.actions import Action, ActionEntry
from neofoam.postprocess.node import Node, Pipeline, Source
from neofoam.postprocess.table import Table
from neofoam.postprocess.writers.writer import TableWriter

#: The spec files tried in order; the first that exists is the case's.
SPEC_FILES = (
    "system/postProcess.yaml",
    "system/postProcess.yml",
    "system/postProcess.json",
)

#: Evaluate every step unless the table says otherwise.
DEFAULT_WRITE_CONTROL: dict[str, Any] = {"write_control_type": "timeStep", "interval": 1}

#: Write a CSV file unless the table says otherwise.
DEFAULT_WRITER: dict[str, Any] = {"type": "csv"}


class TableSpec(BaseModel):
    """One declared table: where the data comes from, what happens to it, how often, in what format.

    The four mappings are validated only when they are resolved (against the
    ``Source``, ``Node``, ``WriteControl`` and ``TableWriter`` plugin families), which
    is what keeps a user's own node usable from the spec file. The table's own
    keys are fixed, so an unknown one is refused here::

        TableSpec(name="volume_p", source={"type": "internal", "field": "p"},
                  pipeline=[{"type": "volIntegrate"}])
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    source: dict[str, Any]
    pipeline: list[dict[str, Any]] = []
    write_control: dict[str, Any] = DEFAULT_WRITE_CONTROL
    writer: dict[str, Any] = DEFAULT_WRITER

    @field_validator("name")
    @classmethod
    def _one_file_name(cls, name: str) -> str:
        """Refuse a name carrying a directory part, which would write outside the case.

        :class:`~neofoam.postprocess.model.PostProcessor` opens a table's writer on
        ``<case>/postProcessing/<name>``, so an absolute name or a ``..`` segment
        escapes the case — and the workspace root that
        :func:`~neofoam.mcp.tools.save_post` confines an agent's spec to. The script
        front door already takes ``Path(filename).stem``; this is the same rule for a
        declared table, stated where the spec is read.
        """
        if name != Path(name).name or name in {"", ".", ".."} or "\\" in name:
            raise ValueError(
                f"postProcess table name {name!r} is not a file name — a table is "
                f"written to postProcessing/<name>.csv, so the name carries no "
                f"directory part"
            )
        return name


class ActionSpec(BaseModel):
    """One declared action: its ``type``, its cadence and the type's own keys.

    Read from the ``actions:`` list of ``system/postProcess.yaml``; a case script
    has no action front door. Everything but ``write_control`` is the plugin's and
    validated against the ``Action`` family at resolve time::

        ActionSpec(name="view", type="catalyst", field="U")
    """

    model_config = ConfigDict(extra="allow")

    name: str
    type: str
    write_control: dict[str, Any] = DEFAULT_WRITE_CONTROL


@IOStrategy(YAML("system/postProcess.yaml"))
class PostProcessConfig(BaseConfig):
    """The case's declared tables and actions; no file ⇒ neither.

    An unknown top-level key is refused rather than read as an empty declaration.
    """

    model_config = ConfigDict(extra="forbid")

    tables: list[TableSpec] = []
    actions: list[ActionSpec] = []


def spec_file(case_dir: Path, mesh_region: str = "region0") -> Optional[Path]:
    """The region's spec file — the first of the YAML/YML/JSON names that exists."""
    for name in SPEC_FILES:
        path = Path(case_dir) / region_file(name, mesh_region)
        if path.is_file():
            return path
    return None


def load_config(case_dir: Path, mesh_region: str = "region0") -> PostProcessConfig:
    """The case's declared tables, or an empty config when it declares no file."""
    path = spec_file(case_dir, mesh_region)
    if path is None:
        return PostProcessConfig()
    return PostProcessConfig.load(case_dir=path)


def resolve_table(spec: TableSpec) -> Table:
    """Turn one declared table into the very Table a case script builds.

    Each mapping picks its class through the family's discriminated union, so an
    unknown ``type`` is reported against the table (and the pipeline position)
    it was declared in, not as a bare pydantic union error.
    """
    steps = [_resolve_node(spec, index, entry) for index, entry in enumerate(spec.pipeline)]
    return Table(
        name=spec.name,
        pipeline=Pipeline(source=_resolve_source(spec), steps=steps),
        write_control=_resolve_write_control("table", spec),
        writer=_resolve_writer(spec),
    )


def _resolve_actions(specs: list[ActionSpec]) -> list[ActionEntry]:
    """The declared actions as plugins with their cadence; a repeated name raises."""
    names = [spec.name for spec in specs]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise ValueError(f"postProcess: duplicate action entries {duplicates}")
    return [
        ActionEntry(_resolve_action(spec), _resolve_write_control("action", spec)) for spec in specs
    ]


def _resolve_action(spec: ActionSpec) -> Action:
    """The action's plugin, selected from the ``Action`` family by its ``type``."""
    entry = spec.model_dump(exclude={"write_control"})
    message = (
        f"postProcess action {spec.name!r}: cannot resolve {entry!r}; "
        f"registered action types: {_registered_types('Action')}"
    )
    try:
        action = cast(Any, Action).create(action=entry).action
    except ValidationError as exc:
        raise ValueError(message) from exc
    # A family without plugins validates any entry (see ``_plugin_union``).
    if not isinstance(action, Action):
        raise ValueError(message)
    return action


def _resolve_source(spec: TableSpec) -> Source:
    """The table's source, selected from the ``Source`` family by its ``type``."""
    try:
        return cast(Source, cast(Any, Source).create(source=spec.source).source)
    except ValidationError as exc:
        raise ValueError(
            f"postProcess table {spec.name!r}: cannot resolve source {spec.source!r}; "
            f"registered source types: {_registered_types('Source')}"
        ) from exc


def _resolve_node(spec: TableSpec, index: int, entry: dict[str, Any]) -> Node:
    """One pipeline step, selected from the ``Node`` family by its ``type``."""
    try:
        return cast(Node, cast(Any, Node).create(node=entry).node)
    except ValidationError as exc:
        raise ValueError(
            f"postProcess table {spec.name!r}: cannot resolve pipeline[{index}] {entry!r}; "
            f"registered node types: {_registered_types('Node')}"
        ) from exc


def _resolve_write_control(owner: str, spec: Union[TableSpec, ActionSpec]) -> WriteControl:
    """The table's or action's cadence, selected from the ``WriteControl`` family."""
    try:
        return cast(WriteControl, cast(Any, WriteControl).create(policy=spec.write_control).policy)
    except ValidationError as exc:
        raise ValueError(
            f"postProcess {owner} {spec.name!r}: cannot resolve write_control "
            f"{spec.write_control!r}; registered write control types: "
            f"{_registered_types('WriteControl')}"
        ) from exc


def _resolve_writer(spec: TableSpec) -> TableWriter:
    """The table's output format, selected from the ``TableWriter`` family."""
    try:
        return cast(TableWriter, cast(Any, TableWriter).create(writer=spec.writer).writer)
    except ValidationError as exc:
        raise ValueError(
            f"postProcess table {spec.name!r}: cannot resolve writer {spec.writer!r}; "
            f"registered writer types: {_registered_types('TableWriter')}"
        ) from exc


def _registered_types(family: str) -> list[str]:
    """The discriminator strings a plugin family currently answers to."""
    registry = PluginSystem.get_registered(family)
    if registry is None:
        return []
    return sorted(
        str(plugin_cls.model_fields[registry.discriminator].default)
        for plugin_cls in registry.plugin_registry
        if registry.discriminator in plugin_cls.model_fields
    )
