# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A study: workflows chained into stages and a final function, exported as a Snakefile and run."""

from __future__ import annotations

import contextlib
import functools
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neofoam.framework.solver.configurations import configurations
from neofoam.framework.solver.registry import list_solver_names, resolve_solver
from neofoam.io import DictFile
from neofoam.io.dictfile import DEFAULT_PRECISION
from neofoam.tooling.casebuild import CaseDir, Step, configs, from_template, patch
from neofoam.tooling.casebuild.steps import Address, _require_no_macro, address
from neofoam.tooling.casebuild.workflow import Chain, Final, Param, Runs, Workflow, fill
from neofoam.tooling.study.snakefile import snakefile
from neofoam.tooling.study.tables import Table, checked_table, run_path, runs_table

#: Names the Snakefile already uses, compared in lower case with the rule names.
_TAKEN = {
    *("all", "study_dir", "checked_table", "files_in", "run_path", "runs_table"),
    *("expand", "directory", "path", "sys", "workflow", "rules"),
}


class Study:
    """A chain of workflows and its final function, exported as a Snakefile and run by it.

    Use it for a parameter study: each workflow runs once per row of its table, a
    later stage takes files (a mesh) from runs of the stage before, and the final
    function gets every run of the last stage. Relative paths (templates, tables,
    the final function's module) resolve against *base_dir* (default: the current
    folder), fixed when the study is made; ``{study_dir}`` in a ``run`` arg is that
    folder. Every table is checked before anything is written. Example::

        study = Study(hexes >> solve >> compare, base_dir=Path(__file__).parent)
        study.run("work/", jobs=2)  # or study.export("work/"), then snakemake there
    """

    def __init__(
        self, chain: Union[Workflow, Chain], *, base_dir: Union[Path, str, None] = None
    ) -> None:
        """Check the study's shape: its names, its takes and its final function."""
        chain = Chain.of(chain)
        self.stages = chain.stages
        self.final = chain.final
        self.base_dir = Path(base_dir or Path.cwd()).resolve()
        _check_shape(self)

    @property
    def workflows(self) -> list[Workflow]:
        """Every workflow, stage by stage."""
        return [w for stage in self.stages for w in stage]

    def run(self, dest: Union[Path, str], *, jobs: int = 1) -> Runs:
        """Export the study into *dest* and run it there with Snakemake on *jobs* cores.

        Needs the ``verification`` extra (Snakemake). Snakemake runs what is missing or
        out of date: every run of the last stage, each upstream run a later run takes
        from, then the final function. A run needing more than *jobs* cores (its ``np``)
        raises ``ValueError``. Returns the last stage's runs.
        """
        if importlib.util.find_spec("snakemake") is None:
            raise ModuleNotFoundError(
                "Study.run needs Snakemake: pip install 'neofoam[verification]'"
            )
        dest = Path(dest).resolve()
        self.export(dest)
        # Snakemake would quietly cut a rule's threads to jobs: np would not match them
        cores = max(_cores(w, cells) for w in self.workflows for cells in _table(self, w).values())
        if cores > jobs:
            raise ValueError(f"a run needs np={cores} cores: run the study with jobs >= {cores}")
        # the rules call `neofoam`, which sits next to this interpreter
        path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
        command = [sys.executable, "-m", "snakemake", "--cores", str(jobs)]
        subprocess.run(command, cwd=dest, env={**os.environ, "PATH": path}, check=True)
        last = {w.name: _table(self, w) for w in self.stages[-1]}
        with contextlib.chdir(dest):
            return runs_table(last)

    def export(self, dest: Union[Path, str]) -> Path:
        """Check every row, then write the ``Snakefile`` and ``study.json`` into *dest*.

        One rule per workflow (its setup line, then its commands) and one calling the
        final function; ``snakemake --cores N`` in *dest* runs the study. The tables stay
        put, nothing is imported or run. A bad header or cell, a repeated id, a value its
        config rejects, a patched entry the template lacks, a taken id that is no run of
        the stage before, or a taken path that run does not declare raises ``ValueError``
        naming the table and run; so does a *dest* inside a template. Returns the Snakefile.
        """
        dest = Path(dest).resolve()
        for w in self.workflows:
            if dest.is_relative_to((self.base_dir / w.template).resolve()):
                raise ValueError(
                    f"the work folder {dest} is inside the template {w.template!r}, which each run "
                    "copies: export to a folder outside it"
                )
        dest.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=dest) as scratch:
            _check_rows(self, Path(scratch) / "case")
        study_dir = os.path.relpath(self.base_dir, dest)
        _write(
            dest / "study.json",
            json.dumps({**self.to_json(), "base_dir": study_dir}, indent=2) + "\n",
        )
        _write(
            dest / "Snakefile", snakefile(self.stages, self.final, self.base_dir.name, study_dir)
        )
        return dest / "Snakefile"

    def paths(self) -> list[Path]:
        """Every path the study reads: its tables, templates and the final function's module."""
        paths = [self.base_dir / p for w in self.workflows for p in (w.table, w.template)]
        return paths + ([_module(self.base_dir, self.final)] if self.final else [])

    def to_json(self) -> dict[str, Any]:
        """The study as JSON data: its stages, workflows and final function's contract.

        A tuple address of a patch becomes its JSON list as text.
        """
        data: dict[str, Any] = {"stages": [[w.name for w in stage] for stage in self.stages]}
        data["workflows"] = {
            w.name: {"table": w.table, "steps": [{kind: _json(kind, a)} for kind, a in w.steps]}
            for w in self.workflows
        }
        if self.final is not None:
            data["final"] = asdict(self.final)
        return dict(json.loads(json.dumps(data, default=lambda p: {"param": p.name})))

    @classmethod
    def from_json(
        cls, data: Mapping[str, Any], *, base_dir: Union[Path, str, None] = None
    ) -> Study:
        """A study from :meth:`to_json` data, its ``base_dir`` relative to *base_dir*.

        The data is checked first: ``ValueError`` names what is wrong. A config class is
        named ``"solver:ClassName"``, a param ``{"param": column}``, a patched entry whose
        name holds a dot ``'["solvers", "alpha.water", "cAlpha"]'``. Example::

            study = Study.from_json(json.loads(Path("study.json").read_text()), base_dir=".")
        """
        spec = _StudyData.model_validate(data)
        named = [name for stage in spec.stages for name in stage]
        if sorted(named) != sorted(spec.workflows):
            raise ValueError(
                f"stages {spec.stages} must name each of {sorted(spec.workflows)} once"
            )
        workflows = {
            name: Workflow(name, w.table, tuple(_step(s) for s in w.steps))
            for name, w in spec.workflows.items()
        }
        stages = tuple(tuple(workflows[name] for name in stage) for stage in spec.stages)
        return cls(Chain(stages, spec.final), base_dir=Path(base_dir or Path.cwd(), spec.base_dir))


def setup_run(study_json: Path, workflow: str, run_id: str) -> CaseDir:
    """Set up one run of an exported study in ``runs/<workflow>/<run_id>``: every step but ``run``.

    The Snakefile's ``neofoam study setup`` line calls it in the Snakefile's folder. It
    reads the run's row (and the upstream tables for its takes), checked, and builds
    the run folder afresh. Example::

        setup_run(Path("study.json"), "neon", "r01")
    """
    study = Study.from_json(json.loads(study_json.read_text()), base_dir=study_json.parent)
    ((i, w),) = [
        (i, w) for i, stage in enumerate(study.stages) for w in stage if w.name == workflow
    ]
    tables = {u.name: _table(study, u) for u in study.stages[i - 1]} if i else {}
    cells = _table(study, w)[run_id]
    takes = {t["path"]: Path(run_path(cells[t["by"]], tables, t["path"])) for t in w.args("take")}
    return _setup(study, w, Path("runs", workflow, run_id), cells, takes)


def _table(study: Study, w: Workflow) -> Table:
    """The checked table of workflow *w*."""
    return checked_table(study.base_dir / w.table, w.columns())


def _write(path: Path, text: str) -> None:
    """Write *text* to *path* unless it holds it already: Snakemake re-runs on a newer file."""
    if not path.is_file() or path.read_text() != text:
        path.write_text(text)


def _module(base_dir: Path, final: Final) -> Path:
    """The file of the final function's module."""
    return base_dir / f"{final.function.split(':')[0]}.py"


def _check_shape(study: Study) -> None:
    """Raise on clashing names, takes without a stage before, or an unfed final function."""
    rules = [w.name for w in study.workflows]
    rules += [study.final.function.split(":")[1]] if study.final else []
    lower = [name.lower() for name in rules]
    if len(set(lower)) != len(lower) or _TAKEN & set(lower):
        raise ValueError(
            f"names {rules} must differ (in any case) and not be one of {sorted(_TAKEN)}"
        )
    if any(w.args("take") for w in study.stages[0]):
        raise ValueError("a take step needs a stage before it to take from")
    lone = [w.name for stage in study.stages[1:] for w in stage if not w.args("take")]
    if lone:
        raise ValueError(f"{lone} take nothing from the stage before: use & for independent ones")
    if study.final is None:
        return
    for w in study.stages[-1]:
        missing = set(study.final.runs.values()) - {out.rstrip("/") for out in w.outputs()}
        if missing:
            raise ValueError(
                f"{study.final.function} reads {sorted(missing)}: no run output of {w.name}"
            )
    if not _module(study.base_dir, study.final).is_file():
        raise ValueError(f"the final function {study.final.function} must be in {study.base_dir}")


def _check_rows(study: Study, scratch: Path) -> None:
    """Check each table, then each row: its takes, then its setup in *scratch* without them."""
    tables: dict[str, Table] = {}
    upstream: Sequence[Workflow] = ()
    for stage in study.stages:
        for w in stage:
            tables[w.name] = _table(study, w)
            for run_id, cells in tables[w.name].items():
                try:
                    _check_takes(w, cells, upstream, tables)
                    _setup(study, w, scratch, cells, takes=None)
                except ValueError as error:
                    raise ValueError(f"{w.table}, run {run_id}: {error}") from error
        upstream = stage


def _check_takes(
    w: Workflow, cells: Mapping[str, str], upstream: Sequence[Workflow], tables: Mapping[str, Table]
) -> None:
    """Raise unless each take names one upstream run, which declares the taken path."""
    for take in w.args("take"):
        run_id = cells[take["by"]]
        owners = [u for u in upstream if run_id in tables[u.name]]
        if len(owners) != 1:
            names = [u.name for u in upstream]
            raise ValueError(f"column {take['by']}: {run_id!r} is not one run of {names}")
        if take["path"].rstrip("/") not in [out.rstrip("/") for out in owners[0].outputs()]:
            raise ValueError(f"takes {take['path']}, no run output of {owners[0].name}")


def _setup(
    study: Study,
    w: Workflow,
    run_dir: Path,
    cells: Mapping[str, str],
    takes: Optional[Mapping[str, Path]],
) -> CaseDir:
    """Build a run afresh in *run_dir* with every step but ``run``; *takes*: each taken source."""
    pipeline = from_template(study.base_dir / w.template)
    for kind, args in w.steps[1:]:
        if kind == "configs":
            pipeline |= configs(fill(args, cells))
        elif kind == "patch":
            pipeline |= _checked_patch(fill(args, cells))
        elif kind == "take" and takes is not None:
            pipeline |= _copy(takes[args["path"]], args["path"])
    _cores(w, cells)  # raises on an np that is no whole number of at least 1
    # A re-run must not mix with an earlier run's results (time folders, logs).
    shutil.rmtree(run_dir, ignore_errors=True)
    return pipeline.build_at(run_dir)


def _checked_patch(args: Mapping[str, Any]) -> Step:
    """``patch``, once the case has the file and each entry it sets (a misspelt key adds one)."""
    apply = patch(
        args["file"],
        args["set"],
        remove=args.get("remove", ()),
        precision=args.get("precision", DEFAULT_PRECISION),
    )

    def step(case: CaseDir) -> None:
        if not (case.path / args["file"]).is_file():
            raise ValueError(f"the case has no {args['file']} to patch")
        _require_no_macro(case.path / args["file"])
        d = DictFile(case.path / args["file"])
        missing = [key for key in args["set"] if not d.found(address(key))]
        if missing:
            raise ValueError(f"{args['file']} has no entries {missing}")
        apply(case)

    return step


def _cores(w: Workflow, cells: Mapping[str, str]) -> int:
    """The cores a run of *w* needs: the largest ``np`` of its ``run`` steps."""
    nps = [str(fill(n, cells)) for n in w.nps()]
    bad = [n for n in nps if not n.isdecimal() or int(n) < 1]
    if bad:
        raise ValueError(f"np {bad[0]!r} must be a whole number of at least 1")
    return max(map(int, nps), default=1)


def _copy(source: Path, rel_path: str) -> Step:
    """Replace the case's *rel_path* (a file, folder or link) by a copy of *source*."""

    def step(case: CaseDir) -> None:
        target = case.path / rel_path
        if target.is_symlink() or target.is_file():
            target.unlink()
        elif target.exists():
            shutil.rmtree(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source, target) if source.is_dir() else shutil.copyfile(source, target)

    return step


# -- JSON ------------------------------------------------------------------------


@functools.cache
def _config_classes() -> dict[str, type]:
    """Every solver's config classes by ``solver:ClassName``."""
    return {
        f"{solver}:{cls.__name__}": cls
        for solver in list_solver_names()
        for cls in configurations(resolve_solver(solver)).classes
    }


def _json(kind: str, args: Any) -> Any:
    """A step's args as JSON data: a config class by its first ``solver:ClassName``."""
    if _params(args) != args:
        raise ValueError(f"{kind}: a value {{'param': ...}} stands for a table column: use param()")
    if kind == "patch":
        args = {**args, "set": {_text(key): value for key, value in args["set"].items()}}
        if "remove" in args:
            args["remove"] = [_text(key) for key in args["remove"]]
        return args
    if kind != "configs":
        return args
    keys = {cls: key for key, cls in reversed(_config_classes().items())}
    return {keys[cls]: payload for cls, payload in args.items()}


def _text(key: Address) -> str:
    """A patch address as a JSON key: a tuple as its JSON list."""
    return key if isinstance(key, str) else json.dumps(key)


def _address(text: str) -> Address:
    """The patch address :func:`_text` wrote."""
    return tuple(json.loads(text)) if text.startswith("[") else text


def _params(value: Any) -> Any:
    """JSON data with every ``{"param": column}`` made a :class:`Param`."""
    if isinstance(value, Mapping) and list(value) == ["param"]:
        return Param(value["param"])
    if isinstance(value, Mapping):
        return {key: _params(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_params(item) for item in value]
    return value


def _step(step: _Step) -> tuple[str, Any]:
    """A JSON step as ``(kind, args)``: config classes by their objects, params as Params."""
    (kind,) = step.kinds()
    args = getattr(step, kind)
    if isinstance(args, BaseModel):
        args = args.model_dump(exclude_defaults=True)
    if kind == "patch":
        args["set"] = {_address(key): value for key, value in args["set"].items()}
        if "remove" in args:
            args["remove"] = [_address(key) for key in args["remove"]]
    if kind == "configs":
        unknown = [key for key in args if key not in _config_classes()]
        if unknown:
            raise ValueError(f"{unknown} name no solver:ConfigClass of the solvers")
        args = {_config_classes()[key]: payload for key, payload in args.items()}
    return kind, _params(args)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Patch(_Model):
    file: str
    set: dict[str, Any]
    remove: list[str] = []
    precision: int = DEFAULT_PRECISION


class _Take(_Model):
    path: str
    by: str


class _Run(_Model):
    args: list[Union[str, dict[str, str]]] = Field(min_length=1)
    outputs: list[str] = []
    log: str = ""
    np: Union[int, dict[str, str]] = 1


class _Step(_Model):
    """One step: exactly one of its fields."""

    from_template: Optional[str] = None
    configs: Optional[dict[str, dict[str, Any]]] = None
    patch: Optional[_Patch] = None
    take: Optional[_Take] = None
    run: Optional[_Run] = None

    def kinds(self) -> list[str]:
        """The fields set."""
        return [name for name, value in self if value is not None]

    @model_validator(mode="after")
    def _one_kind(self) -> _Step:
        if len(self.kinds()) != 1:
            raise ValueError(f"a step has exactly one of {list(type(self).model_fields)}")
        return self


class _WorkflowData(_Model):
    table: str
    steps: list[_Step]


class _StudyData(_Model):
    base_dir: str = "."
    stages: list[Annotated[list[str], Field(min_length=1)]] = Field(min_length=1)
    workflows: dict[str, _WorkflowData]
    final: Optional[Final] = None
