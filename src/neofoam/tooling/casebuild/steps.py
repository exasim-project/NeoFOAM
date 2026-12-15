# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The built-in case-build steps: ``patch``, ``write``, ``copy``, ``configs``, ``set_fields``,
``run``, ``take``, and ``param``.

Each is a free function returning a :data:`~neofoam.tooling.casebuild.pipeline.Step`
(``Callable[[CaseDir], None]``) so it can be injected into a pipeline with ``|``.
Meshing steps live in ``meshing.py``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Union

from pydantic import BaseModel

from neofoam.io import BaseConfig, DictFile, write_configs
from neofoam.io.dictfile import DEFAULT_PRECISION
from neofoam.io.strategies.openfoam_strategy import foam_header
from neofoam.tooling.casebuild.meshing import BoxMesh
from neofoam.tooling.casebuild.pipeline import CaseDir, Recorded, Step
from neofoam.tooling.casebuild.workflow import Param, launched

# One address segment: a double-quoted OpenFOAM regex key, or a run without dots.
_SEGMENT = re.compile(r'"[^"]*"|[^.]+')

# Comments and quoted strings (regex keys among them), which may hold a "$" or "#" as text.
_COMMENT_OR_STRING = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"', re.DOTALL)

# Outside comments and strings, OpenFOAM reads a "$" or "#" that a non-space follows as a
# variable, a directive or a verbatim block ("$..a", "${...}", "#include", "#{"); refusing
# them all keeps the scanner from having to list the forms.
_MACRO = re.compile(r"[$#]\S+")

# A quoted keyword is read the same way when it starts with "$" or "#" ("$a" 2; or "#?q" 4;),
# unlike a quoted value. A keyword starts the file or follows a ";", "{" or "}".
_QUOTED_MACRO_KEY = re.compile(r'(?:\A|[;{}])\s*("[$#](?:\\.|[^"\\])*")')

#: What an empty file of a native format holds; any other suffix is an OpenFOAM dictionary.
_EMPTY_NATIVE = {".json": "{}\n", ".yaml": "", ".yml": ""}


def _require_no_macro(path: Path) -> None:
    """Raise if the OpenFOAM file at *path* holds a macro, which a rewrite expands or aborts on."""
    if path.suffix.lower() in _EMPTY_NATIVE:
        return
    text = _COMMENT_OR_STRING.sub(
        lambda found: found.group() if found.group().startswith('"') else " ", path.read_text()
    )
    key = _QUOTED_MACRO_KEY.search(text)
    bare = _MACRO.search(_COMMENT_OR_STRING.sub(" ", text))
    found = key.group(1) if key else bare.group() if bare else None
    if found is not None:
        raise ValueError(
            f"{path}: holds {found!r}, which OpenFOAM expands or aborts on when patch "
            "rewrites the file; write the entries out in the template"
        )


#: A ``patch`` key: a dotted string, or a tuple of literal segments.
Address = Union[str, tuple[str, ...]]


def _literal(key: tuple[str, ...]) -> Address:
    """A tuple address as given; raise on a quoted segment, which would name a regex entry."""
    quoted = [segment for segment in key if segment.startswith('"') and segment.endswith('"')]
    if quoted:
        raise ValueError(
            f"{key}: a tuple address is literal, so it holds no quoted (regex) segment "
            f"{quoted[0]}; address a regex entry with a dotted key instead"
        )
    return key if len(key) > 1 else key[0]


def address(key: Address) -> Address:
    """The :class:`~neofoam.io.DictFile` address of a ``patch`` key.

    A dotted key is split at its dots, a quoted segment staying one segment; a tuple
    key is taken literally. Use it to look up an entry the way ``patch`` sets it.
    Example::

        DictFile(case.path / "system/fvSchemes").found(address("divSchemes.div(phi,U)"))
    """
    if isinstance(key, tuple):
        return _literal(key)
    parts = _SEGMENT.findall(key)
    return tuple(parts) if len(parts) > 1 else key


def _require_parent(entries: DictFile, address: Address) -> None:
    """Raise if a dotted *address* names a sub-dict the file lacks, which a typo would add."""
    if isinstance(address, str) or entries.found(address[:-1]):
        return
    raise KeyError(
        f"{entries.path}: no sub-dict {'.'.join(address[:-1])!r} to set {address[-1]!r} in; "
        "set the whole sub-dict instead, e.g. {'PISO': {...}}"
    )


def patch(
    rel_path: str,
    overrides: Union[Mapping[str, object], Mapping[Address, object], None] = None,
    /,
    *,
    remove: Iterable[Address] = (),
    precision: int = DEFAULT_PRECISION,
    **kwargs: object,
) -> Step:
    """Set and/or remove entries in the dict at *rel_path*.

    Merges the *overrides* mapping with keyword arguments (kwargs win on conflict)
    to form the keys to set; the keyword-only ``remove`` lists keys to delete
    (its inverse -- forking one base in the "key absent" direction without
    committing a second template, e.g.
    ``patch("system/controlDict", remove=["adjustTimeStep"])``). Both accept
    dotted keys addressing sub-dicts; pass them in the mapping
    (``patch("system/fvSolution", {"PIMPLE.nCorrectors": 2})``) and keep keyword
    arguments for bare keys (``patch("system/controlDict", endTime=0.1)``). A double-quoted
    regex key is one literal segment, dots included, and addresses that regex
    entry itself (``patch(..., {'relaxationFactors.equations."(U|k)"': 0.7})``);
    a bare key addresses only the literal entry. A tuple key is an explicit address
    whose segments are taken literally, neither split at dots nor read as a regex,
    for a literal key that holds a dot
    (``patch("system/fvSolution", {("solvers", "alpha.water", "nAlphaCorr"): 2})``).
    A dotted or tuple key sets a leaf of a
    sub-dict the file holds: a missing parent raises ``KeyError`` instead of adding
    a misspelt sub-dict the solver never reads; a top-level key may be new.
    Regex keys stay patchable for the
    existing cases that use them; templates hold none. Removing an absent key is a
    no-op. The file's format (OpenFOAM / JSON / YAML) is chosen by suffix --
    see :class:`neofoam.io.DictFile`. An OpenFOAM file is written
    with *precision* significant digits.

    The file must exist: a misspelt path fails here instead of creating a file
    the solver never reads. Create a file with :func:`write` or :func:`copy`.

    An OpenFOAM file is read with its macros expanded and written back whole, so
    patching one that holds a ``$var`` or a ``#include``-style directive raises
    ``ValueError`` instead of silently inlining it: templates spell every entry out.
    """
    merged: dict[Address, object] = {}
    merged.update(overrides or {})
    merged.update(kwargs)
    removals = list(remove)

    def step(case: CaseDir) -> None:
        path = case.path / rel_path
        if not path.is_file():
            raise FileNotFoundError(
                f"{path}: patch edits an existing file; create it with write() or copy()"
            )
        _require_no_macro(path)
        d = DictFile(path)
        for key, value in merged.items():
            at = address(key)
            _require_parent(d, at)
            d.set(at, value)
        for key in removals:
            d.remove(address(key))
        d.write(precision=precision)

    args: dict[str, Any] = {"file": rel_path, "set": merged}
    if removals:
        args["remove"] = removals
    if precision != DEFAULT_PRECISION:
        args["precision"] = precision
    return Recorded("patch", args, step)


def _empty_text(path: Path) -> str:
    """The text of an empty dictionary file at *path*: OpenFOAM's starts with its header."""
    native = _EMPTY_NATIVE.get(path.suffix.lower())
    if native is not None:
        return native
    entries = "".join(f"    {key} {value};\n" for key, value in foam_header(path).items())
    return f"FoamFile\n{{\n{entries}}}\n"


def write(
    rel_path: str,
    content: Union[str, Mapping[str, object], BoxMesh],
    *,
    precision: int = DEFAULT_PRECISION,
) -> Step:
    """Write the whole file at *rel_path*, replacing it if it exists.

    Use it for a file the start of the pipeline lacks (``constant/dynamicMeshDict``,
    ``system/fvOptions``) or one a test replaces as a whole; :func:`patch` edits
    entries of an existing file, :func:`copy` brings a committed one. A ``str`` is
    written as it is. A mapping is written as the entries of a new dictionary, keyed
    as in :func:`patch`; an OpenFOAM file gets a ``FoamFile`` header (``class
    dictionary``), which a ``FoamFile`` entry of the mapping replaces, and
    numbers of *precision* significant digits. A
    :class:`~neofoam.tooling.casebuild.BoxMesh` (:func:`box`) is written as its
    ``blockMeshDict`` without meshing, for a case meshed later; ``block_mesh(box(...))``
    writes and meshes::

        write("constant/dynamicMeshDict", {"dynamicFvMesh": "staticFvMesh"})
        write("system/blockMeshDict", box(n=(4, 1, 1), dims=(1.0, 1.0, 1.0)))
    """

    def step(case: CaseDir) -> None:
        path = case.path / rel_path
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, BoxMesh):
            path.write_text(content.render())
            return
        if isinstance(content, str):
            path.write_text(content)
            return
        path.write_text(_empty_text(path))
        patch(rel_path, content, precision=precision)(case)

    return step


def copy(src: Union[Path, str], rel_dest: str) -> Step:
    """Copy the file or directory *src* to *rel_dest* in the case.

    Use it for a committed file the pipeline's start lacks: an own-geometry
    ``blockMeshDict``, an STL, a YAML declaration. A file replaces the one at
    *rel_dest*; a directory is merged into *rel_dest*, so ``copy(overlay, ".")``
    lays an overlay directory over the whole case::

        copy(CASES / "duct" / "system" / "blockMeshDict", "system/blockMeshDict")
    """
    source = Path(src)

    def step(case: CaseDir) -> None:
        dest = case.path / rel_dest
        if source.is_dir():
            shutil.copytree(source, dest, dirs_exist_ok=True)
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)

    return step


def configs(*items: Union[BaseModel, Mapping[type[BaseConfig], Mapping[str, Any]]]) -> Step:
    """Write case configs: instances as they are, payloads laid over the case's configs.

    An instance is written via :func:`neofoam.io.write_configs`. A mapping
    ``{ConfigClass: payload}`` lays the payload over that config as the case holds it
    (mappings merge per key, equal-length lists of mappings per item, anything else
    replaces), so ``{BlockMeshDictConfig: {"blocks": [{"cells": [40, 40, 1]}]}}``
    changes the cell counts and keeps the vertices and grading. In a study workflow a
    payload may hold :func:`param` values. Example::

        step = configs({BlockMeshDictConfig: {"blocks": [{"cells": [param("n"), param("n"), 1]}]}})
    """
    instances = [item for item in items if isinstance(item, BaseModel)]
    payloads = {k: v for item in items if not isinstance(item, BaseModel) for k, v in item.items()}

    def step(case: CaseDir) -> None:
        laid = [_laid_over(case, cls, payload) for cls, payload in payloads.items()]
        write_configs([*instances, *laid], case_dir=case.path)

    dumped = {type(i): i.model_dump(mode="json", by_alias=True) for i in instances}
    return Recorded("configs", {**dumped, **payloads}, step)


def _overlay(base: Any, update: Any) -> Any:
    """``update`` laid over ``base``: mappings per key, equal-length lists of mappings per item."""
    if isinstance(base, Mapping) and isinstance(update, Mapping):
        return {**base, **{k: _overlay(base[k], v) if k in base else v for k, v in update.items()}}
    if isinstance(base, list) and isinstance(update, list) and len(base) == len(update):
        if all(isinstance(item, Mapping) for item in update):
            return [_overlay(b, u) for b, u in zip(base, update)]
    return update


def _laid_over(case: CaseDir, cls: type[BaseConfig], payload: Mapping[str, Any]) -> BaseConfig:
    """Config *cls* as *case* holds it (or its defaults), with *payload* laid over it."""
    held = cls.get_default_path(case.path)
    if held.is_file():
        _require_no_macro(held)
    base = (
        cls.load(case_dir=case.path).model_dump(mode="json", by_alias=True)
        if held.is_file()
        else {}
    )
    return cls.model_validate(_overlay(base, payload))


def run(
    program: Union[str, Param],
    *args: Union[str, Param],
    outputs: Sequence[str] = (),
    log: str = "",
    np: Union[int, Param] = 1,
) -> Step:
    """Run *program* with *args* in the case directory, its output in *log*.

    Use it for any command-line tool (``blockMesh``, ``neofoam solver ...``); the
    in-process :func:`~neofoam.tooling.casebuild.block_mesh` needs no subprocess but
    cannot be part of a study. *log* defaults to ``log.<program>``. The program and
    each arg may be a :func:`param`. *outputs* are the paths (relative to the case)
    the program writes, a trailing ``/`` marking a directory: a study exports them as
    the rule's output, and a later workflow may :func:`take` them. In a study,
    ``{study_dir}`` in an arg is the study's folder (outside one it stays as written).
    *np* (an int or a :func:`param`) is the number of cores the program runs on, and
    ``{threads}`` in an arg becomes it. An np above 1, or a :func:`param` (even for a
    row whose np is 1), runs the program as ``mpirun -np <np> <program> <args>``; in a
    study the rule also reserves that many cores. The pipeline sets
    ``numberOfSubdomains`` with a :func:`patch` of ``system/decomposeParDict`` and
    decomposes and reconstructs with ``run`` steps of its own. A *program* that is
    ``mpirun`` or ``mpiexec`` together with *np* raises ``ValueError``.
    A non-zero exit or a missing output raises ``RuntimeError``. Example::

        mesh = run("blockMesh", outputs=["constant/polyMesh/"])
        case = (from_template(src) | mesh).build_at(dst)
        solve = run("icoFoam", "-parallel", np=param("np"))  # mpirun -np <np> icoFoam -parallel
    """
    if np != 1 and Path(str(program)).name in ("mpirun", "mpiexec"):
        raise ValueError(
            f"run({program!r}, ..., np={np!r}): np= already runs the program under mpirun; "
            "pass the program itself, e.g. run('icoFoam', '-parallel', np=...)"
        )
    argv: list[Any] = [program, *args]
    files = list(outputs)

    def step(case: CaseDir) -> None:
        log_file = case.path / (log or f"log.{Path(str(program)).name}")
        command_line = [str(arg).replace("{threads}", str(np)) for arg in launched(argv, np)]
        with log_file.open("w") as out:
            code = subprocess.run(
                command_line, cwd=case.path, stdout=out, stderr=subprocess.STDOUT
            ).returncode
        command = " ".join(command_line)
        if code != 0:
            raise RuntimeError(f"{command} failed in {case.path} (exit {code}); see {log_file}")
        missing = [f for f in files if not (case.path / f).exists()]
        if missing:
            raise RuntimeError(f"{command} did not write {missing} in {case.path}")

    recorded: dict[str, Any] = {"args": argv}
    if files:
        recorded["outputs"] = files
    if log:
        recorded["log"] = log
    if np != 1:
        recorded["np"] = np
    return Recorded("run", recorded, step)


def take(rel_path: str, *, by: str) -> Step:
    """Copy *rel_path* from the run of the stage before whose id is in column *by*.

    Use it in a study workflow to share a mesh (or any file) between runs; the
    upstream workflow must declare *rel_path* as a ``run`` output, and no step of this
    workflow may patch what it takes (patch it upstream instead). An upstream run is built once
    however many take from it. Outside a study it raises. Example::

        neon = (from_template("case") | take("constant/polyMesh", by="mesh")).over("runs.csv")
    """

    def step(case: CaseDir) -> None:
        raise TypeError(f"take({rel_path!r}) copies from an upstream run: use it in a study")

    return Recorded("take", {"path": rel_path, "by": by}, step)


def param(name: str) -> Param:
    """A value the workflow's table gives per row (column *name*), placed in a step.

    Use it in a ``configs`` payload (typed by the config field it fills), a ``patch``
    entry or a ``run`` arg. Example::

        run("gmsh", "-3", "cavity.geo", "-clmax", param("h"), "-o", "cavity.msh")
    """
    return Param(name)


def set_fields() -> Step:
    """Run OpenFOAM's ``setFields`` on the case, from its ``system/setFieldsDict``.

    Use it after the meshing step, for a case such as an OpenFOAM tutorial that sets its
    initial regions with a ``setFieldsDict``; ``field(internal=set_regions(...))`` sets
    regions without one. A failed run raises ``RuntimeError`` with the end of its log::

        from_template(TUTORIALS / "damBreak") | block_mesh() | set_fields()
    """

    def step(case: CaseDir) -> None:
        result = subprocess.run(
            ["setFields", "-case", str(case.path)],
            capture_output=True,
            text=True,
            # OpenFOAM's abort path can print stack-trace bytes that are not UTF-8.
            errors="replace",
        )
        if result.returncode != 0:
            log = (result.stdout + result.stderr)[-3000:]
            raise RuntimeError(
                f"setFields failed in {case.path} (exit {result.returncode}):\n{log}"
            )

    return step
