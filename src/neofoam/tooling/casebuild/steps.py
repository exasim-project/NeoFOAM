# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The built-in case-build steps: ``patch``, ``write``, ``copy``, ``configs``, ``set_fields``.

Each is a free function returning a :data:`~neofoam.tooling.casebuild.pipeline.Step`
(``Callable[[CaseDir], None]``) so it can be injected into a pipeline with ``|``.
Meshing steps live in ``meshing.py``.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Union

from pydantic import BaseModel

from neofoam.io import DictFile, write_configs
from neofoam.io.dictfile import DEFAULT_PRECISION
from neofoam.io.strategies.openfoam_strategy import foam_header
from neofoam.tooling.casebuild.meshing import BoxMesh
from neofoam.tooling.casebuild.pipeline import CaseDir, Step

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


def _addr(key: Address) -> Address:
    """Split a dotted key into a tuple address; a quoted key stays one segment."""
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
            address = _addr(key)
            _require_parent(d, address)
            d.set(address, value)
        for key in removals:
            d.remove(_addr(key))
        d.write(precision=precision)

    return step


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


def configs(*instances: BaseModel) -> Step:
    """Write pydantic case configs to disk via :func:`neofoam.io.write_configs`."""

    def step(case: CaseDir) -> None:
        write_configs(instances, case_dir=case.path)

    return step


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
