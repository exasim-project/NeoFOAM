# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The per-field ``system/fvSolution`` entries of a NeoN run, under their literal names."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

from neofoam import neofoam_bindings as nfb
from neofoam.foam import fvSolution
from neofoam.io import collect_config_classes, section_keys, to_neon

__all__ = ["declared_solvers", "fv_solution_entries", "fv_solution_slices", "fill_fv_solution"]


def fv_solution_slices(sources: Iterable[Any]) -> list[type[fvSolution]]:
    """The ``fvSolution`` slices that the model specs or runtimes in ``sources`` declare.

    Use it to collect the slices of the models a run has selected, for
    :func:`fill_fv_solution` and :func:`declared_solvers`.

    Example::

        slices = fv_solution_slices([pressure_model, turbulence_spec])
    """
    return [
        cls
        for cls in collect_config_classes(sources)
        if isinstance(cls, type) and issubclass(cls, fvSolution)
    ]


def declared_solvers(slices: Iterable[type[fvSolution]]) -> list[str]:
    """Every ``solvers`` entry the slices declare, each once, ``Final`` companions included.

    Example::

        declared_solvers([PimpleNeoNFvSolution])  # ["U", "UFinal", "p", "pFinal"]
    """
    return list(dict.fromkeys(name for cls in slices for name in cls.declared_solvers()))


def _typed(value: Any) -> Any:
    """A text leaf as the label, scalar or word the OpenFOAM-to-NeoN conversion makes of it."""
    if isinstance(value, dict):
        return {key: _typed(item) for key, item in value.items()}
    if not isinstance(value, str):
        return value
    for parse in (int, float):
        try:
            return parse(value)
        except ValueError:
            continue
    return value


def _require_solvers(cls: type[fvSolution], solvers: dict[str, Any], case_dir: Path) -> None:
    """Raise for the first required entry of ``cls`` no key of the file covers."""
    for name in cls.required_solvers():
        if name not in solvers:
            path = case_dir / "system" / "fvSolution"
            raise nfb.FvSolutionKeyNotFound(
                f"No entry for field '{name}' in system/fvSolution/solvers; "
                f"available keys: {', '.join(section_keys(path, 'solvers'))}"
            )


def _slice_entries(cls: type[fvSolution], case_dir: Path) -> dict[str, Any]:
    """The entries one slice resolves: its ``solvers``, ``relaxationFactors`` and residuals."""
    # Unvalidated: the backend judges a block, and a missing one raises below naming its keys.
    loaded = cls.load(case_dir=case_dir, validate=False)
    solvers = loaded.solvers or {}
    _require_solvers(cls, solvers, case_dir)
    entries: dict[str, Any] = {"solvers": solvers}
    if loaded.relaxationFactors:
        entries["relaxationFactors"] = loaded.relaxationFactors
    residuals = (getattr(loaded, "PIMPLE", None) or {}).get("residualControl")
    if residuals:
        entries["PIMPLE"] = {"residualControl": residuals}
    return entries


def _merged(into: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """``into`` with ``values`` merged in, sub-dictionary by sub-dictionary."""
    for key, value in values.items():
        if isinstance(value, dict) and isinstance(into.get(key), dict):
            _merged(into[key], value)
        else:
            into[key] = value
    return into


def fv_solution_entries(slices: Iterable[type[fvSolution]], case_dir: Path) -> dict[str, Any]:
    """The ``fvSolution`` entries the slices resolve, every key literal, as plain values.

    The slices load through pybFoam, so a field a regex key covers (``"(U|k)"``) comes
    back under its own name; a pattern key never does. Covers ``solvers``,
    ``relaxationFactors`` and ``PIMPLE.residualControl``. A required ``solvers`` entry
    no key covers raises ``FvSolutionKeyNotFound`` naming the keys the file holds.
    Reads the case on each call.

    Example::

        entries = fv_solution_entries([PimpleNeoNFvSolution], Path("."))
        entries["solvers"]["U"]  # the block "(U|k|epsilon)" gives U
    """
    entries: dict[str, Any] = {}
    for cls in slices:
        _merged(entries, _slice_entries(cls, case_dir))
    typed: dict[str, Any] = _typed(entries)
    return typed


def _section(target: Any, path: tuple[str, ...]) -> Any:
    """The sub-dictionary of ``target`` at ``path``, created where it is missing."""
    for key in path:
        if not target.contains(key):
            target.insert_dict(key, type(target)())
        target = target.subDict(key)
    return target


def _at(values: dict[str, Any], path: tuple[str, ...]) -> dict[str, Any]:
    """The entries of ``values`` at ``path``; none where it is missing."""
    for key in path:
        values = values.get(key, {})
    return values


#: Where the per-field entries live; each entry replaces the one the runtime converted.
_SECTIONS = (
    ("solvers",),
    ("relaxationFactors", "equations"),
    ("relaxationFactors", "fields"),
    ("PIMPLE", "residualControl"),
)


def fill_fv_solution(fv_solution: Any, slices: Iterable[type[fvSolution]], case_dir: Path) -> None:
    """Write the entries of :func:`fv_solution_entries` into a NeoN ``fvSolution``, in place.

    Call it once at NeoN solver start, before the solver settings are mapped: NeoN
    looks a field up by its literal name only. Entries no slice declares stay as
    the runtime converted them. Not thread-safe: it mutates ``fv_solution``.

    Example::

        fill_fv_solution(rt.fv_solution_dict, slices, Path("."))
    """
    entries = fv_solution_entries(slices, case_dir)
    for path in _SECTIONS:
        fields = _at(entries, path)
        if fields:
            to_neon(fields, _section(fv_solution, path))
