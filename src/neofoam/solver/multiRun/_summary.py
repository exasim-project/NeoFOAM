# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's summary: per region its time, solves, coupling iterations and field ranges."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ._report import REPORT_DIR, CouplingRow

# OpenFOAM's and NeoN's line of a linear solve
_SOLVE = re.compile(r"Solving for \S+, Initial residual = .*?, No Iterations (\d+)")

Ranges = dict[str, dict[str, float]]


@dataclass(frozen=True)
class RegionReport:
    """What a region's run left: its solver, wall time, linear solves and field ranges."""

    solver: str
    wall_time: float
    solves: int
    linear_iterations: int
    fields: Ranges


def _host_values(field: Any) -> Optional[np.ndarray]:
    """A field's cell values on the host: of pybFoam, NeoN or numpy; ``None`` for others."""
    # the bindings' arrays take no dtype: converted first, cast after
    internal_field = getattr(field, "internalField", None)
    if internal_field is not None:
        return np.asarray(internal_field()).astype(float)
    internal_vector = getattr(field, "internal_vector", None)
    if internal_vector is not None:
        return np.asarray(internal_vector().copy_to_host()).astype(float)
    # only array-likes: np.asarray never returns on a dolfinx Function (a UFL sequence)
    if hasattr(field, "__array__"):
        return np.asarray(field).astype(float)
    return None


def _range(values: np.ndarray) -> dict[str, float]:
    """Min and max of ``values``; ``inf`` and ``-inf`` on no cells (a process's empty part)."""
    if values.size == 0:
        return {"min": float("inf"), "max": float("-inf")}
    return {"min": float(values.min()), "max": float(values.max())}


def field_ranges(fields: Mapping[str, Any]) -> Ranges:
    """The range of ``T`` and of the magnitude of ``U`` (``magU``), of those in ``fields``
    that have array values."""
    ranges = {}
    temperature = _host_values(fields["T"]) if "T" in fields else None
    if temperature is not None:
        ranges["T"] = _range(temperature)
    velocity = _host_values(fields["U"]) if "U" in fields else None
    if velocity is not None:
        ranges["magU"] = _range(np.linalg.norm(velocity.reshape(-1, 3), axis=1))
    return ranges


def merged_ranges(parts: Sequence[Ranges]) -> Ranges:
    """The ranges of a region from those of its processes, of every field any of them has."""
    names = dict.fromkeys(name for part in parts for name in part)
    return {
        name: {
            "min": min(part[name]["min"] for part in parts if name in part),
            "max": max(part[name]["max"] for part in parts if name in part),
        }
        for name in names
    }


def linear_solves(log: Path) -> tuple[int, int]:
    """The linear solves in the region log ``log`` and their iterations in all."""
    iterations = [int(match) for match in _SOLVE.findall(log.read_text(errors="replace"))]
    return len(iterations), sum(iterations)


def _steps(rows: Sequence[CouplingRow]) -> list[int]:
    """The iterations of each time step of one coupling loop's ``rows``, in order."""
    steps: list[int] = []
    for row in rows:
        if row.iteration == 1:
            steps.append(0)
        steps[-1] = row.iteration
    return steps


def coupling_iterations(rows: Sequence[CouplingRow], region: str) -> Optional[dict[str, Any]]:
    """The iterations per time step of the coupling loops of ``region``; ``None`` uncoupled."""
    loops = sorted({row.coupling for row in rows if region in row.regions})
    steps = [count for loop in loops for count in _steps([r for r in rows if r.coupling == loop])]
    if not steps:
        return None
    return {
        "steps": len(steps),
        "min": min(steps),
        "mean": sum(steps) / len(steps),
        "max": max(steps),
    }


def summary(
    reports: Mapping[str, RegionReport], rows: Sequence[CouplingRow], wall_time: float
) -> dict[str, Any]:
    """The run's summary, as ``summary.json`` holds it."""
    return {
        "wall_time_s": wall_time,
        "regions": {
            region: {
                "solver": report.solver,
                "wall_time_s": report.wall_time,
                "solves": report.solves,
                "linear_iterations": report.linear_iterations,
                "coupling_iterations": coupling_iterations(rows, region),
                "fields": report.fields,
            }
            for region, report in reports.items()
        },
    }


def write_summary(run: dict[str, Any]) -> None:
    """``run`` (:func:`summary`) into ``postProcessing/multiRun/summary.json``."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "summary.json").write_text(json.dumps(run, indent=2) + "\n")


_COLUMNS = (
    "region",
    "wall [s]",
    "solves",
    "lin. its",
    "coupling its/step",
    "T min",
    "T max",
    "|U| min",
    "|U| max",
)


def _cell(ranges: Ranges, name: str, end: str) -> str:
    """A field's ``end`` (min or max); ``-`` without the field."""
    return f"{ranges[name][end]:.6g}" if name in ranges else "-"


def _row(region: str, data: dict[str, Any]) -> list[str]:
    """A region's cells of the summary table."""
    its = data["coupling_iterations"]
    coupled = f"{its['min']} / {its['mean']:.1f} / {its['max']}" if its else "-"
    ranges = data["fields"]
    return [
        region,
        f"{data['wall_time_s']:.2f}",
        str(data["solves"]),
        str(data["linear_iterations"]),
        coupled,
        _cell(ranges, "T", "min"),
        _cell(ranges, "T", "max"),
        _cell(ranges, "magU", "min"),
        _cell(ranges, "magU", "max"),
    ]


def _aligned(rows: Sequence[Sequence[str]]) -> list[str]:
    """``rows`` as lines, two spaces apart: the first column left-aligned, the others right."""
    widths = [max(len(cell) for cell in column) for column in zip(*rows)]
    return [
        "  ".join(
            [
                row[0].ljust(widths[0]),
                *(cell.rjust(width) for cell, width in zip(row[1:], widths[1:])),
            ]
        )
        for row in rows
    ]


def summary_table(run: dict[str, Any]) -> str:
    """``run`` (:func:`summary`) as the table that ends multiRun's output (stdout)."""
    lines = [
        f"multiRun summary: {len(run['regions'])} regions in {run['wall_time_s']:.2f} s "
        "(coupling its/step: min / mean / max)",
        *_aligned([_COLUMNS, *(_row(region, data) for region, data in run["regions"].items())]),
    ]
    return "\n".join(lines)
