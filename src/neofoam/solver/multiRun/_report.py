# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun's coupling report: a line per coupling iteration, and ``coupling.csv``."""

import csv
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, TextIO

from neofoam.framework.coupling.loop._leader import CouplingIteration, Leader
from neofoam.framework.execution_observer import ExecutionObserver

REPORT_DIR = Path("postProcessing") / "multiRun"


@dataclass(frozen=True)
class CouplingRow:
    """An iteration of the coupling loop ``coupling`` (its leader's label) of ``regions``."""

    coupling: str
    regions: tuple[str, ...]
    time: Any
    iteration: int
    converged: bool
    residuals: dict[str, float]


def _number(value: float) -> str:
    """A residual as the log and the CSV write it."""
    return f"{value:.6e}"


def _time(value: Any) -> str:
    """A time as the log and the CSV write it; empty for none."""
    return "" if value is None else f"{float(value):.10g}"


def _yes_no(converged: bool) -> str:
    return "yes" if converged else "no"


def coupling_line(row: CouplingRow) -> str:
    """``row`` as a line of multiRun's output (stdout)."""
    changes = ", ".join(f"{name} {_number(row.residuals[name])}" for name in sorted(row.residuals))
    return (
        f"coupling {row.coupling}: time {_time(row.time)}, iteration {row.iteration}, "
        f"relative change {changes or 'n/a'}, converged {_yes_no(row.converged)}"
    )


class CouplingLog(ExecutionObserver):
    """Writes a line per coupling iteration to ``stream`` and keeps its row; thread safe.

    Every hook is also handed on to ``inner``, the observer installed before it.
    """

    def __init__(self, stream: TextIO, inner: Optional[ExecutionObserver]) -> None:
        self.rows: list[CouplingRow] = []
        self._stream = stream
        self._inner = inner or ExecutionObserver()
        self._lock = threading.Lock()

    def coupling_iterated(self, coupling: Leader, iteration: CouplingIteration) -> None:
        row = CouplingRow(
            coupling.label,
            coupling.group,
            iteration.time,
            iteration.iteration,
            iteration.converged,
            iteration.residuals,
        )
        with self._lock:
            self.rows.append(row)
            self._stream.write(coupling_line(row) + "\n")
            self._stream.flush()
        self._inner.coupling_iterated(coupling, iteration)


def _forward(name: str) -> Callable[..., None]:
    """A hook of :class:`CouplingLog` that hands its call on to the inner observer."""

    def hook(self: CouplingLog, *args: Any) -> None:
        getattr(self._inner, name)(*args)

    return hook


for _hook in [name for name in vars(ExecutionObserver) if not name.startswith("_")]:
    if _hook not in vars(CouplingLog):
        setattr(CouplingLog, _hook, _forward(_hook))


def write_coupling_csv(rows: Sequence[CouplingRow]) -> None:
    """The rows into ``postProcessing/multiRun/coupling.csv``, valued as the log writes them."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    names = sorted({name for row in rows for name in row.residuals})
    with (REPORT_DIR / "coupling.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["coupling", "time", "iteration", *names, "converged"])
        for row in rows:
            residuals = [
                _number(row.residuals[name]) if name in row.residuals else "" for name in names
            ]
            writer.writerow(
                [row.coupling, _time(row.time), row.iteration, *residuals, _yes_no(row.converged)]
            )
