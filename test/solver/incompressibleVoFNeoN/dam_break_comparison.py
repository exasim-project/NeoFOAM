# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""incompressibleVoFNeoN against a native solver on a damBreak tutorial, by relative L2 norm.

The NeoN solver cannot match interFoam to round-off (its linear solvers stop at other
iterates), so every common write time is compared field by field against a ceiling on
``|subject - native| / |native|``. The subject runs in a subprocess from the case
directory: Kokkos and ``Foam::Time`` initialise once per process.
"""

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Optional

import numpy as np

from neofoam.io import DictFile

from ..incompressibleFluid.comparison_helpers import (
    get_time_directories,
    read_internal_fields,
    relative_l2_error,
    setup_case,
)

_TUTORIALS = Path(__file__).parents[3] / "tutorials"


@dataclass(frozen=True)
class SubjectSolver:
    """A Python solver compared against the native one by relative L2 norm.

    ``command`` runs from the case directory in its own process (one
    ``Foam::Time`` and Kokkos runtime each); ``prepare_case`` edits each staged
    case before either solver runs; ``rel_l2_ceilings`` maps a compared field
    name to the largest relative L2 difference ``|subject - native|/|native|``
    accepted at any write time; ``inspect_cases``, if set, is called with the subject
    and the native case after both runs (logs in ``log.<solver>``).
    """

    name: str
    command: list[str]
    prepare_case: Callable[[Path], None]
    rel_l2_ceilings: Mapping[str, float]
    inspect_cases: Optional[Callable[[Path, Path], None]] = None


def _run(command: list[str], case: Path, name: str) -> None:
    """Run ``command`` in ``case``, its log in ``<case>/log.<name>``."""
    log_path = case / f"log.{name}"
    with log_path.open("w") as log:
        completed = subprocess.run(
            command, cwd=case, stdout=log, stderr=subprocess.STDOUT, timeout=1200
        )
    assert completed.returncode == 0, f"{name} failed in {case}:\n{log_path.read_text()[-4000:]}"


def _assert_rel_l2(
    subject_case: Path, native_case: Path, subject: SubjectSolver, end_time: float
) -> dict[float, dict[str, float]]:
    """relL2 of every compared field at every write time (time 0 excluded).

    Both cases must have written the same times, the last one ``end_time``; a NaN relL2
    exceeds every ceiling.
    """
    native_times = {float(d.name): d for d in get_time_directories(native_case)}
    subject_times = {float(d.name): d for d in get_time_directories(subject_case)}
    assert sorted(subject_times) == sorted(native_times), (
        f"{subject.name} wrote {sorted(subject_times)}, the native solver {sorted(native_times)}"
    )
    assert np.isclose(max(native_times), end_time, rtol=1e-12, atol=0), (
        f"the last write time is {max(native_times)}, not the end time {end_time}"
    )

    names = list(subject.rel_l2_ceilings)
    measured: dict[float, dict[str, float]] = {}
    for time in sorted(time for time in native_times if time > 0):
        ours = read_internal_fields(subject_case, subject_times[time], names)
        theirs = read_internal_fields(native_case, native_times[time], names)
        measured[time] = {name: relative_l2_error(ours[name], theirs[name]) for name in names}
        print(f"t = {time}: " + ", ".join(f"{n} {v:.3e}" for n, v in measured[time].items()))

    exceeded = [
        f"{name} at t={time}: {values[name]:.3e} > {subject.rel_l2_ceilings[name]:.1e}"
        for time, values in measured.items()
        for name in names
        if not values[name] <= subject.rel_l2_ceilings[name]
    ]
    assert not exceeded, f"{subject.name} vs native relL2 above ceiling: " + "; ".join(exceeded)
    return measured


def run_dambreak_comparison(
    tutorial_name: str,
    native_solver: str,
    work_dir: Path,
    times: tuple[float, float],
    subject: SubjectSolver,
) -> dict[float, dict[str, float]]:
    """Run ``tutorials/<tutorial_name>`` with ``subject`` and with ``native_solver``.

    Both cases are the tutorial after blockMesh and setFields, edited by
    ``subject.prepare_case``; every common write time is held to
    ``subject.rel_l2_ceilings`` and the measured ``{time: {field: relL2}}`` returned.
    ``times`` is ``(end_time, write_interval)``. The two cases are ``work_dir/<subject>``
    and ``work_dir/<native_solver>``; pass a directory under pytest's ``tmp_path``.

    Example::

        run_dambreak_comparison("damBreak", "interFoam", tmp_path / "run", (0.05, 0.01), subject)
    """
    end_time, write_interval = times
    subject_case = work_dir / subject.name
    native_case = work_dir / native_solver
    for case in (subject_case, native_case):
        setup_case(_TUTORIALS / tutorial_name, case, end_time, write_interval, run_setfields=True)
        subject.prepare_case(case)

    _run(subject.command, subject_case, subject.name)
    _run([native_solver, "-case", str(native_case)], native_case, native_solver)
    if subject.inspect_cases is not None:
        subject.inspect_cases(subject_case, native_case)
    return _assert_rel_l2(subject_case, native_case, subject, end_time)


# The atmosphere patch types NeoN and OpenFOAM evaluate identically: p_rgh fixedValue 0
# (NeoN's context-free totalPressure) and U zeroGradient (NeoN's
# pressureInletOutletVelocity).
_COMMON_ATMOSPHERE = {
    "p_rgh": {"type": "fixedValue", "value": "uniform 0"},
    "U": {"type": "zeroGradient"},
}


def set_common_atmosphere(case: Path) -> None:
    """Give damBreak's ``atmosphere`` patch the types NeoN and OpenFOAM evaluate alike."""
    for field_name, patch in _COMMON_ATMOSPHERE.items():
        field_file = DictFile(case / "0" / field_name)
        field_file.set(("boundaryField", "atmosphere"), patch)
        field_file.write()
