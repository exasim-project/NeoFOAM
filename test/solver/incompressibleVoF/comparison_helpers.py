# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Shared damBreak comparison harness: incompressibleVoF vs a native solver.

Both damBreak comparisons (MULES vs interFoam, isoAdvector vs interIsoFoam) run
the identical sequence — set up two copies of a damBreak tutorial, run the
Python solver in one and the native OpenFOAM solver in the other, then compare
the written fields — so the whole body lives here and
``test_damBreak_comparison.py`` is one parametrized test over the two.

``run_dambreak_regime`` is the same set-up/run pair for ``test_mules_regimes``
and ``test_cranknicolson_alpha_ddt``, which need (a) the case dictionaries
varied per run and (b) the two case directories left on disk for several
assertions instead of a single pass/fail, so it stops after the two runs and
lets the caller compare.
"""

import os
import subprocess
import sys
from pathlib import Path
from typing import Mapping, Optional, Union

import numpy as np
from pybFoam import dictionary

from neofoam.io import DictFile
from neofoam.solver.incompressibleVoF import run

# Re-use the comparison helpers from the sibling incompressibleFluid test
# package (``test/solver`` is a package, so a ``..`` relative import reaches it).
from ..incompressibleFluid.comparison_helpers import (
    FieldLimits,
    assert_fields_match,
    get_time_directories,
    read_internal_fields,
    setup_case,
)

# Disable OpenFOAM floating point exception trapping
os.environ["FOAM_SIGFPE"] = ""

#: ``alpha.water`` lies in [0, 1], so its limit is absolute.
LIMITS: FieldLimits = {
    "alpha.water": {"atol": 1e-8},
    "U": {"range": 1e-8},
    "p_rgh": {"range": 1e-8},
}

_REPO_ROOT = Path(__file__).parent.parent.parent.parent
_SOLVER_WORKER = Path(__file__).parent / "_mules_regime_worker.py"


def assert_water_volume_conserved(case: Path, context: str = "") -> None:
    """``sum(alpha.water * V)`` stays at its start value; 1e-6 relative (measured: 2e-7)."""
    result = subprocess.run(
        ["postProcess", "-func", "writeCellVolumes", "-case", str(case)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"writeCellVolumes failed: {result.stderr}"

    volumes = []
    for time in (get_time_directories(case)[0], get_time_directories(case)[-1]):
        fields = read_internal_fields(case, time, ["alpha.water", "V"])
        volumes.append(np.sum(fields["alpha.water"] * fields["V"]))
    np.testing.assert_allclose(
        volumes[1], volumes[0], rtol=1e-6, err_msg=f"{context} water volume changed"
    )


def run_dambreak_comparison(
    tutorial_name: str,
    native_solver: str,
    case_prefix: str,
    work_dir: Path,
    end_time: float = 0.05,
    write_interval: float = 0.05,
) -> None:
    """Run ``tutorials/<tutorial_name>`` with incompressibleVoF and with the
    native ``native_solver`` binary, then assert the fields match to ``LIMITS``
    and the water volume is conserved.

    ``case_prefix`` names the two scratch case directories under ``work_dir``
    (``<case_prefix>_incompressibleVoF`` / ``<case_prefix>_<native_solver>``);
    pass pytest's ``tmp_path`` so nothing is written into the repository.
    """
    repo_root = Path(__file__).parent.parent.parent.parent
    source_case = repo_root / "tutorials" / tutorial_name

    test_case_custom = work_dir / f"{case_prefix}_incompressibleVoF"
    test_case_native = work_dir / f"{case_prefix}_{native_solver}"

    # ------------------------------------------------------------------ #
    # Setup both cases (blockMesh + setFields)                            #
    # ------------------------------------------------------------------ #
    print("\n=== Setting up test cases ===")
    for test_case in (test_case_custom, test_case_native):
        setup_case(
            source_case,
            test_case,
            end_time,
            write_interval,
            run_setfields=True,
        )

    # ------------------------------------------------------------------ #
    # Run incompressibleVoF (advection scheme auto-detected from the      #
    # case's fvSolution)                                                  #
    # ------------------------------------------------------------------ #
    print("\n=== Running incompressibleVoF ===")
    original_dir = Path.cwd()
    os.chdir(test_case_custom)
    try:
        run(["incompressibleVoF"])
    finally:
        os.chdir(original_dir)

    # ------------------------------------------------------------------ #
    # Run the native solver                                               #
    # ------------------------------------------------------------------ #
    print(f"\n=== Running native {native_solver} ===")
    result = subprocess.run(
        [native_solver, "-case", str(test_case_native)],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, f"{native_solver} failed:\n{result.stderr}"

    # ------------------------------------------------------------------ #
    # Compare fields (same schemes, same adaptive-dt sequence)            #
    # ------------------------------------------------------------------ #
    assert_fields_match(test_case_custom, test_case_native, LIMITS)
    assert_water_volume_conserved(test_case_custom)

    print("\n=== Test PASSED: Results match within tolerance ===")


def write_dict_entries(
    dict_path: Path, sub_dict: str, entries: Mapping[str, Union[bool, float]]
) -> None:
    """Overwrite entries of one sub-dict of an OpenFOAM dictionary in place.

    Goes through pybFoam's own ``dictionary.read``/``set``/``write``, so the
    test never patches dictionary text (TEST_STYLE rule 3).
    """
    parsed = dictionary.read(str(dict_path))
    sub = parsed.subDict(sub_dict)
    for key, value in entries.items():
        sub.set(key, value)
    parsed.write(str(dict_path))


def write_alpha_controls(
    fv_solution_path: Path, alpha_controls: Mapping[str, Union[bool, float]]
) -> None:
    """Overwrite entries of the ``"alpha.water.*"`` solver dict in place.

    Goes through pybFoam's own ``dictionary.read``/``set``/``write`` — the
    OpenFOAM format's reader/writer — so the test never patches dictionary
    text (TEST_STYLE rule 3). ``subDict("alpha.water")`` resolves the real
    tutorial's regex key ``"alpha.water.*"`` and hands back a reference, so the
    mutations land in the parsed file that is written back out.
    """
    fv_solution = dictionary.read(str(fv_solution_path))
    alpha_dict = fv_solution.subDict("solvers").subDict("alpha.water")
    for key, value in alpha_controls.items():
        alpha_dict.set(key, value)
    fv_solution.write(str(fv_solution_path))


def write_ddt_schemes(fv_schemes_path: Path, entries: Mapping[str, str]) -> None:
    """Overwrite entries of ``system/fvSchemes``' ``ddtSchemes`` dict in place.

    Through :class:`neofoam.io.DictFile` — the OpenFOAM format's own
    reader/writer — so the test never patches dictionary text (TEST_STYLE
    rule 3). A scheme spec is two tokens (``CrankNicolson 0.5``); the writer
    emits the value verbatim, so it needs no checked-in fvSchemes variant.
    """
    dict_file = DictFile(fv_schemes_path)
    for key, value in entries.items():
        dict_file.set(("ddtSchemes", key), value)
    dict_file.write()


def run_dambreak_regime(
    alpha_controls: Mapping[str, Union[bool, float]],
    python_case: Path,
    native_case: Path,
    end_time: float = 0.05,
    write_interval: float = 0.05,
    ddt_schemes: Optional[Mapping[str, str]] = None,
    pimple_controls: Optional[Mapping[str, Union[bool, float]]] = None,
) -> None:
    """Set up ``tutorials/damBreak`` twice with ``alpha_controls`` applied, run both.

    ``python_case`` is run with incompressibleVoF **in a subprocess** (one
    ``Foam::Time`` per process — several regimes run in one pytest session),
    ``native_case`` with the native ``interFoam`` binary. Both directories are
    left on disk for the caller to compare.

    ``ddt_schemes`` overwrites entries of the tutorial's ``ddtSchemes`` dict and
    ``pimple_controls`` entries of its ``PIMPLE`` dict.
    """
    for case in (python_case, native_case):
        setup_case(
            _REPO_ROOT / "tutorials" / "damBreak",
            case,
            end_time,
            write_interval,
            run_setfields=True,
        )
        if ddt_schemes:
            write_ddt_schemes(case / "system" / "fvSchemes", ddt_schemes)
        write_alpha_controls(case / "system" / "fvSolution", alpha_controls)
        if pimple_controls:
            write_dict_entries(case / "system" / "fvSolution", "PIMPLE", pimple_controls)

    custom = subprocess.run(
        [sys.executable, str(_SOLVER_WORKER), str(python_case)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert custom.returncode == 0, (
        f"incompressibleVoF failed for {dict(alpha_controls)}:\n"
        f"{custom.stdout[-4000:]}\n{custom.stderr[-4000:]}"
    )

    native = subprocess.run(
        ["interFoam", "-case", str(native_case)],
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert native.returncode == 0, (
        f"interFoam failed for {dict(alpha_controls)}:\n{native.stderr[-4000:]}"
    )
