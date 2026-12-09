# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Shared helpers for incompressibleFluid solver comparison tests.

Ported from ``feat/python_solvers`` to support the minimal incompressibleFluid
port. Provides case setup, field loading via pybFoam, and field-level numerical
comparison. OpenFOAM/pybFoam are treated as always available.

Field reads run in an **isolated subprocess** (``pyfoam_field_reader.py``):
constructing ``Foam::Time`` more than once per process corrupts OpenFOAM's
global state — an in-process second read silently returns the *previous*
case's fields, which made every comparison a false pass.
"""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from foamlib import FoamFile

from neofoam.solver.incompressibleFluid import run

from .._run_case import cwd

_FIELD_READER = Path(__file__).parent.parent / "pyfoam_field_reader.py"

#: The two incompressible solvers the comparison suites run on the same case.
SOLVERS = ("incompressibleFluid", "incompressibleFluidNeoN")

#: Ginkgo config for the NeoN pressure solves: CG preconditioned by one V-cycle of Pgm
#: algebraic multigrid with Jacobi-Richardson smoothers. The case's own p/p_rgh solvers
#: do not work on NeoN: DIC maps to Ginkgo's incomplete Cholesky, which takes the square
#: root of the negative diagonal of the OpenFOAM-signed pressure matrix (SIGFPE, or NaN
#: fields with FPE trapping off), and the GAMG mapping smooths with CG sweeps, a
#: preconditioner that changes every application, so the outer CG stalls at its
#: iteration cap. The case's tolerance and relTol still set when the solve stops.
NEON_PRESSURE_AMG = (
    Path(__file__).parent / "cases" / "neonPressureAmg" / "system" / "gko" / "pressure-amg.json"
)
_PRESSURE_SOLVES = ("p", "pFinal", "p_rgh", "p_rghFinal")

_NEON_DRIVER = (
    "from neofoam.solver.incompressibleFluidNeoN import run; run(['incompressibleFluidNeoN'])"
)


#: Absolute residual every linear solve converges to under :func:`converge_linear_solves`.
CONVERGED_TOLERANCE = 1e-12


def converge_linear_solves(case_dir: Path, tolerance: float = CONVERGED_TOLERANCE) -> None:
    """Make every solver entry of ``case_dir``'s fvSolution, Final ones included, converge.

    Sets ``relTol 0`` and ``tolerance`` on each entry, so the solves end at the same
    converged iterate whichever linear solver runs them: a round-off comparison of two
    solvers with different linear solvers then measures the discretisation alone. Apply
    it to every run of a comparison, the OpenFOAM reference included.
    """
    fv_solution = FoamFile(case_dir / "system" / "fvSolution")
    for name in list(fv_solution["solvers"].keys()):
        fv_solution["solvers", name, "relTol"] = 0
        fv_solution["solvers", name, "tolerance"] = tolerance


def use_linear_solver(solver: str, case_dir: Path, ginkgo_config: Optional[Path]) -> None:
    """Point the NeoN run's p/p_rgh solves of ``case_dir`` at ``ginkgo_config``.

    Edits only the case copy's ``system/fvSolution``, and only for incompressibleFluidNeoN
    with a config given: the reference solvers keep the case's own solver settings.
    """
    if solver != "incompressibleFluidNeoN" or ginkgo_config is None:
        return
    # configFile must be one OpenFOAM word, which cannot hold a '/': keep it in the case root.
    config_file = ginkgo_config.name
    shutil.copyfile(ginkgo_config, case_dir / config_file)
    fv_solution = FoamFile(case_dir / "system" / "fvSolution")
    for name in _PRESSURE_SOLVES:
        if ("solvers", name) not in fv_solution:
            continue
        block = fv_solution["solvers", name]
        fv_solution["solvers", name] = {
            "solver": "Ginkgo",
            "configFile": config_file,
            "l1ScaledResidual": True,
            **{key: block[key] for key in ("tolerance", "relTol", "maxIter") if key in block},
        }


def run_solver(
    solver: str,
    case_dir: Path,
    log_file: Optional[Path] = None,
    ginkgo_config: Optional[Path] = None,
) -> None:
    """Run ``solver`` (one of :data:`SOLVERS`) in ``case_dir``; stdout to ``log_file`` if given.

    ``ginkgo_config`` (e.g. :data:`NEON_PRESSURE_AMG`) replaces the pressure solver of
    the NeoN run only, see :func:`use_linear_solver`.

    incompressibleFluid runs in this process, as these suites always ran it. The NeoN
    port runs in a subprocess: Kokkos initialises once per process and NeoN keeps
    per-process state that a second run in one interpreter does not survive. The
    subprocess inherits this environment, ``FOAM_SIGFPE`` included, so both solvers
    run under the same floating-point trapping.
    """
    use_linear_solver(solver, case_dir, ginkgo_config)
    if solver == "incompressibleFluid":
        with cwd(case_dir):
            run([solver], log_file=log_file)
        return
    assert solver == "incompressibleFluidNeoN", f"unknown solver {solver}"
    with open(log_file or os.devnull, "w") as log:
        result = subprocess.run(
            [sys.executable, "-c", _NEON_DRIVER],
            cwd=case_dir,
            stdout=log,
            stderr=subprocess.PIPE,
            text=True,
            timeout=1800,
        )
    assert result.returncode == 0, (
        f"{solver} failed in {case_dir} (rc={result.returncode}):\n{result.stderr[-3000:]}"
    )


def read_internal_fields(
    case_dir: Path, time_dir: Path, field_names: List[str]
) -> Dict[str, np.ndarray]:
    """Read vol*Field internal fields from ``time_dir`` of a case.

    One fresh interpreter per call — exactly one ``Foam::Time`` per process.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        result = subprocess.run(
            [
                sys.executable,
                str(_FIELD_READER),
                str(case_dir),
                str(time_dir),
                str(out_dir),
                *field_names,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, (
            f"field reader failed for {case_dir}:\n{result.stdout}\n{result.stderr}"
        )
        return {name: np.load(out_dir / f"{name}.npy") for name in field_names}


def compare_fields_numerically(
    values1: np.ndarray,
    values2: np.ndarray,
    field_name: str,
    rtol: float = 1e-10,
    atol: float = 1e-15,
) -> Tuple[bool, float, float]:
    """Compare two internal fields elementwise; (match, max_abs_diff, max_rel_diff)."""
    if values1.shape != values2.shape:
        print(f"  {field_name}: shape mismatch {values1.shape} vs {values2.shape}")
        return False, float("inf"), float("inf")

    abs_diff = np.abs(values1 - values2)
    max_abs_diff = float(np.max(abs_diff))
    max_val = float(np.max(np.abs(values1)))
    rel_diff = max_abs_diff / (max_val + 1e-15) if max_val > 0 else max_abs_diff

    match = bool(np.allclose(values1, values2, rtol=rtol, atol=atol))
    marker = "OK" if match else "FAIL"
    print(f"  {field_name}: {marker} max abs={max_abs_diff:.2e}, max rel={rel_diff:.2e}")
    return match, max_abs_diff, rel_diff


def relative_l2_error(result: np.ndarray, reference: np.ndarray) -> float:
    """Relative L2 difference ``||result - reference||_2 / ||reference||_2``.

    Taken over every cell and, for a vector or tensor field, every component.
    """
    assert result.shape == reference.shape, f"shape {result.shape} vs {reference.shape}"
    return float(np.linalg.norm(result - reference) / np.linalg.norm(reference))


def setup_case(
    source_case: Path,
    test_case: Path,
    end_time: float = 0.01,
    write_interval: float = 0.01,
    run_setfields: bool = False,
    write_precision: int | None = None,
) -> None:
    """Copy a tutorial case, restore ``0/``, run blockMesh, override timings.

    ``run_setfields=True`` invokes ``setFields`` after blockMesh — needed
    by cases like hotRoom that initialize a temperature blob via
    ``system/setFieldsDict``. ``write_precision`` overrides the case's
    ``writePrecision`` (left as is when ``None``).
    """
    if test_case.exists():
        shutil.rmtree(test_case)
    test_case.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source_case, test_case)

    orig_dir = test_case / "0.orig"
    zero_dir = test_case / "0"
    if orig_dir.exists():
        if zero_dir.exists():
            shutil.rmtree(zero_dir)
        shutil.copytree(orig_dir, zero_dir)

    result = subprocess.run(
        ["blockMesh", "-case", str(test_case)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, f"blockMesh failed: {result.stderr}"

    if run_setfields:
        result = subprocess.run(
            ["setFields", "-case", str(test_case)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, f"setFields failed: {result.stderr}"

    control_dict = test_case / "system" / "controlDict"
    lines = control_dict.read_text().split("\n")
    new_lines: List[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("endTime"):
            new_lines.append(f"endTime         {end_time};")
        elif stripped.startswith("writeControl"):
            new_lines.append("writeControl    adjustable;")
        elif stripped.startswith("writeInterval"):
            new_lines.append(f"writeInterval   {write_interval};")
        elif stripped.startswith("writePrecision") and write_precision is not None:
            new_lines.append(f"writePrecision  {write_precision};")
        else:
            new_lines.append(line)
    control_dict.write_text("\n".join(new_lines))


def get_time_directories(case_dir: Path) -> List[Path]:
    """Return time directories in a case, sorted by numeric time value."""
    return sorted(
        [
            d
            for d in case_dir.iterdir()
            if d.is_dir() and d.name.replace(".", "").replace("-", "").isdigit()
        ],
        key=lambda x: float(x.name),
    )


def compare_solver_fields(
    test_case_custom: Path,
    test_case_native: Path,
    fields_to_compare: List[Tuple[str, str]],
    rtol: float = 1e-10,
    atol: float = 1e-15,
    atol_peak_scale: Optional[float] = None,
) -> Tuple[bool, List[str], dict[str, Tuple[float, float]]]:
    """Compare each named field between two cases at their final time directory.

    ``atol_peak_scale`` replaces ``atol`` per field by ``atol_peak_scale * peak|native|``,
    so near-zero cells are judged against the field's own magnitude.
    """
    time_dirs_custom = get_time_directories(test_case_custom)
    time_dirs_native = get_time_directories(test_case_native)

    assert len(time_dirs_custom) >= 2, "Custom solver: no output time directories"
    assert len(time_dirs_native) >= 2, "Native solver: no output time directories"

    final_custom = time_dirs_custom[-1]
    final_native = time_dirs_native[-1]

    all_match = True
    failed_fields: List[str] = []
    failed_details: dict[str, Tuple[float, float]] = {}

    for field_name, _field_type in fields_to_compare:
        field_path_custom = final_custom / field_name
        field_path_native = final_native / field_name
        assert field_path_custom.exists(), (
            f"Field '{field_name}' not found in custom solver output: {field_path_custom}"
        )
        assert field_path_native.exists(), (
            f"Field '{field_name}' not found in native solver output: {field_path_native}"
        )

    field_names = [name for name, _ in fields_to_compare]
    custom_fields = read_internal_fields(test_case_custom, final_custom, field_names)
    native_fields = read_internal_fields(test_case_native, final_native, field_names)

    for field_name, field_type in fields_to_compare:
        print(f"\nComparing {field_name} ({field_type})...")
        field_atol = atol
        if atol_peak_scale is not None:
            field_atol = atol_peak_scale * float(np.max(np.abs(native_fields[field_name])))
        match, max_abs_diff, max_rel_diff = compare_fields_numerically(
            custom_fields[field_name],
            native_fields[field_name],
            field_name,
            rtol=rtol,
            atol=field_atol,
        )
        if not match:
            all_match = False
            failed_fields.append(field_name)
            failed_details[field_name] = (max_abs_diff, max_rel_diff)

    return all_match, failed_fields, failed_details
