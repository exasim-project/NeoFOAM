# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Shared helpers for incompressibleFluid solver comparison tests.

Ported from ``feat/python_solvers`` to support the minimal incompressibleFluid
port. Provides case setup, field loading via pybFoam, and field-level numerical
comparison. OpenFOAM/pybFoam are treated as always available.

Field reads go through ``CaseDir.read_field``, which stages each case's time
folder and reads it on a ``Foam::Time`` of its own.
"""

import shutil
from pathlib import Path
from typing import Dict, List, Literal, Mapping, Optional

import numpy as np
import pybFoam as pyf
from _helpers import run, tool

from neofoam.io import DictFile
from neofoam.tooling.casebuild import CaseDir, block_mesh, open_fields, write

#: Two subdomains so the parallel tests run on a CI runner with only two cores.
#: ``simple (2 1 1)`` splits along x and is geometry-agnostic, so the one step serves
#: the cavity and hotRoom cases alike.
DECOMPOSE_IN_TWO = write(
    "system/decomposeParDict",
    {"numberOfSubdomains": 2, "method": "simple", "coeffs": {"n": "(2 1 1)"}},
)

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

#: Limits per field name; :func:`assert_fields_match` defines the metrics.
FieldLimits = Mapping[str, Mapping[Literal["atol", "rtol", "range", "l2"], float]]

#: Absolute residual every linear solve converges to under :func:`converge_linear_solves`.
CONVERGED_TOLERANCE = 1e-12


def _solver_keys(fv_solution: Path) -> List[str]:
    """The keys in the ``solvers`` of ``fv_solution``, a regex key quoted as DictFile needs it."""
    keys = pyf.dictionary.read(str(fv_solution)).subDict("solvers").keys()
    return [key if isinstance(key, str) else f'"{key}"' for key in keys]


def converge_linear_solves(case_dir: Path, tolerance: float = CONVERGED_TOLERANCE) -> None:
    """Make every solver entry of ``case_dir``'s fvSolution, Final ones included, converge.

    Sets ``relTol 0`` and ``tolerance`` on each entry, so the solves end at the same
    converged iterate whichever linear solver runs them: a round-off comparison of two
    solvers with different linear solvers then measures the discretisation alone. Apply
    it to every run of a comparison, the OpenFOAM reference included.
    """
    path = case_dir / "system" / "fvSolution"
    fv_solution = DictFile(path)
    for name in _solver_keys(path):
        fv_solution.set(("solvers", name, "relTol"), 0)
        fv_solution.set(("solvers", name, "tolerance"), tolerance)
    fv_solution.write()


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
    path = case_dir / "system" / "fvSolution"
    fv_solution = DictFile(path)
    for name in set(_PRESSURE_SOLVES) & set(_solver_keys(path)):
        block = fv_solution.subDict(("solvers", name))
        limits = {"tolerance": float, "relTol": float, "maxIter": int}
        entry = {
            "solver": "Ginkgo",
            "configFile": config_file,
            "l1ScaledResidual": True,
            **{key: block.get[typ](key) for key, typ in limits.items() if block.found(key)},
        }
        fv_solution.set(("solvers", name), entry)
    fv_solution.write()


def read_internal_fields(
    case_dir: Path, time_dir: Path, field_names: List[str]
) -> Dict[str, np.ndarray]:
    """Read vol*Field internal fields from ``time_dir``, a time directory of *case_dir*.

    Read all requested fields on one mesh and return their copied values.
    """
    if not field_names:
        return {}
    with open_fields(CaseDir(case_dir), time=time_dir.name) as fields:
        return {name: fields[name] for name in field_names}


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
    write_precision: int = 16,
) -> None:
    """Copy a tutorial case, restore ``0/``, run blockMesh, override timings.

    ``run_setfields=True`` invokes ``setFields`` after blockMesh — needed
    by cases like hotRoom that initialize a temperature blob via
    ``system/setFieldsDict``. ``write_precision`` replaces the case's
    ``writePrecision``: 16 digits, double precision, by default.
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

    block_mesh()(CaseDir(test_case))
    if run_setfields:
        run(CaseDir(test_case), tool("setFields"))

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
        elif stripped.startswith("writePrecision"):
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


def assert_fields_match(
    case: Path, reference_case: Path, limits: FieldLimits, context: str = ""
) -> None:
    """Hold each field, at the last time of both cases, to every limit given for it.

    With ``d = |case - reference|``:

    * ``atol``: ``d <= atol`` in every cell
    * ``rtol``: ``d <= rtol * |reference|`` in every cell
    * ``range``: ``d <= range * (max - min of the reference)`` in every cell
    * ``l2``: ``||d|| <= l2 * ||reference||`` over the whole field
    """
    times = get_time_directories(case)
    reference_times = get_time_directories(reference_case)
    assert len(times) >= 2, f"{case}: no output time directories"
    assert len(reference_times) >= 2, f"{reference_case}: no output time directories"
    assert times[-1].name == reference_times[-1].name, (
        f"{context} times: {times[-1].name} and {reference_times[-1].name}"
    )

    values = read_internal_fields(case, times[-1], list(limits))
    references = read_internal_fields(reference_case, reference_times[-1], list(limits))

    for name, field_limits in limits.items():
        value, reference = values[name], references[name]
        for metric, limit in field_limits.items():
            message = f"{context} {name}: {metric} limit {limit:g}"
            if metric == "l2":
                assert relative_l2_error(value, reference) <= limit, message
                continue
            rtol = limit if metric == "rtol" else 0.0
            atol = {"atol": limit, "rtol": 0.0, "range": limit * np.ptp(reference)}[metric]
            np.testing.assert_allclose(
                value, reference, rtol=rtol, atol=atol, equal_nan=False, err_msg=message
            )
