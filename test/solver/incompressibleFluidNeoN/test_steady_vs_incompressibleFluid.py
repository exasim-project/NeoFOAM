# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Steady-state (SIMPLE) turbulence + wall-function comparison on pitzDaily.

Runs the framework ``incompressibleFluidNeoN`` solver — whose turbulence is the
pure-Python NeoN ModelSpec family with wall functions — and the trusted pybFoam
``incompressibleFluid`` solver (native OpenFOAM turbulence) on identical
copies of one case, then compares the final internal fields cell-by-cell.
Parameterised over three models (each with its own ``turbulenceProperties`` and
wall-function ``0/`` fields, patched in by ``MODEL_STEPS``):

* **kEpsilon** — epsilon / kqR / nutk wall functions,
* **kOmegaSST** — omega / kqR / nutk wall functions,
* **SpalartAllmaras** — nutUSpalding (nuTilda fixedValue 0 at walls).

The case is the ``PITZ_DAILY`` template adapted by ``_steady`` to schemes both
backends discretise identically (``steadyState`` ddt, ``Gauss upwind``
divergence, uncorrected laplacians/snGrad) and to the steady ``system/fvSolution``
it patches in (``STEADY_FV_SOLUTION``): literal solver keys at tight tolerance with
the standard steady relaxation set — steady SIMPLE diverges without under-relaxation.

Two comparisons with different discriminating power:

1. **2 iterations (per-step parity)** — the sharp discretisation check. U/p are
   machine precision for every model (~1e-12); kEpsilon/SpalartAllmaras are
   machine precision throughout. Every wall-treatment bug found while porting
   (BINOMIAL-vs-STEPWISE blender, nutk viscous-sublayer floor, stale nut
   boundaries, missing cell pin, the kOmegaSST production-cap ordering, the
   nutUSpalding tolerance) failed this at >=1e-3.
2. **500 iterations (converged, ~2 min/solver)** — the fixed point itself.
   kEpsilon contracts to machine precision; the stiffer wall functions
   (SpalartAllmaras, and especially kOmegaSST with its ~1e5 omega pin) contract
   the *same* fixed point far more slowly, so their bounds are peak-relative.
   See ``MODELS`` and report/steady-turbulence-wall-functions.md.

A third test pins the reference itself: ``incompressibleFluid`` (SIMPLE) against
the native ``simpleFoam`` binary after 50 iterations: per-field relative L2
difference at most ``1e-10``. Not zero, because pybFoam is built with FMA on
an ``x86-64-v3`` toolchain and the prebuilt OpenFOAM is not; that round-off is at
most 9.3e-12, while a 1e-6 relative change to the U relaxation factor or ``nu``
gives 6.5e-8 or more. A pointwise bound fails in near-zero cells.

A fourth covers the *SIMPLEC* branch (``consistent yes``): the same case with the
SIMPLEC ``system/fvSolution`` (``SIMPLEC_FV_SOLUTION``) on both solvers, again at two
iterations. Both backends then take the consistent path (rAtU, the phiHbyA and
HbyA corrections, the rAtU velocity corrector) instead of plain SIMPLE.

Process hygiene follows the established comparison tests: each solver runs in
its own subprocess (NeoN/Kokkos per-process global state), and each
field is read back from the corresponding run directory.

``pytest.approx`` takes ``max(rtol * |reference|, atol)`` per cell, which is never
looser than the ``rtol + atol`` sum of the ``allclose`` it replaced.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _helpers import run as run_case
from _helpers import solver
from _solver_cases import solve_fluid_case, solve_neon_case
from _templates import PITZ_DAILY

from neofoam.fields.bc import FixedValueBC, WallFunctionBC
from neofoam.tooling.casebuild import (
    CaseDir,
    Pipeline,
    Step,
    block_mesh,
    empty,
    field,
    patch,
    write,
)
from solver.incompressibleFluid.comparison_helpers import relative_l2_error
from solver.incompressibleFluidNeoN._peak_scaled import assert_fields_match_to_peak

# Relative L2 bound of the reference against native simpleFoam (module docstring).
_NATIVE_REL_L2_TOL = 1e-10
# kEpsilon round-off bound of the regex-relaxation and SIMPLEC checks, as in ``MODELS``.
RTOL = 1e-8
ATOL_SCALE = 1e-10  # atol = ATOL_SCALE * peak |reference field|

# Per-model comparison spec:
#     (fields, (rtol, atol_scale)_roundoff, (rtol, atol_scale)_converged)
# with atol = atol_scale * peak|reference field|. U/p always, plus the transport
# unknowns + eddy viscosity the closure owns. Each model patches in its own
# turbulenceProperties + wall-function 0/ fields (``MODEL_STEPS``).
#
# Per-step (2-iteration) parity is the sharp discretization check and is
# machine-precision for every model's momentum/pressure fields (U/p ~1e-12);
# kEpsilon/SpalartAllmaras are machine-precision throughout, while kOmegaSST's
# near-wall omega/k carry ~1e-6 (see below).
#
# At convergence (500 iterations) the *stiffer* wall functions have not fully
# contracted within the CI iteration budget: SpalartAllmaras (iterative
# Spalding nut) and especially kOmegaSST (omega pinned to ~1e5, ~100x stiffer
# than epsilon's ~1e3) inject per-step round-off that the SIMPLE loop contracts
# only slowly — the same fixed point (kOmegaSST k tightens ~10x from 30 to 500
# iterations), not a different one. Their converged bounds are therefore a
# peak-relative "agree to <=0.1% of peak" check rather than machine precision.
# See report/steady-turbulence-wall-functions.md ("convergence rate").
MODELS = {
    "kEpsilon": (("U", "p", "k", "epsilon", "nut"), (1e-8, 1e-10), (1e-8, 1e-10)),
    "SpalartAllmaras": (("U", "p", "nuTilda", "nut"), (1e-8, 1e-10), (3e-4, 3e-4)),
    "kOmegaSST": (("U", "p", "k", "omega", "nut"), (3e-5, 1e-10), (1e-3, 1e-3)),
}


def _ras(model: str) -> dict[str, object]:
    """The ``turbulenceProperties`` entries selecting the RAS *model*."""
    return {
        "simulationType": "RAS",
        "RAS": {"RASModel": model, "turbulence": "on", "printCoeffs": "on"},
    }


_NUTK_WALLS = field(
    "nut",
    bc=dict.fromkeys(
        ("upperWall", "lowerWall"), WallFunctionBC(type="nutkWallFunction", value=0.0)
    ),
)

#: Per model, the turbulenceProperties and the wall-function 0/ fields that differ
#: from ``PITZ_DAILY`` (2 patches each).
MODEL_STEPS = {
    "kEpsilon": empty() | write("constant/turbulenceProperties", _ras("kEpsilon")) | _NUTK_WALLS,
    "SpalartAllmaras": empty()
    | write("constant/turbulenceProperties", _ras("SpalartAllmaras"))
    | field(
        "nuTilda",
        internal=4e-4,
        bc={
            "inlet": FixedValueBC(value=4e-4),
            **dict.fromkeys(("upperWall", "lowerWall"), FixedValueBC(value=0.0)),
        },
    ),
    "kOmegaSST": empty() | write("constant/turbulenceProperties", _ras("kOmegaSST")) | _NUTK_WALLS,
}


#: The transport unknowns of the three models, each with its own solver and relaxation.
_TURBULENCE = ("k", "epsilon", "omega", "nuTilda")


def _solver(solver: str, preconditioner: str, max_iter: int) -> dict[str, object]:
    """One ``solvers`` entry: converged to 1e-13 absolute, no relative stop."""
    return {
        "solver": solver,
        "preconditioner": preconditioner,
        "tolerance": 1e-13,
        "relTol": 0,
        "maxIter": max_iter,
        "l1ScaledResidual": "true",
    }


#: ``PITZ_DAILY``'s PIMPLE ``system/fvSolution`` as a steady SIMPLE one.
_STEADY_SOLUTION = {
    "solvers.p": _solver("PCG", "diagonal", 5000),
    "solvers.U": _solver("PBiCGStab", "DILU", 1000),
    **{f"solvers.{name}": _solver("PBiCGStab", "DILU", 2000) for name in _TURBULENCE},
    "SIMPLE": {"nNonOrthogonalCorrectors": 0, "consistent": "no"},
    "relaxationFactors": {
        "fields": {"p": 0.3},
        "equations": {"U": 0.7, **{name: 0.3 for name in _TURBULENCE}},
    },
}
_PIMPLE_ONLY = ["solvers.pFinal", "solvers.UFinal", "solvers.nuTildaFinal", "PIMPLE"]

#: The steady SIMPLE fvSolution every model runs with unless a test brings its own.
STEADY_FV_SOLUTION = patch("system/fvSolution", _STEADY_SOLUTION, remove=_PIMPLE_ONLY)

#: The stock pitzDaily relaxationFactors: a catch-all ``".*"`` in the *equations*
#: block. OpenFOAM's dictionary lookup matches that regex for every field name —
#: including ``p`` — but simpleFoam only ever calls fvMatrix::relax() on the momentum
#: and turbulence matrices, never on the pressure equation.
REGEX_EQUATIONS_FV_SOLUTION = patch(
    "system/fvSolution",
    {**_STEADY_SOLUTION, 'relaxationFactors.equations.".*"': 0.9},
    remove=[*_PIMPLE_ONLY, *(f"relaxationFactors.equations.{name}" for name in _TURBULENCE)],
)

#: SIMPLEC: the same solvers and equation relaxation, but the SIMPLE block asks for the
#: consistent formulation and, as a real SIMPLEC case does, drops
#: ``relaxationFactors.fields`` (SIMPLEC relaxes the pressure implicitly, so p.relax()
#: is a no-op). The equation relaxation stays at the steady values: the NeoN and
#: OpenFOAM matrix-relaxation kernels clamp diagonal dominance differently, and at
#: looser factors (k/epsilon at 0.7) that clamp costs ~1e-3 of peak on the turbulence
#: fields, which has nothing to do with SIMPLEC.
SIMPLEC_FV_SOLUTION = patch(
    "system/fvSolution",
    {**_STEADY_SOLUTION, "SIMPLE.consistent": "yes"},
    remove=[*_PIMPLE_ONLY, "relaxationFactors.fields"],
)


def _steady(end_time: int, fv_solution: Step) -> Pipeline:
    """The steady SIMPLE run of *end_time* iterations with *fv_solution* (3 patches)."""
    return (
        empty()
        | patch(
            "system/controlDict",
            {
                "application": "incompressibleFluidNeoN",
                "startFrom": "startTime",
                "endTime": end_time,
                "deltaT": 1,
                "writeInterval": end_time,
                "writePrecision": 16,
                "runTimeModifiable": "no",
            },
            remove=["adjustTimeStep", "maxCo"],
        )
        | patch(
            "system/fvSchemes",
            {
                "ddtSchemes.default": "steadyState",
                "divSchemes.div(phi,U)": "Gauss upwind",
                "divSchemes.div(phi,omega)": "Gauss upwind",
            },
            remove=["divSchemes.div(phi,R)", "divSchemes.div(R)"],
        )
        | fv_solution
    )


def _case(model: str, dest: Path, end_time: int, fv_solution: Step = STEADY_FV_SOLUTION) -> CaseDir:
    """``PITZ_DAILY`` with the *model* and the steady run of *end_time* iterations, meshed."""
    return (
        PITZ_DAILY | MODEL_STEPS[model] | _steady(end_time, fv_solution) | block_mesh()
    ).build_at(dest)


@pytest.mark.parametrize("model", list(MODELS), ids=list(MODELS))
def test_neon_steady_two_iterations_roundoff(model: str, tmp_path: Path) -> None:
    """Per-iteration SIMPLE parity is machine precision (sharp, fast check)."""
    fields, (rtol, atol_scale), _ = MODELS[model]
    case = _case(model, tmp_path / "case", end_time=2)

    neon = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluidNeoN")))),
        solve_neon_case,
    )
    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )

    assert_fields_match_to_peak(
        neon, incompressibleFluid, fields, rel=rtol, abs_scale=atol_scale, label=model
    )


@pytest.mark.parametrize("model", list(MODELS), ids=list(MODELS))
def test_neon_steady_converged_matches_incompressibleFluid(model: str, tmp_path: Path) -> None:
    """The converged SIMPLE fixed points agree (slow: ~2 min per solver)."""
    fields, _, (rtol, atol_scale) = MODELS[model]
    case = _case(model, tmp_path / "case", end_time=500)

    neon = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluidNeoN")))),
        solve_neon_case,
    )
    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )

    assert_fields_match_to_peak(
        neon, incompressibleFluid, fields, rel=rtol, abs_scale=atol_scale, label=model
    )


@pytest.mark.skipif(shutil.which("simpleFoam") is None, reason="native simpleFoam not on PATH")
@pytest.mark.parametrize("model", list(MODELS), ids=list(MODELS))
def test_reference_steady_matches_native_simpleFoam(model: str, tmp_path: Path) -> None:
    """incompressibleFluid (SIMPLE) matches native simpleFoam to round-off."""
    fields = MODELS[model][0]
    case = _case(model, tmp_path / "case", end_time=50)

    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )
    simpleFoam = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("simpleFoam")))),
        solver("simpleFoam"),
    )

    assert incompressibleFluid.time == simpleFoam.time > 0
    for name in fields:
        error = relative_l2_error(getattr(incompressibleFluid, name), getattr(simpleFoam, name))
        assert error <= _NATIVE_REL_L2_TOL, f"{model}: {name} relative L2 = {error:.3e}"


def test_neon_regex_equation_relaxation_leaves_the_pressure_equation_alone(
    tmp_path: Path,
) -> None:
    """A catch-all ``equations { ".*" }`` must not matrix-relax the pressure equation.

    ``REGEX_EQUATIONS_FV_SOLUTION`` is the stock pitzDaily relaxation set:
    ``equations { U 0.7; ".*" 0.9; }``. The regex resolves for *every* field name,
    ``p`` included — but ``simpleFoam`` calls ``fvMatrix::relax()`` only on the
    momentum and turbulence matrices, so the pressure Poisson equation is solved
    unrelaxed. Relaxing it divides the pressure diagonal by 0.9, i.e. adds a
    ``-0.111 rAUf`` reaction term: the CG solve then converges in a handful of
    iterations to the wrong field, the outlet flux collapses and most of the domain
    stalls at ``U = 0``. Parity against ``incompressibleFluid`` (OpenFOAM's own
    ``relax()`` placement) is therefore the assertion: it fails by O(peak) if the
    NeoN backend relaxes ``p``, and it also covers the other half of the claim —
    ``U`` at 0.7 and ``k``/``epsilon`` at the regex's 0.9 *are* relaxed.

    Ten iterations rather than two: matrix relaxation of ``p`` changes the *rate*
    the flow develops at, which needs a few iterations to grow past the tolerance.
    """
    case = _case(
        "kEpsilon", tmp_path / "case", end_time=10, fv_solution=REGEX_EQUATIONS_FV_SOLUTION
    )

    neon = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluidNeoN")))),
        solve_neon_case,
    )
    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )

    assert_fields_match_to_peak(
        neon,
        incompressibleFluid,
        ("U", "p", "k", "epsilon", "nut"),
        rel=RTOL,
        abs_scale=ATOL_SCALE,
        label="kEpsilon_regexEquations",
    )


def test_neon_simplec_two_iterations_roundoff(tmp_path: Path) -> None:
    """Per-iteration SIMPLEC (``consistent yes``) parity is machine precision.

    ``SIMPLEC_FV_SOLUTION`` is what a real SIMPLEC case
    ships: ``consistent yes`` and no ``relaxationFactors.fields.p``. It drives
    the consistent branch of both backends (rAtU, the phiHbyA correction, the
    HbyA correction and the rAtU velocity corrector), which plain SIMPLE would
    skip entirely — so this fails if the NeoN path silently runs plain SIMPLE:
    without the implicit pressure relaxation SIMPLEC brings, and with no
    ``fields.p`` factor to stand in for it, plain SIMPLE diverges here (U off by
    ~1x its peak by the second iteration).

    It runs on the case's own ``snGradSchemes { default uncorrected; }``: the
    consistent flux correction resolves snGrad(p) from that dictionary on both
    backends, so this also covers the lookup itself. Anything that reverts the
    NeoN side to a fixed face-normal gradient fails here on the non-orthogonal
    pitzDaily mesh.
    """
    case = _case("kEpsilon", tmp_path / "case", end_time=2, fv_solution=SIMPLEC_FV_SOLUTION)

    neon = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluidNeoN")))),
        solve_neon_case,
    )
    incompressibleFluid = run_case(
        CaseDir(Path(shutil.copytree(case.path, case.path.with_name("incompressibleFluid")))),
        solve_fluid_case,
    )

    assert_fields_match_to_peak(
        neon,
        incompressibleFluid,
        ("U", "p", "k", "epsilon", "nut"),
        rel=RTOL,
        abs_scale=ATOL_SCALE,
        label="kEpsilon_simplec2",
    )
