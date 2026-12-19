# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The damBreak variants the NeoN runs share, and their relL2 against interFoam per write time.

The case is ``incompressibleVoF``'s :data:`DAM_BREAK` template (the interFoam tutorial, meshed,
the water column set). The NeoN solver cannot match interFoam to round-off (its linear solvers
stop at other iterates), so every common write time is compared field by field against a
ceiling on ``|neon - native| / |native|``.
"""

import re

import numpy as np
from _helpers import Run
from _templates.control import run_for

from neofoam.fields.bc import FixedValueBC, ZeroGradientBC
from neofoam.tooling.casebuild import Step, empty, field, patch

from ..incompressibleFluid.comparison_helpers import (
    get_time_directories,
    read_internal_fields,
    relative_l2_error,
)
from ..incompressibleVoF.dam_break import DAM_BREAK

__all__ = ["DAM_BREAK"]

#: NeoN maps the tutorial's DIC to Ginkgo's Ic, whose factorisation takes the root of the
#: negative diagonal of the p_rgh matrix (NaN): both solvers precondition p_rgh diagonally.
DIAGONAL_P_RGH = patch(
    "system/fvSolution",
    {("solvers", name, "preconditioner"): "diagonal" for name in ("p_rgh", "p_rghFinal")},
)

#: The MULESCorr predictor with diagonal PBiCGStab in both solvers instead of the tutorial's
#: smoothSolver, which NeoN maps to Ginkgo's Ir and OpenFOAM runs as symGaussSeidel.
DIAGONAL_ALPHA = patch(
    "system/fvSolution",
    {
        'solvers."alpha.water.*".solver': "PBiCGStab",
        'solvers."alpha.water.*".preconditioner': "diagonal",
    },
)

#: The atmosphere patch types NeoN and OpenFOAM evaluate alike: p_rgh fixedValue 0 (NeoN's
#: context-free totalPressure) and U zeroGradient (NeoN's pressureInletOutletVelocity).
COMMON_ATMOSPHERE = (
    empty()
    | field("p_rgh", bc={"atmosphere": FixedValueBC(value=0.0)})
    | field("U", bc={"atmosphere": ZeroGradientBC()})
)


def sigma(value: float) -> Step:
    """The surface tension coefficient of ``constant/transportProperties``."""
    return patch("constant/transportProperties", sigma=value)


#: interFoam's adaptive time step (the tutorial's) to t = 0.1, a write every 0.025, in 17 digits.
ADAPTIVE_DAM_BREAK = (
    DAM_BREAK
    | run_for(0.1, 0.025, writePrecision=17)
    | COMMON_ATMOSPHERE
    | sigma(0)
    | DIAGONAL_P_RGH
)

COURANT = re.compile(r"^Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)
_INTERFACE_COURANT = re.compile(r"^Interface Courant Number (?:mean: \S+ )?max: (\S+)$", re.M)
_DELTA_T = re.compile(r"^deltaT = (\S+)$", re.M)


def logged(pattern: re.Pattern[str], run: Run) -> np.ndarray:
    """The numbers *pattern* finds in the run's log."""
    return np.array([float(value) for value in pattern.findall(run.stdout)])


def assert_adaptive_time_steps_match(
    neon: Run, native: Run, courant_rtol: float, label: str
) -> None:
    """The deltaT sequences are equal, the Courant numbers within *courant_rtol*."""
    delta_t = logged(_DELTA_T, neon)
    np.testing.assert_array_equal(
        delta_t, logged(_DELTA_T, native), err_msg=f"deltaT sequence, {label}"
    )
    assert delta_t.size >= 20, f"only {delta_t.size} time steps logged by {label}"
    for pattern in (COURANT, _INTERFACE_COURANT):
        np.testing.assert_allclose(
            logged(pattern, neon),
            logged(pattern, native),
            rtol=courant_rtol,
            atol=0,
            err_msg=f"{pattern.pattern}, {label}",
        )


def assert_fields_match_per_write_time(
    neon: Run, native: Run, ceilings: dict[str, float], end_time: float, label: str
) -> None:
    """relL2 of every field in *ceilings* stays below its ceiling at every write time after 0.

    Both runs must have written the same times, the last one *end_time*.
    """
    native_times = {float(d.name): d for d in get_time_directories(native.case.path)}
    neon_times = {float(d.name): d for d in get_time_directories(neon.case.path)}
    assert sorted(neon_times) == sorted(native_times), (
        f"incompressibleVoFNeoN wrote {sorted(neon_times)}, interFoam {sorted(native_times)}"
    )
    assert abs(max(native_times) - end_time) <= 1e-12 * end_time, (
        f"the last write time is {max(native_times)}, not the end time {end_time}"
    )
    exceeded = []
    for time in sorted(time for time in native_times if time > 0):
        ours = read_internal_fields(neon.case.path, neon_times[time], list(ceilings))
        theirs = read_internal_fields(native.case.path, native_times[time], list(ceilings))
        for name, ceiling in ceilings.items():
            rel_l2 = relative_l2_error(ours[name], theirs[name])
            print(f"t = {time}: {name} {rel_l2:.3e}")
            # not <=, so that a NaN counts
            if not rel_l2 <= ceiling:
                exceeded.append(f"{name} at t={time}: {rel_l2:.3e} > {ceiling:.1e}")
    assert not exceeded, f"{label} vs interFoam: " + "; ".join(exceeded)
