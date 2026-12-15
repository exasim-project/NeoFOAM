# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The damBreak variants the NeoN runs share, and their relL2 against interFoam per write time.

The case is ``incompressibleVoF``'s :data:`DAM_BREAK` template (the interFoam tutorial, meshed,
the water column set). The NeoN solver cannot match interFoam to round-off (its linear solvers
stop at other iterates), so every common write time is compared field by field against a
ceiling on ``|neon - native| / |native|``.
"""

from _helpers import Run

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


def rel_l2_per_write_time(
    neon: Run, native: Run, names: list[str], end_time: float
) -> dict[float, dict[str, float]]:
    """relL2 of every field in *names* at every write time after 0.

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
    measured: dict[float, dict[str, float]] = {}
    for time in sorted(time for time in native_times if time > 0):
        ours = read_internal_fields(neon.case.path, neon_times[time], names)
        theirs = read_internal_fields(native.case.path, native_times[time], names)
        measured[time] = {name: relative_l2_error(ours[name], theirs[name]) for name in names}
        print(f"t = {time}: " + ", ".join(f"{n} {v:.3e}" for n, v in measured[time].items()))
    return measured


def above_ceilings(
    measured: dict[float, dict[str, float]], ceilings: dict[str, float]
) -> list[str]:
    """Each relL2 above its ceiling; written as ``not <=`` so that a NaN is reported."""
    return [
        f"{name} at t={time}: {values[name]:.3e} > {ceiling:.1e}"
        for time, values in measured.items()
        for name, ceiling in ceilings.items()
        if not values[name] <= ceiling
    ]
