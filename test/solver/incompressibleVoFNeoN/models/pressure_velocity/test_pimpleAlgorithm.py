# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case settings incompressibleVoFNeoN's PIMPLE refuses at build, and the counts it reads.

The base case is ``tutorials/damBreak`` (laminar, Euler, ``momentumPredictor no``, one outer
and three pressure correctors, no field relaxation), which the solver runs. Each refused
variant changes one entry of a copy through ``DictFile``, OpenFOAM's own reader/writer (an
entry set to ``None`` is removed), and must fail naming the setting. ``_read_controls`` is what
the build calls. Only dictionaries are read, so no mesh or NeoN runtime is needed; the
pressure reference, which needs the mesh, is ``test_closedTank_frame_acceleration``'s.

A closed domain's U patches are judged on ``cases/closedTank``'s ``0.orig/U`` with its
``walls`` patch changed: interFoam's adjustPhi is not ported, so any patch that may carry
flux is refused, conservatively even a fixedValue whose flux would sum to zero.

The p_rgh relaxation factor is resolved once at build for the only, final, outer pass, on
damBreak's ``system/fvSolution`` staged alone with its ``relaxationFactors`` edited. Only
what the VoF slice adds is covered here, the ``p_rgh`` name and its regex key; that
``default`` and the flat layout relax nothing and a case without the section has factor 1
is ``test/foam/test_fv_configs.py``'s.
"""

import shutil
from pathlib import Path
from typing import Any

import pytest

from neofoam.io import DictFile
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
    PimpleVoFControls,
    VofNeoNPimpleAlgorithmConfig,
    _check_no_boundary_flux,
    _read_controls,
)

_CASE = Path(__file__).parents[5] / "tutorials" / "damBreak"
_CLOSED_TANK = Path(__file__).parents[2] / "cases" / "closedTank"

# (file under the case, entry, value) edits per variant; None removes the entry.
_Edits = list[tuple[str, tuple[str, ...], Any]]

REFUSED: dict[str, tuple[_Edits, str]] = {
    "momentumPredictor": (
        [("system/fvSolution", ("PIMPLE", "momentumPredictor"), "yes")],
        "momentumPredictor",
    ),
    "nOuterCorrectors": (
        [("system/fvSolution", ("PIMPLE", "nOuterCorrectors"), 2)],
        "nOuterCorrectors",
    ),
    # OpenFOAM's default is yes, which the solver does not run.
    "momentumPredictor_absent": (
        [("system/fvSolution", ("PIMPLE", "momentumPredictor"), None)],
        "momentumPredictor",
    ),
    "frozenFlow": ([("system/fvSolution", ("PIMPLE", "frozenFlow"), "yes")], "frozenFlow"),
    "RAS": (
        [("constant/turbulenceProperties", ("simulationType",), "RAS")],
        "laminar only \\(simulationType RAS\\)",
    ),
    "CrankNicolson_momentum": (
        [("system/fvSchemes", ("ddtSchemes", "ddt(rho,U)"), "CrankNicolson 0.9")],
        "ddt\\(rho,U\\)",
    ),
    "backward_default": (
        [("system/fvSchemes", ("ddtSchemes", "default"), "backward")],
        "ddtSchemes/default",
    ),
    # nfb.linear_interpolate and nfb.flux evaluate these linearly.
    "limitedLinear_rAU": (
        [("system/fvSchemes", ("interpolationSchemes", "interpolate(rAU)"), "limitedLinear 1")],
        "interpolate\\(rAU\\)",
    ),
    "limitedLinear_default": (
        [("system/fvSchemes", ("interpolationSchemes", "default"), "limitedLinear 1")],
        "interpolationSchemes",
    ),
    # A scheme the typed schemes cannot parse is refused, not a validation error.
    "limitedLinearV_momentum": (
        [("system/fvSchemes", ("divSchemes", "div(rhoPhi,U)"), "Gauss limitedLinearV 1")],
        "fvSchemes .*divSchemes/div\\(rhoPhi,U\\)",
    ),
}

ACCEPTED: dict[str, tuple[_Edits, PimpleVoFControls]] = {
    "damBreak": ([], PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0)),
    # pimpleControl's default, not the single-phase solvers' 2.
    "nCorrectors_absent": (
        [("system/fvSolution", ("PIMPLE", "nCorrectors"), None)],
        PimpleVoFControls(n_correctors=1, n_non_orthogonal_correctors=0),
    ),
    # Only flux(HbyA), interpolate(rAU) and interpolate((rho*rAU)) are linear in the port.
    "limitedLinear_flux_U": (
        [("system/fvSchemes", ("interpolationSchemes", "flux(U)"), "limitedLinear 1")],
        PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0),
    ),
    "Euler_momentum_over_another_default": (
        [
            ("system/fvSchemes", ("ddtSchemes", "default"), "backward"),
            ("system/fvSchemes", ("ddtSchemes", "ddt(rho,U)"), "Euler"),
        ],
        PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0),
    ),
    # interFoam's own keys cover the laplacians without a default.
    "explicit_laplacians_default_none": (
        [
            ("system/fvSchemes", ("laplacianSchemes", "default"), "none"),
            (
                "system/fvSchemes",
                ("laplacianSchemes", "laplacian((rho*nuEff),U)"),
                "Gauss linear corrected",
            ),
            (
                "system/fvSchemes",
                ("laplacianSchemes", "laplacian(rAUf,p_rgh)"),
                "Gauss linear corrected",
            ),
        ],
        PimpleVoFControls(n_correctors=3, n_non_orthogonal_correctors=0),
    ),
}


def _case_with(edits: _Edits, tmp_path: Path) -> Path:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    for file_name, entry, value in edits:
        dict_file = DictFile(case / file_name)
        if value is None:
            dict_file.remove(entry)
        else:
            dict_file.set(entry, value)
        dict_file.write()
    return case


@pytest.mark.parametrize("name", list(REFUSED))
def test_read_controls_refuses_what_the_solver_does_not_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, setting = REFUSED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))

    with pytest.raises(NotImplementedError, match=setting):
        _read_controls()


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_controls_returns_the_corrector_counts(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edits, expected = ACCEPTED[name]
    monkeypatch.chdir(_case_with(edits, tmp_path))

    assert _read_controls() == expected


def test_pimple_config_reads_the_pressure_reference_of_a_closed_tank() -> None:
    config = VofNeoNPimpleAlgorithmConfig.load(case_dir=_CLOSED_TANK)

    assert (config.pRefCell, config.pRefPoint, config.pRefValue) == (
        None,
        (0.5125, 0.0125, 0.5625),
        1e5,
    )


def test_pimple_config_leaves_the_pressure_reference_of_an_open_case_unset() -> None:
    config = VofNeoNPimpleAlgorithmConfig.load(case_dir=_CASE)

    assert (config.pRefCell, config.pRefPoint, config.pRefValue) == (None, None, None)


# The closedTank's walls patch of U, per variant.
NO_FLUX_WALLS: dict[str, dict[str, str]] = {
    "noSlip": {"type": "noSlip"},
    "slip": {"type": "slip"},
    "symmetryPlane": {"type": "symmetryPlane"},
    "fixedValue_zero": {"type": "fixedValue", "value": "uniform (0 0 0)"},
    "fixedValue_signed_zero": {"type": "fixedValue", "value": "uniform (0.0 -0 0)"},
}
FLUX_WALLS: dict[str, dict[str, str]] = {
    "zeroGradient": {"type": "zeroGradient"},
    "fixedValue_inflow": {"type": "fixedValue", "value": "uniform (0 0 1)"},
    "fixedValue_lid": {"type": "fixedValue", "value": "uniform (1 0 0)"},
    "inletOutlet": {
        "type": "inletOutlet",
        "inletValue": "uniform (0 0 0)",
        "value": "uniform (0 0 0)",
    },
    "pressureInletOutletVelocity": {
        "type": "pressureInletOutletVelocity",
        "value": "uniform (0 0 0)",
    },
}


def _closed_tank_u(walls: dict[str, str], tmp_path: Path) -> Path:
    u_file = tmp_path / "U"
    shutil.copy(_CLOSED_TANK / "0.orig" / "U", u_file)
    dict_file = DictFile(u_file)
    dict_file.set(("boundaryField", "walls"), walls)
    dict_file.write()
    return u_file


@pytest.mark.parametrize("name", list(NO_FLUX_WALLS))
def test_check_no_boundary_flux_accepts_a_closed_tank(name: str, tmp_path: Path) -> None:
    u_file = _closed_tank_u(NO_FLUX_WALLS[name], tmp_path)

    _check_no_boundary_flux(u_file)


@pytest.mark.parametrize("name", list(FLUX_WALLS))
def test_check_no_boundary_flux_refuses_a_patch_that_may_carry_flux(
    name: str, tmp_path: Path
) -> None:
    walls = FLUX_WALLS[name]
    u_file = _closed_tank_u(walls, tmp_path)

    with pytest.raises(NotImplementedError, match=f"'walls': '{walls['type']}'.*adjustPhi"):
        _check_no_boundary_flux(u_file)


# relaxationFactors/fields entries of damBreak's fvSolution per variant, and the factor.
P_RGH_FACTORS: dict[str, tuple[dict[str, float], float]] = {
    "p_rghFinal": ({"p_rghFinal": 0.7}, 0.7),
    # On the final pass only p_rghFinal counts, with no fallback to p_rgh.
    "p_rgh_without_Final": ({"p_rgh": 0.3}, 1.0),
    "p_rghFinal_1": ({"p_rgh": 0.3, "p_rghFinal": 1.0}, 1.0),
    '"p_rgh.*"': ({'"p_rgh.*"': 0.7}, 0.7),
}


@pytest.mark.parametrize("name", list(P_RGH_FACTORS))
def test_p_rgh_relaxation_factor_is_the_p_rghFinal_entry(name: str, tmp_path: Path) -> None:
    entries, expected = P_RGH_FACTORS[name]
    (tmp_path / "system").mkdir()
    shutil.copy(_CASE / "system" / "fvSolution", tmp_path / "system" / "fvSolution")
    solution = DictFile(tmp_path / "system" / "fvSolution")
    for key, value in entries.items():
        solution.set(("relaxationFactors", "fields", key), value)
    solution.write()

    factors = PimpleFvSolution.load_relaxation_factors(tmp_path)

    assert factors.field_factor("p_rgh", True) == expected
