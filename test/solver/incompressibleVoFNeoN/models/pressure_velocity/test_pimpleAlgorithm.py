# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case settings incompressibleVoFNeoN's PIMPLE refuses at build, and the counts it reads.

Each variant edits damBreak's dictionaries (``DAM_BREAK_DICTS``: laminar, Euler,
``momentumPredictor no``, one outer and three pressure correctors). Which fvSchemes entry a
refusal judges is ``test_supported_schemes``'s; the refusal that needs the mesh is
``test_start_up_refusals``'s.
"""

import re
from pathlib import Path

import pytest
from pydantic import BaseModel, ValidationError

from neofoam.fields.bc import (
    FixedValueBC,
    GenericBC,
    InletOutletBC,
    NoSlipBC,
    PressureInletOutletVelocityBC,
    SlipBC,
    SymmetryPlaneBC,
    ZeroGradientBC,
)
from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
    VofNeoNPimpleAlgorithmConfig,
    _check_case_and_read_controls,
    _check_no_boundary_flux,
)
from neofoam.tooling.casebuild import Dim, Pipeline, Step, empty, field, patch

from ....incompressibleVoF.dam_break import DAM_BREAK_DICTS


def _scheme(section: str, key: str, scheme: str) -> Step:
    return patch("system/fvSchemes", {(section, key): scheme})


# The edit and the setting the refusal names.
REFUSED: dict[str, tuple[Step, str]] = {
    "momentumPredictor": (
        patch("system/fvSolution", {"PIMPLE.momentumPredictor": "yes"}),
        "momentumPredictor",
    ),
    # OpenFOAM's default is yes, which the solver does not run.
    "momentumPredictor_absent": (
        patch("system/fvSolution", remove=["PIMPLE.momentumPredictor"]),
        "momentumPredictor",
    ),
    "nOuterCorrectors": (
        patch("system/fvSolution", {"PIMPLE.nOuterCorrectors": 2}),
        "nOuterCorrectors",
    ),
    "frozenFlow": (patch("system/fvSolution", {"PIMPLE.frozenFlow": "yes"}), "frozenFlow"),
    "RAS": (
        patch("constant/turbulenceProperties", simulationType="RAS"),
        "laminar only \\(simulationType RAS\\)",
    ),
    "CrankNicolson_momentum": (
        _scheme("ddtSchemes", "ddt(rho,U)", "CrankNicolson 0.9"),
        "ddtSchemes/ddt\\(rho,U\\)",
    ),
    # What createFields.H, interfaceProperties and pEqn.H interpolate.
    **{
        key: (_scheme("interpolationSchemes", key, "limitedLinear 1"), re.escape(key))
        for key in (
            "interpolate(rho)",
            "interpolate(nHat)",
            "interpolate((sigma*interfaceProperties:K))",
            "interpolate(rAU)",
            "flux(HbyA)",
            "interpolate((rho*rAU))",
        )
    },
}

# The edit, nCorrectors and nNonOrthogonalCorrectors.
ACCEPTED: dict[str, tuple[Pipeline | Step, int, int]] = {
    "damBreak": (empty(), 3, 0),
    # pimpleControl's default, not the single-phase solvers' 2.
    "nCorrectors_absent": (patch("system/fvSolution", remove=["PIMPLE.nCorrectors"]), 1, 0),
    # flux(U) is OpenFOAM's own createPhi, so NeoN need not implement its scheme.
    "limitedLinear_flux_U": (_scheme("interpolationSchemes", "flux(U)", "limitedLinear 1"), 3, 0),
    # interFoam's own keys cover the laplacians without a default.
    "explicit_laplacians_default_none": (
        patch(
            "system/fvSchemes",
            {
                "laplacianSchemes": {
                    "default": "none",
                    "laplacian((rho*nuEff),U)": "Gauss linear corrected",
                    "laplacian(rAUf,p_rgh)": "Gauss linear corrected",
                }
            },
        ),
        3,
        0,
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_check_case_refuses_what_the_solver_does_not_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, setting = REFUSED[name]
    monkeypatch.chdir((DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path)

    with pytest.raises(NotImplementedError, match=setting):
        _check_case_and_read_controls()


# An entry the typed schemes cannot parse and a missing one, both named before the time loop.
INVALID_MOMENTUM_SCHEME: dict[str, Step] = {
    "limitedLinearV": _scheme("divSchemes", "div(rhoPhi,U)", "Gauss limitedLinearV 1"),
    "missing": patch("system/fvSchemes", remove=["divSchemes.div(rhoPhi,U)"]),
}


@pytest.mark.parametrize("name", list(INVALID_MOMENTUM_SCHEME))
def test_check_case_names_an_invalid_momentum_scheme(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (DAM_BREAK_DICTS | INVALID_MOMENTUM_SCHEME[name]).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)

    with pytest.raises(ValidationError, match="div\\(rhoPhi,U\\)"):
        _check_case_and_read_controls()


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_check_case_returns_the_corrector_counts(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, n_correctors, n_non_orthogonal = ACCEPTED[name]
    monkeypatch.chdir((DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path)

    controls = _check_case_and_read_controls()

    assert controls.nCorrectors == n_correctors
    assert controls.nNonOrthogonalCorrectors == n_non_orthogonal


def test_pimple_config_reads_the_pressure_reference(tmp_path: Path) -> None:
    reference = {"PIMPLE.pRefPoint": "(0.5 0.0125 0.5625)", "PIMPLE.pRefValue": 1e5}
    case = (DAM_BREAK_DICTS | patch("system/fvSolution", reference)).build_at(tmp_path / "case")

    config = VofNeoNPimpleAlgorithmConfig.load(case_dir=case.path)

    assert (config.pRefCell, config.pRefPoint, config.pRefValue) == (
        None,
        [0.5, 0.0125, 0.5625],
        1e5,
    )


# U patches of a closed domain: only adjustPhi could balance the flux the second group may carry.
NO_FLUX: dict[str, BaseModel] = {
    "noSlip": NoSlipBC(),
    "slip": SlipBC(),
    "symmetryPlane": SymmetryPlaneBC(),
    "fixedValue_zero": FixedValueBC(value=(0.0, 0.0, 0.0)),
    "fixedValue_signed_zero": GenericBC(type="fixedValue", value="uniform (0.0 -0 0)"),
}
MAY_CARRY_FLUX: dict[str, BaseModel] = {
    "zeroGradient": ZeroGradientBC(),
    "fixedValue_inflow": FixedValueBC(value=(0.0, 0.0, 1.0)),
    "fixedValue_lid": FixedValueBC(value=(1.0, 0.0, 0.0)),
    "inletOutlet": InletOutletBC(inletValue=(0.0, 0.0, 0.0), value=(0.0, 0.0, 0.0)),
    "pressureInletOutletVelocity": PressureInletOutletVelocityBC(value=(0.0, 0.0, 0.0)),
}


# The key of the patch entry: its name or a regex, which OpenFOAM applies too.
PATCH_KEYS = ["walls", '"wall.*"']


def _u_file(key: str, walls: BaseModel, tmp_path: Path) -> Path:
    u_field = field("U", dimensions=Dim.VELOCITY, internal=(0.0, 0.0, 0.0), bc={key: walls})
    return (empty() | u_field).build_at(tmp_path / "case").path / "0" / "U"


@pytest.mark.parametrize("key", PATCH_KEYS)
@pytest.mark.parametrize("name", list(NO_FLUX))
def test_check_no_boundary_flux_accepts_a_patch_without_flux(
    name: str, key: str, tmp_path: Path
) -> None:
    _check_no_boundary_flux(_u_file(key, NO_FLUX[name], tmp_path))


@pytest.mark.parametrize("key", PATCH_KEYS)
@pytest.mark.parametrize("name", list(MAY_CARRY_FLUX))
def test_check_no_boundary_flux_refuses_a_patch_that_may_carry_flux(
    name: str, key: str, tmp_path: Path
) -> None:
    u_file = _u_file(key, MAY_CARRY_FLUX[name], tmp_path)

    message = re.escape(f"'{key}': '{name.split('_')[0]}'")
    with pytest.raises(NotImplementedError, match=f"{message}.*adjustPhi"):
        _check_no_boundary_flux(u_file)


# relaxationFactors/fields entries and the factor of the only, final, outer pass; the key forms
# every solver shares are test/foam/test_fv_configs.py's.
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
    relaxed = patch("system/fvSolution", {"relaxationFactors": {"fields": entries}})
    case = (DAM_BREAK_DICTS | relaxed).build_at(tmp_path / "case")

    factors = PimpleFvSolution.load_relaxation_factors(case.path)

    assert factors.field_factor("p_rgh", True) == expected
