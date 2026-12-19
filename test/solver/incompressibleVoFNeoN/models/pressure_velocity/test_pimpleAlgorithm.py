# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The case settings incompressibleVoFNeoN's PIMPLE refuses at build, and the counts it reads.

Each variant edits damBreak's dictionaries (``DAM_BREAK_DICTS``: laminar, Euler,
``momentumPredictor no``, one outer and three pressure correctors). ``_read_controls`` is what
the build calls. The refusal that needs the mesh is ``test_closed_domain_is_refused``'s.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from neofoam.solver.incompressibleVoFNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
    _read_controls,
)
from neofoam.tooling.casebuild import Pipeline, Step, empty, patch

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
    "backward_default": (_scheme("ddtSchemes", "default", "backward"), "ddtSchemes/default"),
    "limitedLinear_default": (
        _scheme("interpolationSchemes", "default", "limitedLinear 1"),
        "interpolationSchemes/default",
    ),
    "limitedLinear_rho": (
        _scheme("interpolationSchemes", "interpolate(rho)", "limitedLinear 1"),
        "interpolate\\(rho\\)",
    ),
    "limitedLinear_nHat": (
        _scheme("interpolationSchemes", "interpolate(nHat)", "limitedLinear 1"),
        "interpolate\\(nHat\\)",
    ),
    "limitedLinear_sigmaK": (
        _scheme(
            "interpolationSchemes", "interpolate((sigma*interfaceProperties:K))", "limitedLinear 1"
        ),
        "interpolate\\(\\(sigma\\*interfaceProperties:K\\)\\)",
    ),
    "limitedLinear_rAU": (
        _scheme("interpolationSchemes", "interpolate(rAU)", "limitedLinear 1"),
        "interpolate\\(rAU\\)",
    ),
}

# The edit, nCorrectors and nNonOrthogonalCorrectors.
ACCEPTED: dict[str, tuple[Pipeline | Step, int, int]] = {
    "damBreak": (empty(), 3, 0),
    # pimpleControl's default, not the single-phase solvers' 2.
    "nCorrectors_absent": (patch("system/fvSolution", remove=["PIMPLE.nCorrectors"]), 1, 0),
    # flux(U) is OpenFOAM's own createPhi, so NeoN need not implement its scheme.
    "limitedLinear_flux_U": (_scheme("interpolationSchemes", "flux(U)", "limitedLinear 1"), 3, 0),
    "Euler_momentum_over_another_default": (
        patch("system/fvSchemes", {"ddtSchemes": {"default": "backward", "ddt(rho,U)": "Euler"}}),
        3,
        0,
    ),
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
def test_read_controls_refuses_what_the_solver_does_not_run(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, setting = REFUSED[name]
    monkeypatch.chdir((DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path)

    with pytest.raises(NotImplementedError, match=setting):
        _read_controls()


# An entry the typed schemes cannot parse and a missing one, both named before the time loop.
INVALID_MOMENTUM_SCHEME: dict[str, Step] = {
    "limitedLinearV": _scheme("divSchemes", "div(rhoPhi,U)", "Gauss limitedLinearV 1"),
    "missing": patch("system/fvSchemes", remove=["divSchemes.div(rhoPhi,U)"]),
}


@pytest.mark.parametrize("name", list(INVALID_MOMENTUM_SCHEME))
def test_read_controls_names_an_invalid_momentum_scheme(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = (DAM_BREAK_DICTS | INVALID_MOMENTUM_SCHEME[name]).build_at(tmp_path / "case")
    monkeypatch.chdir(case.path)

    with pytest.raises(ValidationError, match="div\\(rhoPhi,U\\)"):
        _read_controls()


@pytest.mark.parametrize("name", list(ACCEPTED))
def test_read_controls_returns_the_corrector_counts(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    edit, n_correctors, n_non_orthogonal = ACCEPTED[name]
    monkeypatch.chdir((DAM_BREAK_DICTS | edit).build_at(tmp_path / "case").path)

    controls = _read_controls()

    assert controls.nCorrectors == n_correctors
    assert controls.nNonOrthogonalCorrectors == n_non_orthogonal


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
