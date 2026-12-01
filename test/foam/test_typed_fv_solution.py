# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the ``fvSolution`` slices whose ``p``/``U`` blocks are linear-solver plugins."""

import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pybFoam as pyf
import pytest
from linear_solvers._helpers import _CASE, _blocks, _case_with_p, _saved_p, _slice
from pydantic import Field

from neofoam.core.plugin_system import PluginSystem
from neofoam.foam import neonFvSolution, openfoamFvSolution
from neofoam.io import write_configs
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.linear_solvers import (
    LinearSolver,
    OpenFoamPreconditioner,
    OpenFoamSolver,
    Preconditioner,
)
from neofoam.linear_solvers.openfoam import FoamPreconditionerField
from neofoam.solver.incompressibleFluid.models.boussinesq import BoussinesqFvSolution
from neofoam.solver.incompressibleFluid.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.simpleAlgorithm import (
    SimpleFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleNeoNFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.simpleAlgorithm import (
    SimpleNeoNFvSolution,
)

_PATTERN_KEYS_CASE = (
    Path(__file__).parents[1] / "solver" / "incompressibleFluidNeoN" / "cases" / "regexSolverKeys"
)

# Built before the late plugins below are registered, as an imported solver's slice is.
_LATE_SLICE = _slice("LatePlugins")


class _LateSor(OpenFoamPreconditioner):
    """A preconditioner registered after the slice was built."""

    type: Literal["LateSor"] = Field("LateSor", alias="preconditioner")


class _LateFcg(OpenFoamSolver):
    """A solver registered after the slice was built."""

    solver: Literal["LateFcg"] = "LateFcg"
    preconditioner: FoamPreconditionerField = "none"


@pytest.fixture
def late_plugins() -> Iterator[None]:
    """Register the late plugins for one test; the registry is global."""
    Preconditioner.register(_LateSor)
    LinearSolver.register(_LateFcg)
    yield
    PluginSystem.remove_plugin_model("LinearSolver", _LateFcg)
    PluginSystem.remove_plugin_model("Preconditioner", _LateSor)


def _numbers(block: dict[str, Any]) -> dict[str, Any]:
    """A parsed block with its scalar controls as the open block holds them: numbers."""
    controls = {"tolerance": float, "relTol": float, "maxIter": int, "minIter": int}
    return {key: controls.get(key, lambda value: value)(value) for key, value in block.items()}


def _fixture_data() -> dict[str, Any]:
    """The fixture case's ``fvSolution`` as the OpenFOAM parser returns it."""
    return _to_python(pyf.dictionary.read(str(_CASE / "system/fvSolution")))


@pytest.mark.parametrize("field", ["p", "pFinal", "U", "UFinal", "k"])
def test_existing_case_is_saved_as_it_was_read(field: str, tmp_path: Path) -> None:
    case = tmp_path / "case"
    shutil.copytree(_CASE, case)
    write_configs([_slice(f"SaveAsRead{field}").load(case_dir=case)], case)
    written = _to_python(pyf.dictionary.read(str(case / "system/fvSolution")))["solvers"]
    assert written[field] == _fixture_data()["solvers"][field]


@pytest.mark.parametrize(
    ("name", "plugin"),
    [
        ("PCG", "FoamPCG"),
        ("PCGL1On", "FoamPCG"),
        ("PCGWithGAMG", "FoamPCG"),
        ("PBiCG", "FoamPBiCG"),
        ("PBiCGStab", "FoamPBiCGStab"),
        ("smoothSolver", "FoamSmoothSolver"),
        ("smoothSolverDILU", "FoamSmoothSolver"),
        ("GAMG", "FoamGAMG"),
        ("GAMGAdvancedKeys", "FoamGAMG"),
        ("GAMGReuse", "FoamGAMG"),
    ],
)
def test_openfoam_slice_types_an_openfoam_block(name: str, plugin: str) -> None:
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("legacyBlocks")[name]
    config = _slice(f"Typed{name}", openfoamFvSolution).model_validate(data)
    assert type(config.solvers["p"]).__name__ == plugin


@pytest.mark.parametrize(
    ("name", "plugin"),
    [
        ("PCG", "FoamPCG"),
        ("PBiCG", "FoamPBiCG"),
        ("PBiCGStab", "FoamPBiCGStab"),
        ("smoothSolver", "FoamSmoothSolver"),
        ("GAMG", "FoamGAMG"),
    ],
)
def test_neon_slice_types_an_openfoam_named_block(name: str, plugin: str) -> None:
    """NeoN's mapper translates it only at run start, so the form shows OpenFOAM's fields."""
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("legacyBlocks")[name]
    config = _slice(f"NeonTyped{name}").model_validate(data)
    assert type(config.solvers["p"]).__name__ == plugin


@pytest.mark.parametrize("name", ["PCG", "PCGWithGAMG", "smoothSolver", "GAMG"])
def test_neon_slice_saves_an_openfoam_named_block_as_read(name: str, tmp_path: Path) -> None:
    case = _case_with_p(tmp_path, _blocks("legacyBlocks")[name])
    assert _saved_p(_slice(f"NeonSaved{name}"), case) == _blocks("legacyBlocks")[name]


def test_neon_slice_keeps_a_block_no_plugin_holds_open() -> None:
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("openfoamBlocks")["SmootherDictionary"]
    config = _slice("NeonOpenSmootherDictionary").model_validate(data)
    assert config.solvers["p"] == _numbers(_blocks("openfoamBlocks")["SmootherDictionary"])


@pytest.mark.parametrize(
    "name",
    [
        "ConfigFileWithTolerance",
        "ConfigFileNoSolver",
        "ConfigFileAbsolute",
        "GinkgoNoType",
        "LowerCaseGinkgo",
        "NoSolver",
        "MultigridOnBicg",
        "MultigridOnBicgstab",
        "MultigridOnGmres",
        "MultigridOnIr",
        "PBiCGWithGAMG",
        "PBiCGStabWithGAMG",
        "IrNone",
        "PCGFdic",
        "TuningWithoutMultigrid",
        "SimpleUnknownKey",
        "UnknownPreconditioner",
        "TuningOnIc",
        "TunedMultigridOnBicg",
        "UnknownPreconditionerOption",
        "UnmappedSolver",
        "LibrarySolver",
        "PCGNestedGamg",
        "PCGWithDilu",
    ],
)
def test_neon_slice_loads_a_block_only_the_backend_can_judge(name: str) -> None:
    """A pairing, an unknown name or a stray key is reported by NeoN when it runs."""
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("unjudgedBlocks")[name]
    config = _slice(f"Unjudged{name}").model_validate(data)
    assert config.solvers["p"] is not None


@pytest.mark.parametrize("field", ["p", "U"])
def test_neon_slice_accepts_any_solver_on_any_field(field: str) -> None:
    data = _fixture_data()
    data["solvers"][field] = _blocks("ginkgoBlocks")["NativeCriteria"]
    assert type(_slice(f"AnySolver{field}").model_validate(data).solvers[field]).__name__ == (
        "GinkgoNative"
    )


@pytest.mark.parametrize(("field", "solver"), [("p", "PCG"), ("U", "smoothSolver")])
def test_neon_form_defaults_use_the_names_the_mapper_reads(field: str, solver: str) -> None:
    """NeoN's fvSolution mapper translates OpenFOAM's names; it reads no Ginkgo short name."""
    assert _slice(f"Defaults{field}").form_defaults()["solvers"][field]["solver"] == solver


@pytest.mark.parametrize("base", [neonFvSolution, openfoamFvSolution])
def test_form_defaults_validate_against_their_slice(base: Any) -> None:
    slice_cls = _slice(f"ValidDefaults{base.__name__}", base)
    assert slice_cls.model_validate(slice_cls.form_defaults()).solvers["p"].solver == "PCG"


@pytest.mark.parametrize("base", [neonFvSolution, openfoamFvSolution])
def test_open_fields_stay_open(base: Any) -> None:
    data = _fixture_data()
    data["solvers"]["k"] = _blocks("openfoamBlocks")["LibrarySolver"]
    config = _slice(f"OpenTurbulence{base.__name__}", base).model_validate(data)
    assert isinstance(config.solvers["k"], dict)


@pytest.mark.parametrize(
    ("name", "kept_open"),
    [
        ("PcgDic", False),
        ("LibrarySolver", True),
        ("UnknownPreconditioner", False),
        ("SmootherDictionary", True),
        ("MismatchedPreconditioner", False),
    ],
)
def test_openfoam_slice_keeps_an_unknown_block_open(name: str, kept_open: bool) -> None:
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("openfoamBlocks")[name]
    config = _slice(f"Open{name}", openfoamFvSolution).model_validate(data)
    assert isinstance(config.solvers["p"], dict) is kept_open


@pytest.mark.parametrize(
    ("spec_slice", "name"),
    [
        (PimpleNeoNFvSolution, "PimpleNeoN_fvSolution"),
        (SimpleNeoNFvSolution, "SimpleNeoN_fvSolution"),
        (PimpleFvSolution, "Pimple_fvSolution"),
        (SimpleFvSolution, "Simple_fvSolution"),
        (BoussinesqFvSolution, "boussinesq_fvSolution"),
    ],
)
def test_solver_slices_are_typed_under_their_config_name(spec_slice: Any, name: str) -> None:
    assert (spec_slice.__name__, "FoamPCG" in spec_slice.model_json_schema()["$defs"]) == (
        name,
        True,
    )


@pytest.mark.parametrize(
    ("spec_slice", "section", "expected"),
    [
        (
            PimpleNeoNFvSolution,
            "PIMPLE",
            {
                "nOuterCorrectors": 1,
                "nCorrectors": 2,
                "nNonOrthogonalCorrectors": 0,
                "pRefCell": 0,
                "pRefValue": 0,
            },
        ),
        (
            SimpleNeoNFvSolution,
            "SIMPLE",
            {"nNonOrthogonalCorrectors": 0, "pRefCell": 0, "pRefValue": 0},
        ),
    ],
)
def test_declared_controls_keep_their_starter_values(
    spec_slice: Any, section: str, expected: dict[str, int]
) -> None:
    assert spec_slice.form_defaults()[section] == expected


@pytest.mark.usefixtures("late_plugins")
def test_plugins_registered_after_the_slice_appear_in_its_schema() -> None:
    schema = _LATE_SLICE.model_json_schema()
    # Arm 0 holds the Ginkgo plugins, arm 1 the OpenFOAM ones.
    solvers = schema["properties"]["solvers"]["anyOf"][0]["additionalProperties"]["anyOf"][1]
    preconditioner = schema["$defs"]["_LateFcg"]["properties"]["preconditioner"]
    assert (
        solvers["discriminator"]["mapping"]["LateFcg"],
        preconditioner["anyOf"][1]["discriminator"]["mapping"]["LateSor"],
    ) == ("#/$defs/_LateFcg", "#/$defs/_LateSor")


@pytest.mark.usefixtures("late_plugins")
def test_plugins_registered_after_the_slice_type_its_blocks() -> None:
    data = _fixture_data()
    data["solvers"]["p"] = {"solver": "LateFcg", "preconditioner": {"preconditioner": "LateSor"}}
    block = _LATE_SLICE.model_validate(data).solvers["p"]
    assert (type(block), type(block.preconditioner)) == (_LateFcg, _LateSor)


@pytest.mark.parametrize("base", [neonFvSolution, openfoamFvSolution])
def test_slice_warns_about_a_solver_name_no_plugin_holds(base: Any) -> None:
    """A typo is kept as an open block, as a library solver is: only the warning shows it."""
    data = _fixture_data()
    data["solvers"]["p"] = {"solver": "PGC", "preconditioner": "DIC"}

    with pytest.warns(UserWarning, match=r"solvers\.p names the solver 'PGC'"):
        _slice(f"Typo{base.__name__}", base).model_validate(data)
