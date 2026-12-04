# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Spec for the ``fvSolution`` slices whose ``p``/``U`` blocks are linear-solver plugins."""

import copy
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import pybFoam as pyf
import pytest
from linear_solvers._helpers import (
    _CASE,
    _NEON,
    _OPENFOAM,
    _blocks,
    _case_with_p,
    _fill,
    _saved_p,
    _slice,
)
from pydantic import Field, ValidationError

from neofoam.foam import fvSolution
from neofoam.framework.model import Model
from neofoam.io import write_configs
from neofoam.io.strategies.openfoam_strategy import _to_python
from neofoam.linear_solvers import (
    OPEN,
    PRECONDITIONERS,
    SOLVERS,
    LinearSolverPlugin,
    PreconditionerPlugin,
    key_of,
    linear_solver,
    preconditioner,
)
from neofoam.linear_solvers.openfoam.preconditioners import (
    OpenFoamBackend,
    OpenFoamPreconditionerField,
)
from neofoam.solver.incompressibleFluid.models.boussinesq import BoussinesqFvSolution
from neofoam.solver.incompressibleFluid.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution,
)
from neofoam.solver.incompressibleFluid.models.pressure_velocity.simpleAlgorithm import (
    SimpleFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.pimpleAlgorithm import (
    PimpleFvSolution as NeoNPimpleFvSolution,
)
from neofoam.solver.incompressibleFluidNeoN.models.pressure_velocity.simpleAlgorithm import (
    SimpleFvSolution as NeoNSimpleFvSolution,
)

_PATTERN_KEYS_CASE = (
    Path(__file__).parents[1] / "solver" / "incompressibleFluidNeoN" / "cases" / "regexSolverKeys"
)

# Built before the late plugins below are registered, as an imported solver's slice is.
_LATE_SLICE = _slice("LatePlugins", ("ginkgo", "openfoam"))


class _LateSor(PreconditionerPlugin):
    """A preconditioner registered after the slice was built."""

    backend: OpenFoamBackend = "openfoam"
    type: Literal["LateSor"] = Field("LateSor", alias="preconditioner")


class _LateFcg(LinearSolverPlugin):
    """A solver registered after the slice was built."""

    model_config = OPEN

    solver: Literal["LateFcg"] = "LateFcg"
    backend: OpenFoamBackend = "openfoam"
    preconditioner: OpenFoamPreconditionerField = "none"


@pytest.fixture
def late_plugins() -> Iterator[None]:
    """Register the late plugins for one test; the registries are global."""
    preconditioner(_LateSor)
    linear_solver(_LateFcg)
    yield
    del SOLVERS[key_of(_LateFcg, "solver")]
    del PRECONDITIONERS[key_of(_LateSor, "type")]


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
        ("PCG", "PCG"),
        ("PCGL1On", "PCG"),
        ("PCGWithGAMG", "PCG"),
        ("PBiCG", "PBiCG"),
        ("PBiCGStab", "PBiCGStab"),
        ("smoothSolver", "smoothSolver"),
        ("smoothSolverDILU", "smoothSolver"),
        ("GAMG", "GAMG"),
        ("GAMGAdvancedKeys", "GAMG"),
        ("GAMGReuse", "GAMG"),
    ],
)
def test_openfoam_slice_types_an_openfoam_block(name: str, plugin: str) -> None:
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("legacyBlocks")[name]
    config = _slice(f"Typed{name}", _OPENFOAM).model_validate(data)
    assert type(config.solvers["p"]).__name__ == plugin


@pytest.mark.parametrize(
    ("name", "plugin"),
    [
        ("PCG", "Cg"),
        ("PBiCG", "Bicg"),
        ("PBiCGStab", "Bicgstab"),
        ("smoothSolver", "Ir"),
        ("GAMG", "Cg"),
    ],
)
def test_neon_slice_types_an_openfoam_named_block(name: str, plugin: str) -> None:
    """A Ginkgo field types it as the Ginkgo plugin that declares the name its equivalent."""
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("legacyBlocks")[name]
    config = _slice(f"NeonTyped{name}").model_validate(data)
    assert type(config.solvers["p"]).__name__ == plugin


@pytest.mark.parametrize("name", ["PCG", "PCGWithGAMG", "smoothSolver", "GAMG"])
def test_neon_slice_saves_an_openfoam_named_block_as_read(name: str, tmp_path: Path) -> None:
    case = _case_with_p(tmp_path, _blocks("legacyBlocks")[name])
    assert _saved_p(_slice(f"NeonSaved{name}"), case) == _blocks("legacyBlocks")[name]


@pytest.mark.parametrize("copied", [lambda config: config.model_copy(), copy.deepcopy])
@pytest.mark.parametrize("name", ["PCG", "GAMG"])
def test_neon_slice_saves_a_copy_of_an_openfoam_named_block_as_read(
    name: str, copied: Any, tmp_path: Path
) -> None:
    case = _case_with_p(tmp_path, _blocks("legacyBlocks")[name])
    config = copied(_slice(f"NeonCopySaved{name}").load(case_dir=case))
    write_configs([config], case)
    written = _to_python(pyf.dictionary.read(str(case / "system/fvSolution")))["solvers"]
    assert written["p"] == _blocks("legacyBlocks")[name]


def test_neon_slice_keeps_a_block_no_plugin_holds_open() -> None:
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("openfoamBlocks")["SmootherDictionary"]
    config = _slice("NeonOpenSmootherDictionary").model_validate(data)
    assert config.solvers["p"] == _numbers(_blocks("openfoamBlocks")["SmootherDictionary"])


@pytest.mark.parametrize(
    "name",
    [
        "ConfigFileWithTolerance",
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


@pytest.mark.parametrize(
    "name",
    [
        "GamgConfigFile",
        "PcgConfigFile",
        "CgConfigFile",
        "ConfigFileNoSolver",
        "GinkgoConfigFileAndType",
        "GinkgoConfigFileAndPreconditioner",
    ],
)
@pytest.mark.parametrize("backends", [_NEON, _OPENFOAM, ("ginkgo", "openfoam")])
def test_slice_refuses_a_config_file_it_does_not_run(name: str, backends: tuple[str, ...]) -> None:
    """Kept as an open block, the file would run in place of the solver the block names."""
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("misplacedConfigFiles")[name]
    with pytest.raises(ValidationError, match="configFile"):
        _slice(f"MisplacedConfigFile{name}{len(backends)}{backends[0]}", backends).model_validate(
            data
        )


@pytest.mark.parametrize("field", ["p", "U"])
def test_neon_slice_accepts_any_solver_on_any_field(field: str) -> None:
    data = _fixture_data()
    data["solvers"][field] = _blocks("ginkgoBlocks")["NativeCriteria"]
    assert type(_slice(f"AnySolver{field}").model_validate(data).solvers[field]).__name__ == (
        "Ginkgo"
    )


@pytest.mark.parametrize(("field", "solver"), [("p", "PCG"), ("U", "smoothSolver")])
def test_neon_form_defaults_use_the_names_the_mapper_reads(field: str, solver: str) -> None:
    """NeoN's fvSolution mapper translates OpenFOAM's names; it reads no Ginkgo short name."""
    assert _slice(f"Defaults{field}").form_defaults()["solvers"][field]["solver"] == solver


@pytest.mark.parametrize(("backends", "solver"), [(_NEON, "Cg"), (_OPENFOAM, "PCG")])
def test_form_defaults_validate_against_their_slice(backends: tuple[str, ...], solver: str) -> None:
    slice_cls = _slice(f"ValidDefaults{len(backends)}", backends)
    assert slice_cls.model_validate(slice_cls.form_defaults()).solvers["p"].solver == solver


@pytest.mark.parametrize("backends", [_NEON, _OPENFOAM])
def test_open_fields_stay_open(backends: tuple[str, ...]) -> None:
    data = _fixture_data()
    data["solvers"]["k"] = _blocks("openfoamBlocks")["LibrarySolver"]
    config = _slice(f"OpenTurbulence{len(backends)}", backends).model_validate(data)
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
    config = _slice(f"Open{name}", _OPENFOAM).model_validate(data)
    assert isinstance(config.solvers["p"], dict) is kept_open


@pytest.mark.parametrize(
    ("spec_slice", "name", "plugin"),
    [
        (NeoNPimpleFvSolution, "Pimple_fvSolution", "Cg"),
        (NeoNSimpleFvSolution, "Simple_fvSolution", "Cg"),
        (PimpleFvSolution, "Pimple_fvSolution", "PCG"),
        (SimpleFvSolution, "Simple_fvSolution", "PCG"),
        (BoussinesqFvSolution, "boussinesq_fvSolution", "PCG"),
    ],
)
def test_solver_slices_are_typed_under_their_config_name(
    spec_slice: Any, name: str, plugin: str
) -> None:
    assert (spec_slice.__name__, plugin in spec_slice.model_json_schema()["$defs"]) == (
        name,
        True,
    )


@pytest.mark.parametrize(
    ("spec_slice", "section", "expected"),
    [
        (
            NeoNPimpleFvSolution,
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
            NeoNSimpleFvSolution,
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
    solvers = schema["properties"]["solvers"]["anyOf"][0]["properties"]["p"]["anyOf"][1]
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


@pytest.mark.parametrize("backends", [_NEON, _OPENFOAM])
def test_slice_warns_about_a_solver_name_no_plugin_holds(backends: tuple[str, ...]) -> None:
    """A typo is kept as an open block, as a library solver is: only the warning shows it."""
    data = _fixture_data()
    data["solvers"]["p"] = {"solver": "PGC", "preconditioner": "DIC"}

    with pytest.warns(UserWarning, match=r"solvers\.p names the solver 'PGC'"):
        _slice(f"Typo{len(backends)}", backends).model_validate(data)


def test_openfoam_field_keeps_a_ginkgo_named_block_open() -> None:
    """The backends are the field's: a pybFoam field holds no Ginkgo plugin."""
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("ginkgoBlocks")["CgIc"]

    with pytest.warns(UserWarning, match=r"solvers\.p names the solver 'Cg'"):
        config = _slice("OpenfoamFieldGinkgoName", _OPENFOAM).model_validate(data)
    assert isinstance(config.solvers["p"], dict)


def test_block_covering_no_declared_field_stays_open() -> None:
    data = _fixture_data()
    data["solvers"]["k"] = _blocks("legacyBlocks")["PCG"]
    config = _slice("UndeclaredKnownName").model_validate(data)
    assert isinstance(config.solvers["k"], dict)


def _case_with_pattern(tmp_path: Path, block: dict[str, Any]) -> Path:
    """A case copy whose ``p`` and ``U`` read ``block`` from the pattern key ``"(p|U)"``."""
    case = Path(shutil.copytree(_CASE, tmp_path / "case"))
    path = case / "system" / "fvSolution"
    root = pyf.dictionary.read(str(path))
    solvers = root.subDict("solvers")
    solvers.remove("p")
    solvers.remove("U")
    _fill(solvers.subDictOrAdd(pyf.Pattern("(p|U)")), block)
    root.write(str(path))
    return case


@pytest.mark.parametrize(
    ("file", "name", "expected"),
    [
        ("legacyBlocks", "PCG", {"p": "PCG", "U": "Cg"}),
        ("ginkgoBlocks", "CgIc", {"p": "dict", "U": "Cg"}),
    ],
)
def test_fields_read_from_one_pattern_key_take_their_own_backends(
    file: str, name: str, expected: dict[str, str], tmp_path: Path
) -> None:
    """Each field resolves the pattern's block on its own and is typed by its own backends."""
    slice_cls = Model(f"PatternCovers{name}").config(fvSolution)
    slice_cls.add("p", backend="openfoam")
    slice_cls.add("U", backend="ginkgo")
    case = _case_with_pattern(tmp_path, _blocks(file)[name])

    solvers = slice_cls.load(case_dir=case).solvers

    assert {field: type(solvers[field]).__name__ for field in expected} == expected


@pytest.mark.parametrize(("backend", "plugin"), [("ginkgo", "Cg"), ("openfoam", "PCG")])
def test_added_field_is_typed_by_the_plugins_of_its_backend(backend: str, plugin: str) -> None:
    slice_cls = Model(f"AddedOn{backend}").config(fvSolution)
    slice_cls.add("p", "U", backend=backend)
    data = _fixture_data()
    data["solvers"]["p"] = _blocks("legacyBlocks")["PCG"]
    assert type(slice_cls.model_validate(data).solvers["p"]).__name__ == plugin


def test_a_field_added_again_gains_the_new_backends_after_its_own() -> None:
    slice_cls = Model("AddedTwice").config(fvSolution)
    slice_cls.add("p", backend="openfoam")
    slice_cls.add("p", backend="ginkgo")
    arms = slice_cls.model_json_schema()["properties"]["solvers"]["anyOf"][0]["properties"]["p"]
    mappings = [set(arm["discriminator"]["mapping"]) for arm in arms["anyOf"][:2]]
    assert ("PCG" in mappings[0], "Cg" in mappings[1]) == (True, True)
