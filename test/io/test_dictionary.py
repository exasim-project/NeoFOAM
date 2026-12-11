# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Dictionary reads the same entries the same way from every backend.

The pybFoam dict is read from ``cases/dictionary/system/fvSolution``; the NeoN and
plain-Python dicts are built through ``Dictionary.from_python`` from the mirror
``fvSolution.yaml``, whose regex keys are quoted the way the NeoN conversion
(``NeoFOAM::convert``) stores them. Every test runs on all three backends.
"""

from pathlib import Path
from typing import Any

import neon as nn
import pybFoam as pyf
import pytest
import yaml

from neofoam.foam.algorithm_configs import PimpleAlgorithmConfig
from neofoam.io import BaseConfig, Dictionary

CASE = Path(__file__).parent / "cases" / "dictionary"


@pytest.fixture(params=["pybfoam", "neon", "python"])
def fv_solution(request: pytest.FixtureRequest) -> Dictionary:
    if request.param == "pybfoam":
        return Dictionary(pyf.dictionary.read(str(CASE / "system" / "fvSolution")))
    data = yaml.safe_load((CASE / "fvSolution.yaml").read_text())
    return Dictionary.from_python(data, backend=request.param)


def test_dictionary_reads_nested_path(fv_solution: Dictionary) -> None:
    assert fv_solution["solvers", "p", "tolerance"] == 1e-06
    assert fv_solution["solvers"]["p"]["solver"] == "PCG"


def test_dictionary_returns_sub_dict_as_dictionary(fv_solution: Dictionary) -> None:
    assert isinstance(fv_solution["PIMPLE"], Dictionary)


@pytest.mark.parametrize(
    ("key", "typ", "expected"),
    [
        (("PIMPLE", "nCorrectors"), int, 2),
        (("solvers", "p", "relTol"), float, 0.05),
        (("solvers", "p", "solver"), str, "PCG"),
        (("gradSchemes", "default"), str, "Gauss linear"),
        (("gradSchemes", "default"), list[str], ["Gauss", "linear"]),
        (("PIMPLE", "pRefPoint"), list[str], ["0", "0", "0.1"]),
    ],
)
def test_dictionary_get_typed_reads_entry(
    fv_solution: Dictionary, key: tuple[str, ...], typ: Any, expected: Any
) -> None:
    value = fv_solution.get[typ](key)
    assert value == expected
    assert type(value) is type(expected)


def test_dictionary_get_typed_missing_key_raises_key_error(fv_solution: Dictionary) -> None:
    with pytest.raises(KeyError):
        fv_solution.get[int](("PIMPLE", "nOuterCorrectors"))


def test_dictionary_get_typed_default_replaces_missing_key(fv_solution: Dictionary) -> None:
    assert fv_solution.get[int](("PIMPLE", "nOuterCorrectors"), 1) == 1


def test_dictionary_get_typed_default_ignored_for_present_key(fv_solution: Dictionary) -> None:
    assert fv_solution.get[int](("PIMPLE", "nCorrectors"), 1) == 2


def test_dictionary_get_takes_type_from_default(fv_solution: Dictionary) -> None:
    assert fv_solution.get(("PIMPLE", "momentumPredictor"), True) is False


@pytest.mark.parametrize(
    ("key", "typ"),
    [
        (("solvers", "p", "solver"), int),
        (("solvers", "p", "solver"), bool),
        (("solvers", "p"), float),
    ],
)
def test_dictionary_get_typed_wrong_type_raises_type_error(
    fv_solution: Dictionary, key: tuple[str, ...], typ: type
) -> None:
    with pytest.raises(TypeError):
        fv_solution.get[typ](key)


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        (("PIMPLE", "momentumPredictor"), False),
        (("PIMPLE", "consistent"), True),
        (("solvers", "alpha.water", "MULESCorr"), True),
    ],
)
def test_dictionary_get_bool_parses_switch_words(
    fv_solution: Dictionary, key: tuple[str, ...], expected: bool
) -> None:
    assert fv_solution.get[bool](key) is expected


def test_dictionary_regex_key_answers_matching_name(fv_solution: Dictionary) -> None:
    assert fv_solution["solvers", "k", "solver"] == "smoothSolver"


@pytest.mark.parametrize(
    ("name", "expected"),
    [("epsilon", True), ("alpha.water", True), ("omega", False), ("U2", False)],
)
def test_dictionary_contains_follows_regex_keys(
    fv_solution: Dictionary, name: str, expected: bool
) -> None:
    assert (name in fv_solution["solvers"]) is expected


def test_dictionary_iterates_keys_as_written(fv_solution: Dictionary) -> None:
    assert sorted(fv_solution["solvers"]) == ["(U|k|epsilon)", "alpha.water.*", "p"]
    assert len(fv_solution["solvers"]) == 3


def test_dictionary_to_python_types_leaves(fv_solution: Dictionary) -> None:
    assert fv_solution["PIMPLE"].to_python() == {
        "nCorrectors": 2,
        "momentumPredictor": "no",
        "consistent": "on",
        "pRefPoint": ["0", "0", "0.1"],
    }


@pytest.mark.parametrize("backend", ["pybfoam", "neon", "python"])
def test_dictionary_from_python_round_trips_to_python(
    fv_solution: Dictionary, backend: str
) -> None:
    data = fv_solution["solvers", "p"].to_python()
    assert Dictionary.from_python(data, backend=backend).to_python() == data  # type: ignore[arg-type]


@pytest.mark.parametrize("backend", ["pybfoam", "neon", "python"])
def test_dictionary_from_python_keeps_regex_keys(fv_solution: Dictionary, backend: str) -> None:
    data = fv_solution["solvers"].to_python()
    assert '"(U|k|epsilon)"' in data
    copy = Dictionary.from_python(data, backend=backend)  # type: ignore[arg-type]
    assert copy["k", "solver"] == "smoothSolver"
    assert "alpha.water" in copy
    assert copy.to_python() == data


def test_dictionary_wrong_type_writes_nothing_to_stderr(
    fv_solution: Dictionary, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TypeError):
        fv_solution.get[int](("solvers", "p", "solver"))
    with pytest.raises(TypeError):
        fv_solution.get[float](("solvers", "p"))
    assert capfd.readouterr().err == ""


def test_dictionary_from_python_wraps_plain_dict() -> None:
    d = Dictionary.from_python({"PISO": {"nCorrectors": 2, "momentumPredictor": "yes"}})
    assert d.get[int](("PISO", "nCorrectors")) == 2
    assert d.get[bool](("PISO", "momentumPredictor")) is True


def test_dictionary_native_is_wrapped_object() -> None:
    native = pyf.dictionary.read(str(CASE / "system" / "fvSolution"))
    assert Dictionary(native).native is native


def test_dictionary_get_vec3_parses_vector(fv_solution: Dictionary) -> None:
    point = fv_solution.get[nn.Vec3](("PIMPLE", "pRefPoint"))
    assert (point.x, point.y, point.z) == (0.0, 0.0, 0.1)


def test_dictionary_get_token_list_reads_scheme(fv_solution: Dictionary) -> None:
    scheme = fv_solution.get[nn.TokenList](("gradSchemes", "default"))
    assert scheme.size() == 2


def test_base_config_from_dict_reads_block_with_defaults(fv_solution: Dictionary) -> None:
    controls = PimpleAlgorithmConfig.from_dict(fv_solution["PIMPLE"])
    assert (controls.nCorrectors, controls.momentumPredictor, controls.nOuterCorrectors) == (
        2,
        False,
        1,
    )


class _ListConfig(BaseConfig):
    cells: list[int] = []


@pytest.mark.parametrize("backend", ["neon", "python"])
def test_base_config_from_dict_keeps_typed_list_leaves(backend: str) -> None:
    # Typed backends hand a list field its values, not their OpenFOAM text "1 2".
    data = Dictionary.from_python({"cells": [1, 2]}, backend=backend)
    assert _ListConfig.from_dict(data).cells == [1, 2]
