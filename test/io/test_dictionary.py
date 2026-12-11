# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``Dictionary`` contract, run against every backend.

``Dictionary`` only dispatches; each backend meets the contract or raises. A gap
is a strict xfail naming the backend and the upstream repo, so it turns into a
failure (a reminder to drop the mark) once the backend is fixed.

The pybFoam dict is read from ``cases/dictionary/system/fvSolution``; the plain-Python
dict is the mirror ``fvSolution.yaml``, whose regex keys are quoted the way the NeoN
conversion (``NeoFOAM::convert``) stores them. NeoN dicts are in-memory only, so the
NeoN one is filled from that mapping by ``_neon``, keeping each leaf's Python type,
as production fills them from configs. Regex lookup is OpenFOAM's: NeoN holds literal
keys only, so regex tests run on pybFoam and the mapping.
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
BACKENDS = ["pybfoam", "neon", "python"]

# One line per backend gap: what the backend cannot do, and where to fix it.
PYF_TEXT_LIST = "pybFoam limitation: a multi-token entry reads only as text (pybFoam)"
PYF_NO_LIST = "pybFoam limitation: get[T] has no list type (pybFoam)"
PYF_NO_NEON = "pybFoam limitation: get[T] takes no NeoN type (pybFoam)"
PYF_INT_TRUNC = "pybFoam limitation: get[int] truncates a scalar 1e-06 to 0 (pybFoam)"
NEON_TEXT = "NeoN limitation: get[str] does not render a TokenList as text (exasim-project/NeoN)"
NEON_VEC3 = "NeoN limitation: get[Vec3] does not read a 3-token list (exasim-project/NeoN)"
PY_TEXT = "python backend: a list leaf has no OpenFOAM text form (NeoFOAM)"
PY_NO_NEON = "python backend: a list leaf is no NeoN type (NeoFOAM)"


def limits(**reasons: str) -> pytest.MarkDecorator:
    """Mark the backends (by fixture name) for which a contract test is a known gap."""
    return pytest.mark.limits(**reasons)


def _neon(data: dict[str, Any]) -> Any:
    """A ``neon.Dictionary`` holding ``data``'s entries with their Python types."""
    out = nn.Dictionary()
    for key, value in data.items():
        if isinstance(value, dict):
            out.insert_dict(key, _neon(value))
        elif isinstance(value, list):
            tokens = nn.TokenList()
            for token in value:
                _insert(tokens, token)
            out.insert_token_list(key, tokens)
        else:
            _insert(out, value, key)
    return out


def _insert(target: Any, value: Any, *key: str) -> None:
    """Insert ``value`` into a NeoN dict (under ``key``) or token list with its type."""
    inserts = {bool: target.insert_bool, int: target.insert_int, float: target.insert_double}
    inserts.get(type(value), target.insert_string)(*key, value)


def _load(backend: str, name: str) -> Dictionary:
    """The dict ``system/<name>`` on ``backend``: the file itself, or its YAML mirror."""
    if backend == "pybfoam":
        return Dictionary(pyf.dictionary.read(str(CASE / "system" / name)))
    data = yaml.safe_load((CASE / f"{name}.yaml").read_text())
    return Dictionary(_neon(data) if backend == "neon" else data)


@pytest.fixture(params=BACKENDS)
def fv_solution(request: pytest.FixtureRequest) -> Dictionary:
    marker = request.node.get_closest_marker("limits")
    if marker is not None and request.param in marker.kwargs:
        request.applymarker(pytest.mark.xfail(strict=True, reason=marker.kwargs[request.param]))
    return _load(request.param, "fvSolution")


# --- lookup ---------------------------------------------------------------------


def test_dictionary_reads_nested_path(fv_solution: Dictionary) -> None:
    assert fv_solution["solvers", "p", "tolerance"] == 1e-06
    assert fv_solution["solvers"]["p"]["solver"] == "PCG"


def test_dictionary_returns_sub_dict_as_dictionary(fv_solution: Dictionary) -> None:
    assert isinstance(fv_solution["PIMPLE"], Dictionary)


def test_dictionary_missing_key_raises_key_error(fv_solution: Dictionary) -> None:
    with pytest.raises(KeyError):
        fv_solution["PIMPLE", "nOuterCorrectors"]


@pytest.mark.parametrize("backend", ["pybfoam", "python"])
def test_dictionary_regex_key_answers_matching_name(backend: str) -> None:
    assert _load(backend, "fvSolution")["solvers", "k", "solver"] == "smoothSolver"


@pytest.mark.parametrize("backend", ["pybfoam", "python"])
@pytest.mark.parametrize(
    ("name", "expected"),
    [("epsilon", True), ("alpha.water", True), ("omega", False), ("U2", False)],
)
def test_dictionary_contains_follows_regex_keys(backend: str, name: str, expected: bool) -> None:
    assert (name in _load(backend, "fvSolution")["solvers"]) is expected


@pytest.mark.parametrize("name", ["epsilon", "alpha.water", "omega"])
def test_dictionary_neon_lookup_is_literal(name: str) -> None:
    assert name not in _load("neon", "fvSolution")["solvers"]


@pytest.mark.parametrize("backend", ["pybfoam", "python"])
def test_dictionary_overlapping_regex_keys_last_written_wins(backend: str) -> None:
    d = _load(backend, "overlappingRegex")
    assert d["solvers", "kFinal", "relTol"] == 0.0
    assert d["solvers", "k", "relTol"] == 0.1


def test_dictionary_iterates_keys_as_written(fv_solution: Dictionary) -> None:
    assert sorted(fv_solution["solvers"]) == ["(U|k|epsilon)", "alpha.water.*", "p"]
    assert len(fv_solution["solvers"]) == 3


def test_dictionary_iterated_regex_key_reads_its_entry(fv_solution: Dictionary) -> None:
    assert dict(fv_solution["solvers"])["(U|k|epsilon)"]["solver"] == "smoothSolver"


# --- typed reads ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "typ", "expected"),
    [
        (("PIMPLE", "nCorrectors"), int, 2),
        (("solvers", "p", "relTol"), float, 0.05),
        (("PIMPLE", "nCorrectors"), float, 2.0),
        (("solvers", "p", "solver"), str, "PCG"),
        pytest.param(
            ("gradSchemes", "default"), str, "Gauss linear",
            marks=limits(neon=NEON_TEXT, python=PY_TEXT),
        ),
        pytest.param(
            ("gradSchemes", "default"), list[str], ["Gauss", "linear"],
            marks=limits(pybfoam=PYF_NO_LIST),
        ),
        pytest.param(
            ("PIMPLE", "pRefPoint"), list[str], ["0", "0", "0.1"],
            marks=limits(pybfoam=PYF_NO_LIST),
        ),
    ],
)  # fmt: skip
def test_dictionary_get_typed_reads_entry(
    fv_solution: Dictionary, key: tuple[str, ...], typ: Any, expected: Any
) -> None:
    value = fv_solution.get[typ](key)
    assert value == expected
    assert type(value) is type(expected)


@limits(pybfoam=PYF_TEXT_LIST)
def test_dictionary_reads_leaves_typed(fv_solution: Dictionary) -> None:
    assert dict(fv_solution["PIMPLE"]) == {
        "nCorrectors": 2,
        "momentumPredictor": "no",
        "consistent": "on",
        "pRefPoint": ["0", "0", "0.1"],
    }


@pytest.mark.parametrize(
    "data",
    [
        {"n": 2, "tol": 0.05, "solver": "PCG"},
        {"big": 1234567.0},
        {"flag": True},
        {"scheme": ["Gauss", "linear"]},
    ],
    ids=["scalars", "full_precision", "bool", "list"],
)
@pytest.mark.parametrize("backend", ["neon", "python"])
def test_dictionary_reads_back_in_memory_leaves(backend: str, data: dict[str, Any]) -> None:
    d = Dictionary(_neon(data) if backend == "neon" else data)
    assert {key: d[key] for key in data} == data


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
        (("PIMPLE", "pRefPoint"), float),  # a vector is no scalar
        pytest.param(("solvers", "p", "tolerance"), int, marks=limits(pybfoam=PYF_INT_TRUNC)),
    ],
)
def test_dictionary_get_typed_wrong_type_raises_type_error(
    fv_solution: Dictionary, key: tuple[str, ...], typ: type
) -> None:
    with pytest.raises(TypeError):
        fv_solution.get[typ](key)


def test_dictionary_wrong_type_writes_nothing_to_stderr(
    fv_solution: Dictionary, capfd: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(TypeError):
        fv_solution.get[int](("solvers", "p", "solver"))
    with pytest.raises(TypeError):
        fv_solution.get[float](("solvers", "p"))
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize(
    ("key", "expected"),
    [(("PIMPLE", "momentumPredictor"), False), (("PIMPLE", "consistent"), True)],
)
def test_dictionary_get_bool_parses_switch_words(
    fv_solution: Dictionary, key: tuple[str, ...], expected: bool
) -> None:
    assert fv_solution.get[bool](key) is expected


@pytest.mark.parametrize("backend", ["pybfoam", "python"])
def test_dictionary_get_bool_reads_regex_entry(backend: str) -> None:
    d = _load(backend, "fvSolution")
    assert d.get[bool](("solvers", "alpha.water", "MULESCorr")) is True


def test_dictionary_mapping_reads_typed_entries() -> None:
    d = Dictionary({"PISO": {"nCorrectors": 2, "momentumPredictor": "yes"}})
    assert d.get[int](("PISO", "nCorrectors")) == 2
    assert d.get[bool](("PISO", "momentumPredictor")) is True


def test_dictionary_native_is_wrapped_object() -> None:
    native = pyf.dictionary.read(str(CASE / "system" / "fvSolution"))
    assert Dictionary(native).native is native


@limits(pybfoam=PYF_NO_NEON, neon=NEON_VEC3, python=PY_NO_NEON)
def test_dictionary_get_vec3_parses_vector(fv_solution: Dictionary) -> None:
    point = fv_solution.get[nn.Vec3](("PIMPLE", "pRefPoint"))
    assert (point.x, point.y, point.z) == (0.0, 0.0, 0.1)


@limits(pybfoam=PYF_NO_NEON, python=PY_NO_NEON)
def test_dictionary_get_token_list_reads_scheme(fv_solution: Dictionary) -> None:
    scheme = fv_solution.get[nn.TokenList](("gradSchemes", "default"))
    assert scheme.size() == 2


# --- configs on top -------------------------------------------------------------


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
    data = Dictionary(_neon({"cells": [1, 2]}) if backend == "neon" else {"cells": [1, 2]})
    assert _ListConfig.from_dict(data).cells == [1, 2]
