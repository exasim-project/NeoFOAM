# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``neofoam.solver.regions`` on a ``T`` with coupled patches and on the ``participants``.

The ``T`` files are casebuild ``field`` steps: ``COUPLED`` marks its ``interface`` for
``coupledTemperature``; ``WRITTEN`` is ``T`` as OpenFOAM writes a ``fixedValue`` interface: no
``coupled`` entry. A plain participant name is the entry without an executor of its own. The
value fraction is one division of exact binary values: ``ROUND_OFF``.
"""

import gzip
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from _compare import assert_close
from _templates.regions import participants
from algorithms.vof._assertions import ROUND_OFF
from pydantic import BaseModel, ValidationError

from neofoam.fields.bc import FixedValueBC, GenericBC, ZeroGradientBC
from neofoam.fields.value_types import to_nonuniform_literal
from neofoam.solver.regions import (
    ControlDictConfig,
    CoupledEntriesWriteHook,
    NearWallTemperature,
    coupled_entries,
    keep_coupled_entries,
    restore_coupled_entries,
)
from neofoam.tooling.casebuild import Dim, Pipeline, empty, field

PATCH_TYPES = {"coupledTemperature": "calculated", "coupledHeatFlux": "calculated"}
WRITTEN_TYPES = {"coupledTemperature": "fixedValue"}
ENTRY = b"        coupled         coupledTemperature;\n"
# a plain name runs on one process, without an executor of its own
ENTRIES = {"left": "a", "right": {"solver": "b", "processes": 3, "executor": "CPU"}}


def _temperature(interface: BaseModel) -> Pipeline:
    """A ``T`` of 300 K whose patch ``interface`` is *interface*."""
    return empty() | field(
        "T",
        dimensions=Dim.TEMPERATURE,
        internal=300.0,
        bc={"outer": FixedValueBC(value=400.0), "interface": interface, "walls": ZeroGradientBC()},
    )


COUPLED = _temperature(GenericBC(type="calculated", coupled="coupledTemperature", value=300.0))
UNKNOWN_CONDITION = _temperature(
    GenericBC(type="calculated", coupled="coupledPressure", value=300.0)
)
WRONG_TYPE = _temperature(GenericBC(type="fixedValue", coupled="coupledTemperature", value=300.0))
WRITTEN = empty() | field(
    "T",
    dimensions=Dim.TEMPERATURE,
    internal=300.0,
    bc={
        "inlet": FixedValueBC(value=300.0),
        "interface": FixedValueBC(value=to_nonuniform_literal([301.5, 302.5])),
        "interfaceToo": ZeroGradientBC(),
    },
)


def _built(case: Pipeline, tmp_path: Path) -> Path:
    """The ``T`` of *case*, built under *tmp_path*."""
    return case.build_at(tmp_path / "case").path / "0" / "T"


@pytest.fixture
def written(tmp_path: Path) -> Path:
    """The ``T`` OpenFOAM writes, outside any time directory."""
    return _built(WRITTEN, tmp_path)


def test_coupled_entries_maps_each_coupled_patch_to_its_condition(tmp_path: Path) -> None:
    path = _built(COUPLED, tmp_path)

    assert coupled_entries(path, PATCH_TYPES) == {"interface": "coupledTemperature"}


@pytest.mark.parametrize(
    ("case", "message"),
    [
        (UNKNOWN_CONDITION, "patch interface is coupled as 'coupledPressure'; known: "),
        (WRONG_TYPE, "has type fixedValue; a coupledTemperature patch is 'calculated'"),
    ],
    ids=["unknownCondition", "wrongType"],
)
def test_coupled_entries_rejects_an_unknown_condition_or_type(
    case: Pipeline, message: str, tmp_path: Path
) -> None:
    path = _built(case, tmp_path)

    with pytest.raises(ValueError, match=message):
        coupled_entries(path, PATCH_TYPES)


def _load(entries: dict[str, Any], tmp_path: Path) -> ControlDictConfig:
    return ControlDictConfig.load(case_dir=participants(entries).build_at(tmp_path / "case").path)


def test_participants_name_each_region_s_solver(tmp_path: Path) -> None:
    config = _load(ENTRIES, tmp_path)

    assert config.solvers() == {"left": "a", "right": "b"}


def test_participants_take_a_plain_name_without_an_executor_of_its_own(tmp_path: Path) -> None:
    config = _load(ENTRIES, tmp_path)

    assert {region: entry.executor for region, entry in config.participants.items()} == {
        "left": None,
        "right": "CPU",
    }


# ENTRIES: a plain name; default_processes: an entry without processes
@pytest.mark.parametrize(
    ("entries", "processes"),
    [
        pytest.param(ENTRIES, {"left": 1, "right": 3}, id="entries"),
        pytest.param({"left": {"solver": "a"}}, {"left": 1}, id="default_processes"),
    ],
)
def test_participants_default_a_region_to_one_process(
    entries: dict[str, Any], processes: dict[str, int], tmp_path: Path
) -> None:
    config = _load(entries, tmp_path)

    assert config.processes() == processes


@pytest.mark.parametrize(
    ("partner", "own", "fraction"),
    [(3.0, 1.0, 0.75), (1.0, 1.0, 0.5), (1.0, 999.0, 1e-3)],
)
def test_near_wall_temperature_weights_by_the_partner_s_share_of_kdelta(
    partner: float, own: float, fraction: float
) -> None:
    data = NearWallTemperature(T=[300.0, 310.0], kDelta=[partner, partner])

    # kDelta_partner / (kDelta_partner + kDelta_own)
    assert_close(data.value_fraction([own, own]), np.full(2, fraction), ROUND_OFF, "valueFraction")


@pytest.mark.parametrize(
    "entry",
    [
        pytest.param({"solver": "a", "processes": 0}, id="zero_processes"),
        pytest.param({"solver": "a", "processes": 2, "threads": 1}, id="unknown_entry"),
        pytest.param({"executor": "CPU"}, id="no_solver"),
    ],
)
def test_participants_reject_an_invalid_entry(entry: dict[str, Any], tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        _load({"left": entry}, tmp_path)


def test_restore_coupled_entries_adds_the_entry_to_that_patch_only(written: Path) -> None:
    original = written.read_bytes()

    restore_coupled_entries(written, {"interface": "coupledTemperature"})

    assert coupled_entries(written, WRITTEN_TYPES) == {"interface": "coupledTemperature"}
    assert written.read_bytes().replace(ENTRY, b"") == original


def test_restore_coupled_entries_adds_an_entry_once(written: Path) -> None:
    restore_coupled_entries(written, {"interface": "coupledTemperature"})
    restore_coupled_entries(written, {"interface": "coupledTemperature"})

    assert written.read_bytes().count(b"coupled ") == 1


def test_restore_coupled_entries_edits_a_compressed_file(written: Path, tmp_path: Path) -> None:
    (tmp_path / "T.gz").write_bytes(gzip.compress(written.read_bytes()))

    restore_coupled_entries(tmp_path / "T", {"interface": "coupledTemperature"})

    assert not (tmp_path / "T").exists()
    assert b"    {\n" + ENTRY + b"        type            fixedValue;\n" in gzip.decompress(
        (tmp_path / "T.gz").read_bytes()
    )


def test_restore_coupled_entries_rejects_a_patch_the_file_lacks(written: Path) -> None:
    with pytest.raises(ValueError, match="no patch wall in boundaryField"):
        restore_coupled_entries(written, {"wall": "coupledTemperature"})


class _OpenFoamWrite:
    """Writes *written* as T into ``<case>/<time>/<region_dir>``, as OpenFOAM does."""

    def __init__(self, written: Path, case: Path, region_dir: str = "") -> None:
        self.written = written
        self.case = case
        self.time = "0.5"
        self.region_dir = region_dir

    def timeName(self) -> str:
        return self.time

    def write_fields(self, fields: Any) -> None:
        directory = self.case / self.time / self.region_dir
        directory.mkdir(parents=True)
        shutil.copy(self.written, directory / "T")


def test_keep_coupled_entries_leaves_an_uncoupled_writer_alone(
    written: Path, tmp_path: Path
) -> None:
    inner = _OpenFoamWrite(written, tmp_path)
    writer = SimpleNamespace(hook=inner)

    keep_coupled_entries(writer, inner, tmp_path, {"T": {}})

    assert writer.hook is inner


def test_keep_coupled_entries_adds_them_after_each_write(written: Path, tmp_path: Path) -> None:
    inner = _OpenFoamWrite(written, tmp_path)
    writer = SimpleNamespace(hook=inner)

    keep_coupled_entries(writer, inner, tmp_path, {"T": {"interface": "coupledTemperature"}})

    assert isinstance(writer.hook, CoupledEntriesWriteHook) and writer.hook.inner is inner
    for time in ("0.5", "1"):
        inner.time = time
        writer.hook.write_fields({})
        assert coupled_entries(tmp_path / time / "T", WRITTEN_TYPES) == {
            "interface": "coupledTemperature"
        }, f"written T at {time}"


def test_keep_coupled_entries_adds_them_to_the_mesh_region_s_files(
    written: Path, tmp_path: Path
) -> None:
    inner = _OpenFoamWrite(written, tmp_path, region_dir="solid")
    writer = SimpleNamespace(hook=inner)
    keep_coupled_entries(
        writer, inner, tmp_path, {"T": {"interface": "coupledTemperature"}}, "solid"
    )

    writer.hook.write_fields({})

    assert coupled_entries(tmp_path / "0.5" / "solid" / "T", WRITTEN_TYPES) == {
        "interface": "coupledTemperature"
    }
