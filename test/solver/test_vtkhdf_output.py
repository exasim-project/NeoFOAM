# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The ``vtkhdf:`` block's ``precision`` and ``compression``, read from ``controlDict.yaml``.

The writer's handling of them is tested in NeoN (``neon.vtkhdf``); here only what the
solver output passes it: the defaults (float64, deflate level 1), a block that sets
both, and a precision the writer has not, refused when the block is read. Also the
file of a patch, named after the patch with ``.vtkhdf`` appended (a dot in the name is
kept), and that the module reads the block without importing NeoN's writer (a fresh
interpreter, since NeoN may be imported in this one already).

Regions on threads (multiRun) never write HDF5 at the same time: NeoN's writer and h5py
(the case index) may share one libhdf5, as in a conda environment, which is not
thread-safe, and two regions writing at once there deadlock. Two regions' outputs write
from two threads into probe writers that sleep in each call and record any call that
overlaps another; the outputs are bare ``RegionOutput`` objects, without a mesh or
fields, since only the order of the HDF5 calls is under test.
"""

import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from neofoam.solver.vtkhdf_output import RegionOutput, VtkHdfConfig, _block, _Dataset
from neofoam.tooling.casebuild import CaseDir, empty, write


def _case(vtkhdf: dict[str, object], tmp_path: Path) -> CaseDir:
    """A case whose ``system/controlDict.yaml`` holds the block ``vtkhdf``."""
    return (empty() | write("system/controlDict.yaml", {"vtkhdf": vtkhdf})).build_at(
        tmp_path / "case"
    )


@pytest.mark.parametrize(
    ("vtkhdf", "precision", "compression"),
    [
        pytest.param({}, "f64", 1, id="defaults"),
        pytest.param({"precision": "f32", "compression": 0}, "f32", 0, id="f32Uncompressed"),
    ],
)
def test_vtkhdf_config_reads_precision_and_compression(
    vtkhdf: dict[str, object], precision: str, compression: int, tmp_path: Path
) -> None:
    config = VtkHdfConfig.load(case_dir=_case(vtkhdf, tmp_path).path)

    assert (config.precision, config.compression) == (precision, compression), vtkhdf


def test_vtkhdf_config_refuses_an_unknown_precision(tmp_path: Path) -> None:
    case = _case({"precision": "f8"}, tmp_path)

    with pytest.raises(ValidationError, match="precision"):
        VtkHdfConfig.load(case_dir=case.path)


@pytest.mark.parametrize(
    ("assembly", "file"),
    [
        (("patches", "wall.a"), "patches/wall.a.vtkhdf"),
        (("patches", "wall.b"), "patches/wall.b.vtkhdf"),
        (("internalMesh",), "internalMesh.vtkhdf"),
    ],
)
def test_vtkhdf_block_file_keeps_the_patch_name(assembly: tuple[str, ...], file: str) -> None:
    assert _block(assembly).file == Path(file)


def test_vtkhdf_output_imports_without_neons_writer() -> None:
    script = "import sys, neofoam.solver.vtkhdf_output; print(sorted(m for m in sys.modules if m.startswith('neon.vtkhdf')))"  # noqa: E501

    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert result.stdout.strip() == "[]"


class _OverlapProbe:
    """Records every HDF5 call that starts while another one is running."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = 0
        self.overlaps: list[str] = []

    def call(self, name: str) -> None:
        with self._lock:
            if self._running:
                self.overlaps.append(name)
            self._running += 1
        time.sleep(0.01)
        with self._lock:
            self._running -= 1


def _region_output(region: str, probe: _OverlapProbe) -> RegionOutput:
    """A region's output whose cells file and case index call ``probe`` instead of HDF5."""
    output = object.__new__(RegionOutput)
    output._ctx = SimpleNamespace(time=SimpleNamespace(value=0.001))
    output._names = []
    output._extra = {}
    writer = SimpleNamespace(write=lambda *args, **kwargs: probe.call(f"{region} write"))
    output._datasets = [_Dataset(_block((region, "internalMesh")), writer, None)]
    output._update_index = lambda: probe.call(f"{region} index")  # type: ignore[method-assign]
    return output


def test_vtkhdf_output_regions_on_threads_write_one_at_a_time() -> None:
    probe = _OverlapProbe()
    outputs = [_region_output(region, probe) for region in ("fluid", "solid")]
    threads = [
        threading.Thread(target=lambda o=output: [o.write() for _ in range(10)])
        for output in outputs
    ]

    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert probe.overlaps == []
