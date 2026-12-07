# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""multiRun runs two uncoupled regions, each as its own single-region run would.

The regions of ``TWO_REGIONS`` differ in mesh, diffusivity and temperatures, so
a region reading the other's files or missing a step would differ. Both runs do the
same floating-point operations in the same order, hence ``ROUND_OFF`` (5e-15 of the
peak) as the tolerance. A single-region run is a region's files of ``TWO_REGIONS``, its
times without regions; the old layout is ``TWO_REGIONS`` with each region's files moved
into ``<region>/``.
NeoN (Kokkos) comes up once, on the main thread, before the region threads start.
"""

import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import neon._neon as nn
import numpy as np
import pytest
from _compare import assert_close
from algorithms.vof._assertions import ROUND_OFF

from neofoam.framework.context import Context
from neofoam.framework.coupling import coupling
from neofoam.solver import neon_runtime
from neofoam.solver.multiRun import run
from neofoam.tooling.casebuild import copy, empty, patch
from solver.multiRun.cases import TWO_REGIONS
from solver.multiRun.slab_solver import slab


@pytest.fixture(scope="module")
def regions(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Context]:
    run_dir = TWO_REGIONS.build_at(tmp_path_factory.mktemp("multiRun") / "case").path
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.chdir(run_dir)
        return run()


@pytest.mark.parametrize("region", ["left", "right"])
def test_uncoupled_region_matches_its_single_region_run(
    regions: dict[str, Context], region: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    two_regions = TWO_REGIONS.build_at(tmp_path / "two_regions").path
    alone = (
        empty()
        | copy(two_regions / "system", "system")
        | patch("system/controlDict.yaml", remove=["participants"])
        | copy(two_regions / "0" / region, "0")
        | copy(two_regions / "constant" / region, "constant")
    )
    monkeypatch.chdir(alone.build_at(tmp_path / region).path)

    alone = slab.instantiate().run()

    assert_close(
        regions[region].fields["T"],
        np.asarray(alone.fields["T"]),
        ROUND_OFF,
        f"region {region} vs its single-region run",
    )


def test_uncoupled_regions_step_the_same_times(regions: dict[str, Context]) -> None:
    assert [(ctx.region, ctx.time.index) for ctx in regions.values()] == [
        ("left", 10),
        ("right", 10),
    ]


def test_run_initializes_neon_on_the_main_thread_before_the_regions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    initialized: list[tuple[list[str], str]] = []
    monkeypatch.setattr(neon_runtime, "_neon_initialized", False)
    monkeypatch.setattr(neon_runtime, "atexit", SimpleNamespace(register=lambda _f: None))
    monkeypatch.setattr(
        nn, "initialize", lambda argv: initialized.append((argv, threading.current_thread().name))
    )
    monkeypatch.chdir(TWO_REGIONS.build_at(tmp_path / "case").path)

    run()

    assert initialized == [(["multiRun"], "MainThread")]


def test_run_refuses_regions_in_the_old_per_region_layout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_dir = TWO_REGIONS.build_at(tmp_path / "case").path
    for region in ("left", "right"):
        (run_dir / region).mkdir()
        for part in ("0", "constant"):
            shutil.move(run_dir / part / region, run_dir / region / part)
    monkeypatch.chdir(run_dir)

    with pytest.raises(ValueError) as error:
        run()

    assert str(error.value).startswith(
        "the regions ['left', 'right'] keep their files in <region>/{0,constant,system}; "
        "a multiRun case has OpenFOAM's multi-region layout: constant/<region>/polyMesh"
    )


def test_uncoupled_regions_run_without_coupling_ops(regions: dict[str, Context]) -> None:
    for ctx in regions.values():
        assert len(coupling(ctx).operations()) == 0
