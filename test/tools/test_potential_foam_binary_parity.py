# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The potentialFoam tool against OpenFOAM v2406's potentialFoam binary.

Each case is built twice: once with its ``system/preprocess.yaml`` ending in the
potentialFoam tool, once without it, followed by the binary with that entry's options
(``-region``, ``-pName``, ``-writephi``), as board_cooling's Allrun does. The preprocess
pipeline, the binary and each read of ``U`` and ``phi`` run in a process of their own
(``_helpers.run``, one ``Foam::Time`` per process); the two are compared, cells and
patches. ``potential_channel`` is one mesh, ``potential_regions`` the air region split off
a two-zone blockMesh. Both have non-orthogonal cells, which the three non-orthogonal
correctors of their ``potentialFlow`` block correct.

The pybFoam backend runs the utility's own operators and solver, so the fields agree
to the 12 digits they are written with (1e-12 of the field's peak over its cells and
patches). The NeoN backend assembles the same Phi laplacian and solves it with
Ginkgo's CG instead of OpenFOAM's PCG, both stopping at a residual of 1e-12, at
iterates that differ by up to 7e-13 of the peak here; the fields agree to 1e-10 of it.
"""

from pathlib import Path
from typing import Optional

import numpy as np
import pybFoam as pyf
import pytest
from _compare import assert_close
from _helpers import run, tool

from neofoam.tooling.casebuild import CaseDir
from neofoam.tools.run import run_preprocess
from tools.region_cases import POTENTIAL_FOAM, meshing_case, potential_case

PEAK_TOLERANCE = {"pybFoam": 1e-12, "NeoN": 1e-10}


def preprocess() -> None:
    """Run the ``system/preprocess.yaml`` of the case in the cwd."""
    run_preprocess(["neofoam"])


def read_fields(region: Optional[str]) -> dict[str, np.ndarray]:
    """``U`` and ``phi`` of *region* (``None``: the case's mesh), by ``<field>/<patch>``.

    ``<patch>`` is ``internalField`` for the cells; patches without faces are left out.
    """
    arguments = pyf.argList(["reader"])
    time = pyf.Time(arguments)  # the mesh refers to the time, the time to the arguments
    mesh = pyf.createMesh(time) if region is None else pyf.createMesh(time, region=region)
    values = {}
    for field in (
        pyf.volVectorField.read_field(mesh, "U"),
        pyf.surfaceScalarField.read_field(mesh, "phi"),
    ):
        boundary = field.boundaryFieldRef()
        names = [boundary[i].name() for i in range(len(boundary)) if len(boundary[i])]
        for name in ["internalField", *names]:
            values[f"{field.name()}/{name}"] = np.asarray(field[name]).copy()
    return values


def _regions(case: str) -> list[Optional[str]]:
    return POTENTIAL_FOAM[case].get("regions") or [None]


def _run_binary(case: CaseDir, name: str) -> None:
    """Mesh *case*, then run the potentialFoam binary with the options of case *name*."""
    run(case, preprocess)
    entry = POTENTIAL_FOAM[name]
    options = ["-pName", entry["pName"], *(["-writephi"] if entry["writephi"] else [])]
    for region in _regions(name):
        run(case, tool("potentialFoam", *(["-region", region] if region else []), *options))


def _whole(fields: dict[str, np.ndarray], name: str) -> np.ndarray:
    """Field *name*'s cell and patch values, one flat array in key order."""
    return np.concatenate(
        [v.ravel() for k, v in sorted(fields.items()) if k.startswith(f"{name}/")]
    )


@pytest.mark.parametrize("backend", ["pybFoam", "NeoN"])
@pytest.mark.parametrize("case", ["potential_channel", "potential_regions"])
def test_potential_foam_matches_the_binary(tmp_path: Path, case: str, backend: str) -> None:
    binary = meshing_case(case).build_at(tmp_path / "binary")
    _run_binary(binary, case)
    tool_case = potential_case(case, backend=backend).build_at(tmp_path / "tool")

    run(tool_case, preprocess)

    for region in _regions(case):
        expected = run(binary, read_fields, region=region)
        actual = run(tool_case, read_fields, region=region)
        assert actual.keys() == expected.keys()
        for name in ("U", "phi"):
            assert_close(
                _whole(actual, name),
                _whole(expected, name),
                PEAK_TOLERANCE[backend],
                f"{case}, {backend} backend, region {region}: {name}",
            )


@pytest.mark.parametrize("writephi", [True, False])
def test_potential_foam_writes_phi_with_writephi(tmp_path: Path, writephi: bool) -> None:
    case = potential_case("potential_channel", writephi=writephi).build_at(tmp_path / "case")

    run(case, preprocess)

    assert (case.path / "0" / "phi").is_file() == writephi
