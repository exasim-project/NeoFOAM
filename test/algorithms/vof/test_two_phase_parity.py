# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's two-phase mixture terms and the field algebra they use.

``damBreak`` is graded and 2-D, with a fixed-value atmosphere and an empty direction.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from _parity import Worker
from _templates.meshes import TWO_RANKS

from neofoam.tooling.casebuild import patch

from ._assertions import assert_matches_openfoam
from ._case import meshed_case
from .conftest import EXECUTORS, Workers, variants_on_meshes

_MESHES = ("damBreak", "cartesian_nx5", "cartesian_nx20", "sheared", "sheared_np2")


@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param(0.07, id="value"),
        # the constant surfaceTensionModel spelled out, as surfaceTensionModel::New reads it
        pytest.param({"type": "constant", "sigma": 0.07}, id="constantModel"),
    ],
)
def test_read_two_phase_transport_properties_reads_the_case(tmp_path: Path, sigma: Any) -> None:
    transport = "constant/transportProperties"
    case = (
        meshed_case("cartesian_nx5")
        | patch(transport, remove=["sigma"])  # a value cannot become a sub-dictionary in place
        | patch(transport, {"sigma": sigma})
    ).build_at(tmp_path / "case")
    script = Path(__file__).parent / "_neon_worker.py"

    with closing(Worker(script, case.path, "neon", argv=["Serial"])) as neon:
        properties = neon.evaluate("transport_properties")

    # phase1, phase2, rho1, nu1, rho2, nu2, sigma
    assert properties.tolist() == ["water", "air", "1000.0", "1e-06", "1.0", "1.48e-05", "0.07"]


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "mesh, term",
    variants_on_meshes(
        [("density",), ("viscosity",), ("rho_phi",), ("multiply",), ("rauf",)],
        representatives=[("viscosity",), ("rho_phi",), ("rauf",)],
        meshes=_MESHES,
    ),
)
def test_mixture_term_matches_openfoam(
    workers: Workers, mesh: str, term: str, executor: str
) -> None:
    openfoam, neon = workers(mesh, executor)

    expected = openfoam.evaluate(term)
    result = neon.evaluate(term)

    exact = executor != "GPU" and not mesh.endswith(TWO_RANKS)
    assert_matches_openfoam(result, expected, exact=exact)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("out", ["new", "x", "y"])
@pytest.mark.parametrize("on_faces", [False, True], ids=["volume", "surface"])
def test_linear_combination_writes_into_a_new_field_or_an_operand(
    workers: Workers, on_faces: bool, out: str, executor: str
) -> None:
    _, neon = workers("cartesian_nx5", executor)

    x, y, result = neon.evaluate("linear_combination", on_faces=on_faces, out=out)

    assert_matches_openfoam(result, 2.0 * x - 3.0 * y, exact=executor != "GPU")
