# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""interFoam's two-phase mixture terms, their transport properties and the field algebra they use.

The kernels follow OpenFOAM's operation order, so they agree within ``ROUND_OFF`` on every
executor. ``alpha.water`` leaves [0, 1], so the clamp of the mixture viscosity acts.
"""

from __future__ import annotations

from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from _compare import assert_close
from _parity import Worker

from neofoam.tooling.casebuild import Step, patch

from ._assertions import ROUND_OFF
from ._case import meshed_case
from .conftest import EXECUTORS, Workers

_TRANSPORT = "constant/transportProperties"


def _read_transport_properties(case_dir: Path, *edits: Step) -> Any:
    """What the NeoN worker reads from ``transportProperties`` changed by *edits*."""
    pipeline = meshed_case()
    for edit in edits:
        pipeline = pipeline | edit
    case = pipeline.build_at(case_dir)
    script = Path(__file__).parent / "_neon_worker.py"
    with closing(Worker(script, case.path, "neon", argv=["Serial"])) as neon:
        return neon.evaluate("transport_properties")


@pytest.mark.parametrize(
    "sigma",
    [
        pytest.param(0.07, id="value"),
        # the constant surfaceTensionModel spelled out, as surfaceTensionModel::New reads it
        pytest.param({"type": "constant", "sigma": 0.07}, id="constantModel"),
    ],
)
def test_read_two_phase_transport_properties_reads_the_case(tmp_path: Path, sigma: Any) -> None:
    # a value cannot become a sub-dictionary in place
    edits = patch(_TRANSPORT, remove=["sigma"]), patch(_TRANSPORT, {"sigma": sigma})

    properties = _read_transport_properties(tmp_path / "case", *edits)

    # phase1, phase2, rho1, nu1, rho2, nu2, sigma
    assert properties.tolist() == ["water", "air", "1000.0", "1e-06", "1.0", "1.48e-05", "0.07"]


@pytest.mark.parametrize(
    "edits, error",
    [
        pytest.param(
            [patch(_TRANSPORT, {"water.transportModel": "CrossPowerLaw"})],
            "phase 'water' uses transportModel CrossPowerLaw; only Newtonian is supported",
            id="nonNewtonian",
        ),
        pytest.param(
            [patch(_TRANSPORT, phases="(water air oil)")],
            "'phases' must list exactly two phases",
            id="threePhases",
        ),
        pytest.param(
            [
                patch(_TRANSPORT, remove=["sigma"]),
                patch(_TRANSPORT, {"sigma": {"type": "temperature", "sigma": 0.07}}),
            ],
            "sigma must be constant",
            id="sigmaModel",
        ),
    ],
)
def test_read_two_phase_transport_properties_rejects_unsupported_models(
    tmp_path: Path, edits: list[Step], error: str
) -> None:
    with pytest.raises(RuntimeError, match=error):
        _read_transport_properties(tmp_path / "case", *edits)


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize("term", ["density", "viscosity"])
def test_mixture_term_matches_openfoam(workers: Workers, term: str, executor: str) -> None:
    openfoam, neon = workers(executor)

    expected = openfoam.evaluate(term)
    result = neon.evaluate(term)

    assert_close(result, expected, ROUND_OFF, f"{executor} {term}")


@pytest.mark.parametrize("executor", EXECUTORS)
@pytest.mark.parametrize(
    "on_faces, out",
    [(False, "new"), (False, "x"), (False, "y"), (True, "new")],
    ids=["volume-new", "volume-x", "volume-y", "surface-new"],
)
def test_linear_combination_writes_into_a_new_field_or_an_operand(
    workers: Workers, on_faces: bool, out: str, executor: str
) -> None:
    _, neon = workers(executor)

    x, y, result = neon.evaluate("linear_combination", on_faces=on_faces, out=out)

    assert_close(result, 2.0 * x - 3.0 * y, ROUND_OFF, f"{executor} into {out}")
