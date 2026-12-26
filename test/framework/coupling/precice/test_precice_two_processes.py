# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Two regions, each a preCICE participant in a process of its own, coupled by preCICE.

preCICE allows one participant per process, so ``_regions.run_region`` runs each
region (``a/`` and ``b/`` of a case with the ``precice-config.xml`` of ``cases/<case>``)
in a process of its own, both at once (``_helpers.run_together``; sockets on the
loopback, their address files in the case). Both step two time
steps of 1, one preCICE time window each; ``b``'s faces are ``a``'s in reverse
order, so nearest-neighbor mapping pairs them by position.

Explicit (serial: ``a`` first): ``a`` sends ``x = [1, 2, 3] + 10 t``, ``b``
sends ``y = 2 x``; ``b`` reads ``a``'s ``x`` of the same window, ``a`` ``b``'s
``y`` of the window before (zero in the first).

Implicit: ``a`` adds ``y / 2 + 1`` to ``x`` in place (a history variable),
``b`` sends ``y = x / 2``; each window converges to ``x = x_start + x / 4 + 1``:
4/3, then 28/9. Only the checkpoint restored before every repeated pass keeps
``x_start``. The convergence limit is 1e-10 relative on ``y``; the contraction
is at most 0.625 per pass, so the fixed point holds to about 2e-10 of it: ``FIXED_POINT``
1e-8 of the peak. The explicit data are exact: copies of a sum of small integers.

Failing: ``a`` raises in its second time step (implicit); ``b`` must not wait for it, but
end with preCICE's error about its partner well before the hang guard (not killed by it).

Points (explicit): a patch's face data and point data, a preCICE mesh each; once
with ``a`` on two MPI processes that share a patch point, a vertex of each.
"""

import re
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
from _compare import assert_close
from _helpers import Call, run_together
from framework.coupling.precice._regions import PARTICIPANTS, region_coupling, run_region

from neofoam.tooling.casebuild import CaseDir, Pipeline, copy, empty, write

# without pyprecice, `precice` still imports: this test directory, as a namespace package
if not hasattr(pytest.importorskip("precice"), "Participant"):
    pytest.skip("needs pyprecice", allow_module_level=True)

CASES = Path(__file__).parent / "cases"
# seconds: a hang guard, never reached by a passing test
HANG = 120.0
# of the peak: the fixed point to the convergence limit, with margin
FIXED_POINT = 1e-8


def _case(name: str) -> Pipeline:
    """Regions ``a/`` and ``b/`` with ``cases/<name>``'s ``precice-config.xml``."""
    pipeline = empty() | copy(CASES / name / "precice-config.xml", "precice-config.xml")
    for region in PARTICIPANTS:
        pipeline = pipeline | write(
            f"{region}/system/coupling.yaml", region_coupling(region, name == "points")
        )
    return pipeline


def _run(
    name: str, scenario: str, state: str, tmp_path: Path, ranks: Optional[int] = None
) -> dict[str, Any]:
    """Both regions of case ``name`` at once (``a`` on ``ranks`` MPI ranks, then a result each)."""
    root = _case(name).build_at(tmp_path / name).path
    kwargs = {"scenario": scenario, "state": state}
    calls = {
        region: Call(CaseDir(root / region), run_region, kwargs, ranks if region == "a" else None)
        for region in PARTICIPANTS
    }
    return run_together(calls, timeout=HANG)


def test_an_explicit_coupling_hands_each_region_its_partner_s_data(tmp_path: Path) -> None:
    results = _run("explicit", "explicit", "declared", tmp_path)

    np.testing.assert_array_equal(
        results["b"]["received"], [[13.0, 12.0, 11.0], [23.0, 22.0, 21.0]], err_msg="x read by b"
    )
    np.testing.assert_array_equal(
        results["a"]["received"], [[0.0, 0.0, 0.0], [22.0, 24.0, 26.0]], err_msg="y read by a"
    )


def test_a_patch_s_face_and_point_data_couple_on_a_preCICE_mesh_each(tmp_path: Path) -> None:
    # a sends F = [1, 2] + 10 t at its faces, b D = x + 10 t at its points, both in reverse
    results = _run("points", "points", "none", tmp_path)

    np.testing.assert_array_equal(
        results["b"]["received"], [[12.0, 11.0], [22.0, 21.0]], err_msg="F read by b"
    )
    np.testing.assert_array_equal(
        results["a"]["received"], [[0.0, 0.0, 0.0], [10.0, 11.0, 12.0]], err_msg="D read by a"
    )


def test_point_data_couples_a_region_on_two_processes_per_rank(tmp_path: Path) -> None:
    pytest.importorskip("mpi4py", reason="needs mpi4py (the extra neofoam[mpi])")
    # a on two ranks: a face each, the points x = 0, 1 and 1, 2 (x = 1 on both)
    results = _run("points", "points", "none", tmp_path, ranks=2)

    np.testing.assert_array_equal(
        results["b"]["received"], [[12.0, 11.0], [22.0, 21.0]], err_msg="F read by b"
    )
    for rank, points in enumerate([[0.0, 1.0], [1.0, 2.0]]):
        np.testing.assert_array_equal(
            results["a"][rank]["received"],
            [[0.0, 0.0], [10.0 + points[0], 10.0 + points[1]]],
            err_msg=f"D read by a's rank {rank}",
        )


@pytest.mark.parametrize("case", ["implicit_constant", "implicit_aitken"])
def test_an_implicit_coupling_converges_from_the_restored_checkpoint(
    case: str, tmp_path: Path
) -> None:
    results = _run(case, "implicit", "declared", tmp_path)

    assert_close(results["a"]["fields"]["x"], np.full(3, 28 / 9), FIXED_POINT, f"x of a, {case}")
    assert_close(results["b"]["fields"]["y"], np.full(3, 14 / 9), FIXED_POINT, f"y of b, {case}")


def test_an_implicit_coupling_without_the_declared_state_misses_the_fixed_point(
    tmp_path: Path,
) -> None:
    results = _run("implicit_constant", "implicit", "none", tmp_path)

    assert not np.allclose(results["a"]["fields"]["x"], 28 / 9, rtol=1e-2)


def test_a_region_failing_mid_run_lets_its_partner_end(tmp_path: Path) -> None:
    with pytest.raises(pytest.fail.Exception) as failed:
        _run("implicit_constant", "failing", "declared", tmp_path)

    logs = {r: (tmp_path / "implicit_constant" / r / "log.run_region").read_text() for r in "ab"}
    assert "region a fails in its second time step" in logs["a"], logs["a"][-4000:]
    # b ended on its own with an error: not killed at the hang guard
    exit_code = re.search(r"^b failed in .* \(exit (-?\d+)\)", str(failed.value), re.MULTILINE)
    assert exit_code is not None and exit_code[1] not in ("0", "-9"), str(failed.value)
    assert "the other participant exited" in logs["b"], logs["b"][-4000:]
