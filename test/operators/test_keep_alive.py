# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The results of ``nfb.exp.grad``, ``nfb.exp.ddt_corr`` and ``nfb.flux(eqn)`` keep their input
alive (neon only).

Each result holds a ``const UnstructuredMesh&`` owned by the RunTime, which the input keeps
alive. ``nb::keep_alive<0, 1>()`` makes the result hold one reference to its input, so the
input's ``sys.getrefcount`` rises by exactly 1 while the result lives and drops back once it is
gone. A use-after-free would not fail reliably; the missing reference does, deterministically.
The count does not depend on the mesh or the executor, so one mesh on Serial suffices.
"""

from __future__ import annotations

import pytest
from backends import nb
from case_setup import simulation


@pytest.mark.parametrize(
    ("field", "call"),
    [
        ("U", "exp.grad(U)"),
        ("T", "exp.grad(T)"),
        ("U", "exp.ddt_corr(U)"),
        ("T", "flux(eqn)"),
    ],
)
def test_result_keeps_its_input_alive(field: str, call: str) -> None:
    sim = simulation("cartesian_nx5", "Serial")

    before, alive, after = nb.input_refcounts(sim.field(field), call)

    assert (alive - before, after - before) == (1, 0), (
        f"{call}: refcounts {before}, {alive}, {after}"
    )
