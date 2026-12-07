# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""A field port of ``system/coupling.yaml`` is a sensor: no Python, the yaml names it.

``FIELD_PORTS`` patches ``COUPLED_SLABS``: it adds a third region, the probe
``meter``. The field port ``T_cells`` reads slab ``left``'s temperature per cell,
``volume-mean`` reduces it onto meter's Global port ``T_left``, and meter solves
``x = T_left``. The slabs reach the steady profile of ``test_coupled_slabs``,
whose left cells 390.625, 371.875, 353.125 and 334.375 K (equal volumes) have
the mean 362.5 K; the coupling stops at a relative change of 1e-12, so 1e-8 K
bounds what is left: ``SLAB_TOL``, 1e-8 K of ~400 K, in units of the expected peak.
"""

import numpy as np
import pytest
from _compare import assert_close

from neofoam.framework.context import Context
from neofoam.solver.multiRun import run
from solver.multiRun.cases import COUPLED_SLABS, COUPLED_SLABS_PROFILE, FIELD_PORTS

SLAB_TOL = 2.5e-11


@pytest.fixture(scope="module")
def regions(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Context]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        case = (COUPLED_SLABS | FIELD_PORTS).build_at(tmp_path_factory.mktemp("ports") / "case")
        monkeypatch.chdir(case.path)
        return run()


def test_a_field_port_on_the_cells_senses_the_volume_mean_of_its_field(
    regions: dict[str, Context],
) -> None:
    (_index, x), *_rest = reversed(regions["meter"].models["history"])

    assert_close(np.array([x]), np.array([362.5]), SLAB_TOL, "field_ports meter x")


def test_a_field_port_only_reads_the_field_it_senses(regions: dict[str, Context]) -> None:
    assert_close(
        regions["left"].fields["T"],
        np.array(COUPLED_SLABS_PROFILE["left"]),
        SLAB_TOL,
        "field_ports region left",
    )
