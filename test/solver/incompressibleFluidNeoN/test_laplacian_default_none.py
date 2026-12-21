# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``laplacianSchemes { default none; }`` with only the declared keys, on the NeoN path.

NeoN's laplacian looks its scheme up by ``laplacian(<gamma.name>,<field.name>)``, with
no fall-through to ``default``. An unnamed surface interpolation is called
``interpolated_<source>`` (``interpolated_tmp`` for ``nut + nu``), so a run whose
diffusivity names drift from the declared ``laplacian(nuEff,U)`` / ``laplacian(DkEff,k)``
/ ... keys dies with ``Key not found``. A ``default`` entry hides that, and tutorials
carry one. The case is ``turbulent_box`` with such a ``laplacianSchemes``. Its
discretisation is unchanged, and ``test_turbulence_vs_incompressibleFluid`` already
covers the values, so this only checks that each model runs to the end.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from _helpers import run as run_case
from _solver_cases import solve_neon_case

from neofoam.tooling.casebuild import patch

from .turbulent_box_case import turbulent_box

MODELS = ["laminar", "kEpsilon", "kOmegaSST", "SpalartAllmaras"]

#: turbulent_box's endTime (20 steps of 5e-05).
FINAL_TIME = 0.001

#: Every key the operations declare, so a diffusivity whose field name differs from its
#: declared key fails the lookup. The turbulence keys cover all four models.
_DECLARED_KEYS_ONLY = patch(
    "system/fvSchemes",
    {
        "laplacianSchemes.default": "none",
        **{
            f"laplacianSchemes.{key}": "Gauss linear uncorrected"
            for key in (
                "laplacian(nuEff,U)",
                "laplacian(rAUf,p)",
                "laplacian(DkEff,k)",
                "laplacian(DepsilonEff,epsilon)",
                "laplacian(DomegaEff,omega)",
                "laplacian(DnuTildaEff,nuTilda)",
            )
        },
    },
)


@pytest.mark.parametrize("model", MODELS)
def test_runs_with_only_declared_laplacian_keys(model: str, tmp_path: Path) -> None:
    case = (turbulent_box(model) | _DECLARED_KEYS_ONLY).build_at(tmp_path / model)

    run = run_case(case, solve_neon_case)

    assert run.time == pytest.approx(FINAL_TIME, rel=1e-12)
    assert np.isfinite(run.U).all()
