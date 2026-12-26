# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The strategies run by preCICE's algorithms in a NeoFOAM built without them."""

import sys
from typing import Any

import pytest

from neofoam.framework.coupling import (
    CouplingAcceleration,
    CouplingConvergence,
    CouplingMapping,
)


@pytest.mark.parametrize(
    ("family", "options"),
    [
        (CouplingAcceleration, {"acceleration": {"type": "iqn-ils"}}),
        (CouplingConvergence, {"convergence": {"type": "absolute", "data": "T", "limit": 1}}),
        (CouplingMapping, {"mapping": {"type": "rbf"}}),
    ],
    ids=["iqn-ils", "absolute", "rbf"],
)
def test_a_precice_strategy_names_the_build_option_without_the_module(
    monkeypatch: pytest.MonkeyPatch, family: Any, options: dict[str, Any]
) -> None:
    # None in sys.modules makes the import fail, as without the compiled module
    monkeypatch.setitem(sys.modules, "neofoam.precice_algorithms", None)

    with pytest.raises(ImportError, match="-DNEOFOAM_WITH_PRECICE_ALGORITHMS=ON"):
        family.create(**options)
