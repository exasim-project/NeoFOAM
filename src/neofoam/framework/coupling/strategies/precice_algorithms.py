# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""preCICE's algorithms behind native coupling strategies: the optional compiled module."""

from __future__ import annotations

import importlib
from typing import Any

from pydantic import AliasChoices

MODULE = "neofoam.precice_algorithms"


def precice_algorithms(strategy: str) -> Any:
    """The compiled module; ``ImportError`` naming the build option when NeoFOAM lacks it.

    ``neofoam.precice_algorithms`` is an optional part of NeoFOAM's build; the strategies
    ``iqn-ils``, ``absolute``, ``residual-relative``, ``absolute-or-relative`` and
    ``rbf*`` call it when they are created, so a case that names one fails at load
    without it. Example::

        module = precice_algorithms("iqn-ils")
    """
    try:
        return importlib.import_module(MODULE)
    except ImportError as error:
        raise ImportError(
            f"the coupling strategy '{strategy}' runs preCICE's algorithm from {MODULE}, which "
            "this NeoFOAM was built without: build it with -DNEOFOAM_WITH_PRECICE_ALGORITHMS=ON"
        ) from error


def xml(name: str) -> AliasChoices:
    """A field's preCICE xml name (``max-used-iterations``) or its Python name."""
    return AliasChoices(name, name.replace("-", "_"))
