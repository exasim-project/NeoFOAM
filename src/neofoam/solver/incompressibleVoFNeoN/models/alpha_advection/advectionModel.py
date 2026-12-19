# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The alpha-advection model family of incompressibleVoFNeoN, selected by ``advectionScheme``."""

from neofoam.framework.model import ModelRuntime, ModelSpec
from neofoam.solver.incompressibleVoF.models.alpha_advection.selection import (
    scheme_name_from_case,
)

from .mules import mulesNeoN

# The ``advectionScheme`` names of incompressibleVoF, so a case selects the same scheme.
_SCHEMES: dict[str, ModelSpec] = {"MULES": mulesNeoN}


class advectionModelNeoN:
    """Required model family of the NeoN advection schemes.

    The member is the one ``incompressibleVoF`` would select for the case
    (:func:`scheme_name_from_case`); a name without a NeoN port raises ``ValueError``.

    Example::

        runtime = advectionModelNeoN.detect_and_create()
    """

    @classmethod
    def all_specs(cls) -> list[ModelSpec]:
        """Every member spec of the family, case-free."""
        return list(_SCHEMES.values())

    @classmethod
    def detect_and_create(cls) -> ModelRuntime:
        """A fresh runtime of the active member for the case in the working directory."""
        name = scheme_name_from_case()
        if name not in _SCHEMES:
            raise ValueError(f"Unknown advectionScheme '{name}'; on NeoN: {list(_SCHEMES)}")
        return ModelRuntime(spec=_SCHEMES[name], name=_SCHEMES[name].name, config=None)
