# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Name an interpolated diffusivity after the laplacian key that reads it."""

from typing import Any

import neon._neon as nn

# The diffusivity a laplacian takes is interpolated with the laplacian's own scheme
# (Gauss linear), as OpenFOAM does, not with interpolationSchemes.
_LINEAR = nn.TokenList(["linear"])


def _interpolate_as(source: Any, name: str) -> Any:
    """``nn.exp.interpolate(source, linear)``, named ``name``."""
    result = nn.exp.interpolate(source, _LINEAR)
    # NeoN looks the laplacian scheme up as ``laplacian(<gamma name>,<field name>)``; an
    # unnamed result is ``interpolated_<source>`` (``interpolated_tmp`` for ``nut + nu``).
    result.name = name
    return result
