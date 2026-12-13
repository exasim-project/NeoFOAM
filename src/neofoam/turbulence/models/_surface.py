# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""Name an interpolated diffusivity after the laplacian key that reads it."""

from typing import Any


def _interpolate_as(surface: Any, source: Any, name: str) -> Any:
    """``surface.interpolate(source)``, named ``name``."""
    result = surface.interpolate(source)
    # NeoN looks the laplacian scheme up as ``laplacian(<gamma name>,<field name>)``; an
    # unnamed result is ``interpolated_<source>`` (``interpolated_tmp`` for ``nut + nu``).
    result.name = name
    return result
