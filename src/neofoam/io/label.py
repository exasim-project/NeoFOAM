# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""``Label``: a config field type that takes only an integer, as OpenFOAM reads a label."""

from __future__ import annotations

from typing import Annotated

from pydantic import Strict

__all__ = ["Label"]

Label = Annotated[int, Strict()]
"""An ``int`` config field that refuses every value that is not an integer.

Use it for the integer fields of configs read from OpenFOAM dictionaries: OpenFOAM's
label read fails on ``2.0`` and on ``1e-06``, and so does this field, where a plain
``int`` would take ``2.0``. A ``bool`` or a numeric string raises too. Use ``float``
for a scalar: it takes an integer.

Example::

    class LoopControls(BaseConfig):
        nCorrectors: Label = 1
"""
