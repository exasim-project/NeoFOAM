# SPDX-License-Identifier: GPL-3.0-or-later
# SPDX-FileCopyrightText: 2026 NeoFOAM authors

"""The worker side of ``_helpers.run_worker``: turn fields into JSON and emit the result.

A worker runs in the case directory (``_helpers.run_worker`` sets it as the working
directory) and ends with ``emit(result)``; the test gets ``result`` back as a dict::

    from _worker import emit, internal

    emit({"alpha": internal(ctx.fields["alpha1"])})
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

import numpy as np

#: The file :func:`emit` writes in the case.
RESULT = "result.json"


def internal(field: Optional[Any]) -> Optional[list[Any]]:
    """A field's internal values as a JSON list (``None`` stays ``None``)."""
    if field is None:
        return None
    values: list[Any] = np.asarray(field.internalField()).tolist()
    return values


def emit(result: Mapping[str, Any]) -> None:
    """Write *result* for ``_helpers.run_worker`` to read."""
    (Path.cwd() / RESULT).write_text(json.dumps(result, indent=1))
